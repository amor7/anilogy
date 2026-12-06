"""
Fine-tunes a pretrained CNN on dataset/train + dataset/val and exports:
  out/model.onnx   - inference model used by the web app (CPU friendly)
  out/meta.json    - labels, input size and normalization
  out/best.pt      - PyTorch checkpoint (for further training)
"""
import argparse
import json
import time
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def loaders(data_dir, size, batch, workers):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(0.2, 0.2, 0.15, 0.04),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_ds = datasets.ImageFolder(data_dir / "train", train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", val_tf)
    if train_ds.classes != val_ds.classes:
        raise SystemExit("train and val must contain the same class folders")
    return (
        DataLoader(train_ds, batch, shuffle=True, num_workers=workers, pin_memory=True),
        DataLoader(val_ds, batch, shuffle=False, num_workers=workers, pin_memory=True),
        train_ds.classes,
    )


def evaluate(model, loader, device, n_classes):
    model.eval()
    correct = total = 0
    confusion = torch.zeros(n_classes, n_classes, dtype=torch.long)
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            for t, p in zip(y.cpu(), pred.cpu()):
                confusion[t, p] += 1
    return correct / max(total, 1), confusion


def export_onnx(model, size, path):
    model.eval().cpu()
    dummy = torch.randn(1, 3, size, size)
    kwargs = dict(
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        # newer torch releases default to the dynamo exporter, which needs
        # extra packages; the classic exporter is enough for a plain CNN
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)


def write_meta(out, arch, size, classes, accuracy):
    meta = {"arch": arch, "input_size": size, "mean": MEAN, "std": STD,
            "labels": classes, "val_accuracy": accuracy}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def export_from_checkpoint(out, size):
    ckpt_path = out / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"{ckpt_path} not found - run training first")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt["classes"]
    model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    export_onnx(model, size, out / "model.onnx")
    accuracy = None
    report = out / "report.json"
    if report.exists():
        accuracy = json.loads(report.read_text()).get("val_accuracy")
    write_meta(out, ckpt["arch"], size, classes, accuracy)
    print(f"exported: {out / 'model.onnx'} and {out / 'meta.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--export-only", action="store_true",
                    help="skip training and export out/best.pt to ONNX")
    args = ap.parse_args()

    if args.export_only:
        export_from_checkpoint(args.out, args.size)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    args.out.mkdir(parents=True, exist_ok=True)

    train_dl, val_dl, classes = loaders(args.data, args.size, args.batch, args.workers)
    print(f"classes ({len(classes)}): {classes}")
    if len(classes) < 2:
        raise SystemExit("at least two classes are needed - check the dataset folders")

    model = timm.create_model(args.arch, pretrained=True, num_classes=len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for i, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if i % 50 == 0:
                print(f"  epoch {epoch} step {i}/{len(train_dl)} loss {running / i:.4f}")

        acc, confusion = evaluate(model, val_dl, device, len(classes))
        print(f"epoch {epoch}: loss {running / len(train_dl):.4f}  "
              f"val_acc {acc * 100:.2f}%  ({time.time() - t0:.0f}s)")
        if acc > best:
            best = acc
            torch.save({"arch": args.arch, "classes": classes,
                        "state_dict": model.state_dict()}, args.out / "best.pt")
            per_class = {c: round(confusion[i, i].item() / max(confusion[i].sum().item(), 1), 4)
                         for i, c in enumerate(classes)}
            (args.out / "report.json").write_text(json.dumps(
                {"val_accuracy": round(acc, 4), "epoch": epoch, "per_class": per_class},
                indent=2))

    print(f"\nbest val accuracy: {best * 100:.2f}%")
    export_from_checkpoint(args.out, args.size)


if __name__ == "__main__":
    main()
