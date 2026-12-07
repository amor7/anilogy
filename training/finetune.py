"""
Fine-tunes the last blocks of Hibou-B on the server's reference bank and
checks, on the server's own held-out slides, whether it beats the current
encoder. Meant for Google Colab with a GPU.

  python finetune.py --server http://example.com --epochs 6

Environment: ADMIN_PASSWORD (site admin password), HF_TOKEN (Hugging Face
token with access to histai/hibou-b).

Steps
  1. download every reference image from the server (streamed zip)
  2. download Hibou-B
  3. train the last blocks + an organ head and a tissue head, with stain,
     blur and zoom augmentation; held-out slides are never seen
  4. compute bank features with the original and the fine-tuned encoder,
     exactly as the server does, and evaluate both the way the server does
  5. package hibou-b-ft/ + bank/ for `histoscope install-finetuned`
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("MODEL_DIR", "/tmp/histoscope_models")  # default catalog only

from app import catalog  # noqa: E402
from app.encoder import _provide_legacy_onnx_module  # noqa: E402
from app.probe import LinearProbe, is_held_out, slide_id  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg")


# ---------- data ----------

def download_bank(server, password, dest):
    if dest.exists():
        print(f"[skip] {dest} already downloaded")
        return
    server = server.rstrip("/")
    body = urllib.parse.urlencode({"password": password}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"{server}/api/admin/login", data=body), timeout=60) as r:
        token = json.load(r)["token"]
    req = urllib.request.Request(f"{server}/api/admin/export-bank",
                                 headers={"Authorization": f"Bearer {token}"})
    tmp = dest.with_suffix(".part")
    done, started = 0, time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e6:,.0f} MB  ({done / 1e6 / max(time.time() - started, 1):.1f} MB/s)",
                  end="", flush=True)
    print()
    tmp.rename(dest)


def load_items(root):
    entries = catalog.by_key()
    items = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        group = entries.get(d.name, {}).get("group")
        if not group:
            print(f"  skipping {d.name}: not in the catalog")
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                items.append({"path": f, "label": d.name, "file": f.name, "group": group,
                              "held_out": is_held_out(slide_id(f.name))})
    return items


# ---------- training ----------

def unfreeze_last(model, n):
    for p in model.parameters():
        p.requires_grad = False
    layers = {}
    for name, module in model.named_modules():
        m = re.search(r"(?:^|\.)layer\.(\d+)$", name)
        if m:
            layers[int(m.group(1))] = module
    if not layers:
        raise SystemExit("could not find transformer blocks to unfreeze")
    for i in sorted(layers)[-n:]:
        for p in layers[i].parameters():
            p.requires_grad = True
    for name, p in model.named_parameters():
        if name.endswith(("layernorm.weight", "layernorm.bias")) and ".layer." not in name:
            p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(model, processor, items, args, device):
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2 as T

    train_items = [it for it in items if not it["held_out"]]
    heads = {}
    for g in ("organ", "tissue"):
        labels = sorted({it["label"] for it in train_items if it["group"] == g})
        if len(labels) >= 2:
            heads[g] = labels
    print("training images:", len(train_items), {g: len(v) for g, v in heads.items()})

    size = 224
    mean, std = processor.image_mean, processor.image_std
    tf = T.Compose([
        T.RandomResizedCrop(size, scale=(0.25, 1.0), antialias=True),  # zoom variety
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(90)], p=0.3),
        T.ColorJitter(0.25, 0.25, 0.2, 0.06),                           # stain variety
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.8))], p=0.25),   # focus
        T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std),
    ])

    class Data(Dataset):
        def __len__(self):
            return len(train_items)

        def __getitem__(self, i):
            it = train_items[i]
            with Image.open(it["path"]) as im:
                x = tf(im.convert("RGB"))
            g = it["group"]
            y = heads[g].index(it["label"]) if g in heads and it["label"] in heads[g] else -1
            return x, 0 if g == "organ" else 1, y

    # sample labels evenly so large organs do not drown small ones
    counts = Counter(it["label"] for it in train_items)
    weights = torch.tensor([1.0 / math.sqrt(counts[it["label"]]) for it in train_items])
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(train_items), replacement=True)
    loader = DataLoader(Data(), batch_size=args.batch, sampler=sampler,
                        num_workers=args.workers, pin_memory=True, drop_last=True)

    dim = model.config.hidden_size
    head_mods = nn.ModuleDict({g: nn.Linear(dim, len(v)) for g, v in heads.items()}).to(device)
    trainable = unfreeze_last(model, args.unfreeze)
    print(f"trainable encoder parameters: {trainable / 1e6:.1f}M (last {args.unfreeze} blocks)")
    model.to(device).train()

    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
        {"params": head_mods.parameters(), "lr": args.lr * 20},
    ], weight_decay=0.05)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 20],
                                                total_steps=steps, pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1, reduction="none")

    for epoch in range(1, args.epochs + 1):
        t0, total, n = time.time(), 0.0, 0
        for step, (x, group, y) in enumerate(loader, 1):
            x, group, y = x.to(device), group.to(device), y.to(device)
            with torch.autocast(device.type, enabled=use_amp):
                feats = model(pixel_values=x).pooler_output
                loss = torch.zeros((), device=device)
                for gi, g in enumerate(("organ", "tissue")):
                    if g not in head_mods:
                        continue
                    mask = (group == gi) & (y >= 0)
                    if mask.any():
                        loss = loss + ce(head_mods[g](feats[mask]), y[mask]).sum() / len(y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            n += 1
            if args.max_steps and step >= args.max_steps:
                break
        print(f"epoch {epoch}/{args.epochs}  loss {total / max(n, 1):.4f}  ({time.time() - t0:.0f}s)")
    model.eval()
    return model


# ---------- features exactly as the server computes them ----------

def encode(model, processor, items, device, batch=32):
    """Same steps as app/encoder.py HibouEncoder.encode_many: processor ->
    pooler_output -> normalise, image and its mirror averaged, normalised."""
    import torch
    from PIL import Image, ImageOps

    model.to(device).eval()
    out = []
    for start in range(0, len(items), batch):
        imgs = []
        for it in items[start:start + batch]:
            with Image.open(it["path"]) as im:
                imgs.append(ImageOps.exif_transpose(im).convert("RGB"))
        views = [v for im in imgs for v in (im, ImageOps.mirror(im))]
        inputs = processor(images=views, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model(**inputs).pooler_output.float().cpu().numpy()
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        pairs = f.reshape(len(imgs), 2, -1).mean(axis=1)
        out.append(pairs / np.linalg.norm(pairs, axis=1, keepdims=True))
        if start // batch % 50 == 0:
            print(f"\r  {min(start + batch, len(items))}/{len(items)}", end="", flush=True)
    print()
    return np.concatenate(out)


def evaluate(vectors, items, title):
    """The server's procedure: a linear probe per group trained on the
    non-held-out slides, scored on the held-out slides."""
    report = {}
    for g in ("organ", "tissue"):
        rows = [i for i, it in enumerate(items) if it["group"] == g]
        counts = Counter(items[i]["label"] for i in rows)
        rows = [i for i in rows if counts[items[i]["label"]] >= 5]
        train = [i for i in rows if not items[i]["held_out"]]
        test = [i for i in rows if items[i]["held_out"]]
        labels = sorted({items[i]["label"] for i in train})
        idx = {k: n for n, k in enumerate(labels)}
        test = [i for i in test if items[i]["label"] in idx]
        if len(labels) < 2 or not test:
            continue
        probe = LinearProbe(labels).fit(vectors[train].astype(np.float64),
                                        np.array([idx[items[i]["label"]] for i in train]))
        proba = probe.predict_proba(vectors[test].astype(np.float64))
        y = np.array([idx[items[i]["label"]] for i in test])
        ok = proba.argmax(1) == y
        line = {"accuracy": round(float(ok.mean()) * 100, 1), "test_images": len(test)}
        by_source = defaultdict(list)
        for i, good in zip(test, ok):
            by_source[items[i]["file"].split("_")[0]].append(good)
        line["by_source"] = {k: round(float(np.mean(v)) * 100, 1) for k, v in sorted(by_source.items())}
        if g == "organ":
            systems = sorted({catalog.system_of(k) or "?" for k in labels})
            col = np.array([systems.index(catalog.system_of(k) or "?") for k in labels])
            sp = np.zeros((len(test), len(systems)))
            for j, c in enumerate(col):
                sp[:, c] += proba[:, j]
            line["body_system"] = round(float((sp.argmax(1) == col[y]).mean()) * 100, 1)
        report[g] = line
    print(f"\n{title}")
    for g, line in report.items():
        print(f"  {g:<7} {line}")
    return report


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--work", type=Path, default=Path("/content/ft"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--unfreeze", type=int, default=4, help="transformer blocks to train")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="for quick checks only")
    ap.add_argument("--hibou-dir", type=Path, help="local Hibou-B copy (skips the download)")
    args = ap.parse_args()

    import torch
    from transformers import AutoImageProcessor, AutoModel
    _provide_legacy_onnx_module()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    args.work.mkdir(parents=True, exist_ok=True)

    print("[1/5] downloading the reference bank from the server")
    bank_zip = args.work / "bank.zip"
    download_bank(args.server, os.environ["ADMIN_PASSWORD"], bank_zip)
    root = args.work / "approved"
    if not root.exists():
        with zipfile.ZipFile(bank_zip) as z:
            z.extractall(root)
    items = load_items(root)
    held = sum(it["held_out"] for it in items)
    print(f"  {len(items)} images, {held} on held-out slides")

    print("[2/5] Hibou-B")
    base_dir = args.hibou_dir
    if base_dir is None:
        from huggingface_hub import snapshot_download
        base_dir = Path(snapshot_download("histai/hibou-b", token=os.environ["HF_TOKEN"],
                                          local_dir=args.work / "hibou-b",
                                          allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt"]))
    processor = AutoImageProcessor.from_pretrained(base_dir, trust_remote_code=True)

    print("[3/5] features with the current encoder (baseline)")
    base = AutoModel.from_pretrained(base_dir, trust_remote_code=True)
    base_vectors = encode(base, processor, items, device)
    base_report = evaluate(base_vectors, items, "current encoder (should match the server's evaluate)")
    del base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[4/5] fine-tuning")
    model = AutoModel.from_pretrained(base_dir, trust_remote_code=True)
    model = train(model, processor, items, args, device)
    ft_vectors = encode(model, processor, items, device)
    ft_report = evaluate(ft_vectors, items, "fine-tuned encoder")

    print("\n=== comparison on the same held-out slides ===")
    for g in ft_report:
        a, b = base_report[g]["accuracy"], ft_report[g]["accuracy"]
        print(f"  {g:<7} {a:5.1f}%  ->  {b:5.1f}%   ({b - a:+.1f})")
        if g == "organ":
            print(f"  system  {base_report[g]['body_system']:5.1f}%  ->  {ft_report[g]['body_system']:5.1f}%")
        for src, v in ft_report[g]["by_source"].items():
            print(f"    {src:<9} {base_report[g]['by_source'].get(src, 0):5.1f}%  ->  {v:5.1f}%")

    print("[5/5] packaging")
    pkg = args.work / "package"
    shutil.rmtree(pkg, ignore_errors=True)
    out_model = pkg / "hibou-b-ft"
    model.to("cpu").save_pretrained(out_model)
    processor.save_pretrained(out_model)
    for f in Path(base_dir).glob("*.py"):  # the custom model code travels with the weights
        shutil.copy2(f, out_model / f.name)
    (pkg / "bank").mkdir(parents=True)
    np.save(pkg / "bank" / "vectors.npy", ft_vectors.astype(np.float16))
    (pkg / "bank" / "meta.json").write_text(json.dumps(
        [{"label": it["label"], "file": it["file"]} for it in items], ensure_ascii=False), encoding="utf-8")
    (pkg / "bank" / "info.json").write_text(json.dumps({"encoder": "hibou-b-ft"}))
    (pkg / "report.json").write_text(json.dumps({"before": base_report, "after": ft_report},
                                                ensure_ascii=False, indent=1))
    archive = shutil.make_archive(str(args.work / "histoscope_finetuned"), "zip", pkg)
    print(f"[done] {archive}  ({Path(archive).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
