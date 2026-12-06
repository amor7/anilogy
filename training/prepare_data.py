"""
Builds a train/val folder dataset (one folder per class) for train.py.

Sources:
  --source nct       downloads NCT-CRC-HE-100K + CRC-VAL-HE-7K from Zenodo (CC BY 4.0)
  --source folder    uses any local dataset laid out as <root>/<class_name>/*.png|jpg|tif
                     (e.g. UCF-MultiOrgan-Path patches, ADPv2 exports, your own images)

Approved images collected by the web app (data/approved/<label>/) can be merged
with --extra so the model keeps improving over time.
"""
import argparse
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

NCT_URLS = {
    "train": "https://zenodo.org/record/1214456/files/NCT-CRC-HE-100K.zip",
    "val": "https://zenodo.org/record/1214456/files/CRC-VAL-HE-7K.zip",
}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def download(url, dest):
    if dest.exists():
        print(f"[skip] {dest.name} already downloaded")
        return
    print(f"[download] {url}")
    tmp = dest.with_suffix(".part")

    def hook(blocks, block_size, total):
        if total > 0:
            done = blocks * block_size / total * 100
            print(f"\r  {min(done, 100):5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, hook)
    print()
    tmp.rename(dest)


def extract(zip_path, out_dir):
    marker = out_dir / ".extracted"
    if marker.exists():
        return
    print(f"[extract] {zip_path.name}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    marker.touch()


def find_class_root(base):
    """Return the folder whose children are the class folders."""
    for p in [base] + sorted(base.rglob("*")):
        if not p.is_dir():
            continue
        subs = [d for d in p.iterdir() if d.is_dir()]
        if subs and all(any(f.suffix.lower() in IMG_EXT for f in d.iterdir()) for d in subs):
            return p
    raise SystemExit(f"No class folders found under {base}")


def list_images(class_dir):
    return [f for f in class_dir.iterdir() if f.suffix.lower() in IMG_EXT]


def copy_split(files, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / f.name)


def build_from_root(root, out, per_class, val_ratio, seed, val_root=None):
    rng = random.Random(seed)
    for class_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        files = list_images(class_dir)
        rng.shuffle(files)
        if per_class:
            files = files[:per_class]
        if val_root and (val_root / class_dir.name).exists():
            train_files = files
            val_files = list_images(val_root / class_dir.name)
            rng.shuffle(val_files)
            val_files = val_files[: max(1, int(len(train_files) * val_ratio))]
        else:
            n_val = max(1, int(len(files) * val_ratio))
            val_files, train_files = files[:n_val], files[n_val:]
        copy_split(train_files, out / "train" / class_dir.name)
        copy_split(val_files, out / "val" / class_dir.name)
        print(f"  {class_dir.name:<20} train={len(train_files):>6}  val={len(val_files):>5}")


def merge_extra(extra, out, val_ratio, seed):
    rng = random.Random(seed)
    for class_dir in sorted(d for d in extra.iterdir() if d.is_dir()):
        files = list_images(class_dir)
        if not files:
            continue
        rng.shuffle(files)
        n_val = int(len(files) * val_ratio)
        copy_split(files[n_val:], out / "train" / class_dir.name)
        copy_split(files[:n_val], out / "val" / class_dir.name)
        print(f"  [extra] {class_dir.name:<20} +{len(files)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["nct", "folder"], default="nct")
    ap.add_argument("--root", type=Path, help="dataset root when --source folder")
    ap.add_argument("--out", type=Path, default=Path("dataset"))
    ap.add_argument("--cache", type=Path, default=Path("downloads"))
    ap.add_argument("--per-class", type=int, default=3000, help="0 = use everything")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--extra", type=Path, help="approved images folder from the web app")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)

    if args.source == "nct":
        args.cache.mkdir(parents=True, exist_ok=True)
        roots = {}
        for split, url in NCT_URLS.items():
            z = args.cache / Path(url).name
            download(url, z)
            d = args.cache / z.stem
            extract(z, d)
            roots[split] = find_class_root(d)
        build_from_root(roots["train"], args.out, args.per_class, args.val_ratio,
                        args.seed, val_root=roots["val"])
    else:
        if not args.root:
            raise SystemExit("--root is required with --source folder")
        build_from_root(find_class_root(args.root), args.out, args.per_class,
                        args.val_ratio, args.seed)

    if args.extra and args.extra.exists():
        merge_extra(args.extra, args.out, args.val_ratio, args.seed)

    print(f"\nDataset ready at {args.out.resolve()}")


if __name__ == "__main__":
    main()
