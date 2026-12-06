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
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# each split has a primary source (Zenodo) and a mirror (Hugging Face)
NCT_SOURCES = {
    "train": [
        "https://zenodo.org/api/records/1214456/files/NCT-CRC-HE-100K.zip/content",
        "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip?download=1",
        "https://huggingface.co/datasets/DykeF/NCTCRCHE100K/resolve/main/NCT-CRC-HE-100K.tar.gz",
    ],
    "val": [
        "https://zenodo.org/api/records/1214456/files/CRC-VAL-HE-7K.zip/content",
        "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip?download=1",
        "https://huggingface.co/datasets/DykeF/NCTCRCHE100K/resolve/main/CRC-VAL-HE-7K.tar.gz",
    ],
}
RETRIES = 4
CHUNK = 1024 * 1024
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def archive_name(url):
    parts = url.split("?")[0].rstrip("/").split("/")
    return parts[-2] if parts[-1] == "content" else parts[-1]


def fetch(url, dest):
    """Download with resume support. Returns normally or raises."""
    tmp = dest.with_name(dest.name + ".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "histoscope/1.0 (dataset download)", "Accept": "*/*"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if done and resp.status != 206:
            done = 0  # server ignored the range request, start over
        total = resp.length + done if resp.length else 0
        with open(tmp, "ab" if done else "wb") as f:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / total * 100:5.1f}%  "
                          f"({done / 1e9:.2f} / {total / 1e9:.2f} GB)", end="", flush=True)
    print()
    if total and done < total:
        raise IOError("connection closed before the download finished")
    tmp.rename(dest)


def download(urls, cache):
    """Try each source in turn, retrying each a few times."""
    for path in (cache / archive_name(u) for u in urls):
        if path.exists():
            print(f"[skip] {path.name} already downloaded")
            return path
    for url in urls:
        dest = cache / archive_name(url)
        for attempt in range(1, RETRIES + 1):
            try:
                print(f"[download] {url}  (attempt {attempt}/{RETRIES})")
                fetch(url, dest)
                return dest
            except (urllib.error.URLError, IOError, TimeoutError) as e:
                print(f"\n  failed: {e}")
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 451):
                    break
                time.sleep(10 * attempt)
        print("  switching to the next source")
    raise SystemExit("all download sources failed - try again later")


def extract(archive, out_dir):
    marker = out_dir / ".extracted"
    if marker.exists():
        return
    print(f"[extract] {archive.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)
    else:
        with tarfile.open(archive) as t:
            t.extractall(out_dir, filter="data") if hasattr(tarfile, "data_filter") \
                else t.extractall(out_dir)
    marker.touch()


def has_images(folder):
    return any(f.suffix.lower() in IMG_EXT for f in folder.iterdir() if f.is_file())


def group_flat_folder(folder):
    """Some mirrors ship every image in one folder, with the class encoded as
    the file name prefix (ADI-AAAWMSFI.png). Move them into class folders."""
    moved = 0
    for f in list(folder.iterdir()):
        if f.is_file() and f.suffix.lower() in IMG_EXT and "-" in f.stem:
            cls = f.stem.split("-", 1)[0]
            (folder / cls).mkdir(exist_ok=True)
            f.rename(folder / cls / f.name)
            moved += 1
    if moved:
        print(f"  grouped {moved} images by file name prefix")


def find_class_root(base):
    """Return the folder whose children are the class folders (at least two)."""
    for p in [base] + sorted(x for x in base.rglob("*") if x.is_dir()):
        if has_images(p):
            group_flat_folder(p)
        subs = [d for d in p.iterdir() if d.is_dir()]
        if len(subs) >= 2 and all(has_images(d) for d in subs):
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
        for split, urls in NCT_SOURCES.items():
            archive = download(urls, args.cache)
            d = args.cache / f"{split}_extracted"
            extract(archive, d)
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
