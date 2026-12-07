"""
Adds your own labelled images to the image bank.

Put the images in one folder per label. The folder name can be the label key
(liver, kidney, smooth_muscle, ...) or its Persian name (کبد, کلیه, ...):

    my_images/
        liver/      img1.jpg img2.jpg ...
        کلیه/       a.png b.jpg ...

Give the folder itself or a zip of it. Run "--list" to see every label.
Photos taken with a phone through the eyepiece and scanned images both work.
"""
import argparse
import hashlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import catalog  # noqa: E402
from app.config import APPROVED_DIR  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
MAX_SIDE = 1600
PREFIX = "own_"


def normalize(name):
    name = name.strip().lower().replace("‌", " ").replace("ي", "ی").replace("ك", "ک")
    return " ".join(name.replace("-", " ").replace("_", " ").split())


def label_index():
    index = {}
    for e in catalog.load():
        index[normalize(e["key"])] = e["key"]
        index[normalize(e["fa"])] = e["key"]
        # "پانکراس (لوزالمعده)" can also be written as just "پانکراس"
        short = e["fa"].split("(")[0]
        index.setdefault(normalize(short), e["key"])
    return index


def print_labels():
    for group, title in catalog.GROUPS.items():
        print(f"\n{title} ({group}):")
        for e in catalog.load():
            if e["group"] == group:
                print(f"  {e['key']:<24} {e['fa']}")


def label_folders(root):
    """Folders holding images; a zip often wraps everything in one extra folder."""
    dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "__MACOSX"))]
    loose = [f for f in root.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXT]
    if len(dirs) == 1 and not loose:
        inner = [d for d in dirs[0].iterdir() if d.is_dir()]
        if inner:
            return label_folders(dirs[0])
    return dirs, loose


def save(src, label):
    data = src.read_bytes()
    digest = hashlib.md5(data).hexdigest()[:12]
    out_dir = APPROVED_DIR / label
    out = out_dir / f"{PREFIX}{digest}.jpg"
    if out.exists():
        return "duplicate"
    img = Image.open(src)
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    if min(img.size) < 96:
        return "too small"
    out_dir.mkdir(parents=True, exist_ok=True)
    img.save(out, "JPEG", quality=90)
    return "added"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", help="folder or zip with one sub-folder per label")
    ap.add_argument("--list", action="store_true", help="show every label name you can use")
    args = ap.parse_args()

    if args.list or not args.source:
        print_labels()
        return

    src = Path(args.source)
    if not src.exists():
        raise SystemExit(f"not found: {src}")
    tmp = None
    if src.is_file() and src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                # zips made on Windows store Persian names in cp437 unless flagged utf-8
                if not info.flag_bits & 0x800:
                    try:
                        info.filename = info.filename.encode("cp437").decode("utf-8")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        pass
                z.extract(info, tmp)
        src = tmp

    try:
        index = label_index()
        dirs, loose = label_folders(src)
        if loose:
            print(f"[!] {len(loose)} images are not inside a label folder and were skipped")
        totals = {"added": 0, "duplicate": 0, "too small": 0, "unreadable": 0}
        unknown = []
        for d in sorted(dirs):
            label = index.get(normalize(d.name))
            if not label:
                unknown.append(d.name)
                continue
            files = [f for f in d.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXT]
            counts = {}
            for f in files:
                try:
                    result = save(f, label)
                except Exception:
                    result = "unreadable"
                counts[result] = counts.get(result, 0) + 1
                totals[result] += 1
            print(f"  {d.name} -> {label}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
        if unknown:
            print("\n[!] these folder names match no label and were skipped:")
            for name in unknown:
                print(f"    {name}")
            print("    see the names you can use with: sudo histoscope import --list")
        print(f"\n[import] {totals['added']} new images, {totals['duplicate']} already there, "
              f"{totals['too small'] + totals['unreadable']} skipped")
        sys.exit(0 if totals["added"] else 3)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
