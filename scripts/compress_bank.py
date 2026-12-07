"""
Frees disk space in data/approved without changing what the bank knows:
  * PNG images are saved as JPEG (quality 88) and renamed in the bank index
  * large JPEGs are saved again at quality 88
  * identical files under two labels (e.g. heart -> cardiac muscle) become
    hard links, so they take space once

Run it with the web service stopped (the histoscope command does that).
The bank vectors are kept: the visual change at this quality is far below
what the features react to.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from app.config import APPROVED_DIR, DATA_DIR  # noqa: E402

QUALITY = 88
REENCODE_ABOVE = 90 * 1024  # bytes


def digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    meta_path = DATA_DIR / "bank" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    renamed = {}
    before = sum(f.stat().st_size for f in APPROVED_DIR.rglob("*") if f.is_file())

    files = [f for f in APPROVED_DIR.rglob("*") if f.is_file()]
    for n, f in enumerate(files, 1):
        ext = f.suffix.lower()
        try:
            if ext == ".png":
                target = f.with_suffix(".jpg")
                if target.exists():
                    continue
                with Image.open(f) as img:
                    img.convert("RGB").save(target, "JPEG", quality=QUALITY)
                renamed[(f.parent.name, f.name)] = target.name
                f.unlink()
            elif ext in (".jpg", ".jpeg") and f.stat().st_size > REENCODE_ABOVE and f.stat().st_nlink == 1:
                tmp = f.with_name(f.name + ".tmp")
                with Image.open(f) as img:
                    img.convert("RGB").save(tmp, "JPEG", quality=QUALITY)
                if tmp.stat().st_size < f.stat().st_size:
                    tmp.replace(f)
                else:
                    tmp.unlink()
        except OSError as e:
            print(f"  skipped {f}: {e}")
        if n % 1000 == 0:
            print(f"  {n}/{len(files)} images")

    # identical files under different labels -> one copy, several names
    seen, linked = {}, 0
    for f in sorted(APPROVED_DIR.rglob("*")):
        if not f.is_file():
            continue
        key = (f.stat().st_size, digest(f))
        first = seen.get(key)
        if first is None:
            seen[key] = f
        elif not os.path.samefile(first, f):
            f.unlink()
            os.link(first, f)
            linked += 1

    if renamed:
        for m in meta:
            new = renamed.get((m["label"], m["file"]))
            if new:
                m["file"] = new
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    seen_inodes, after = set(), 0
    for f in APPROVED_DIR.rglob("*"):
        if f.is_file():
            st = f.stat()
            if st.st_ino not in seen_inodes:
                seen_inodes.add(st.st_ino)
                after += st.st_size
    print(f"[done] {len(renamed)} PNG -> JPEG, {linked} duplicates linked")
    print(f"[done] {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
