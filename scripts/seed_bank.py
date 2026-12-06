"""
Fills the image bank with labelled reference images from the public NuInsSeg
dataset (665 H&E patches from 31 human and mouse organs, CC BY 4.0).

  sudo -u histoscope /opt/histoscope/venv/bin/python scripts/seed_bank.py

Only the raw tissue images are used (the segmentation masks are skipped).
Images are copied to data/approved/<label>/ so they also show up in the admin
export, then the bank embeddings are rebuilt.

Mahbod et al., NuInsSeg, Scientific Data 11, 295 (2024).
https://doi.org/10.1038/s41597-024-03117-2
"""
import argparse
import io
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

SOURCES = [
    # the API endpoint is not behind Zenodo's browser check
    "https://zenodo.org/api/records/10518968/files/NuInsSeg.zip/content",
    "https://zenodo.org/records/10518968/files/NuInsSeg.zip?download=1",
]
ARCHIVE = "NuInsSeg.zip"
CHUNK = 1024 * 1024
RETRIES = 4
PREFIX = "nuinsseg_"

# keyword in the organ folder name -> catalog key
ORGAN_MAP = [
    ("cerebellum", "cerebellum"),
    ("cerebrum", "cerebrum"),
    ("brain", "cerebrum"),
    ("colon", "colon"),
    ("rectum", "colon"),
    ("epiglottis", "epiglottis"),
    ("jejunum", "small_intestine"),
    ("kidney", "kidney"),
    ("liver", "liver"),
    ("lung", "lung"),
    ("muscle", "skeletal_muscle"),
    ("oesophagus", "esophagus"),
    ("esophagus", "esophagus"),
    ("tonsil", "tonsil"),
    ("pancreas", "pancreas"),
    ("peritoneum", "peritoneum"),
    ("placenta", "placenta"),
    ("saliv", "salivary_gland"),  # the dataset spells it "salivory"
    ("spleen", "spleen"),
    ("stomach", "stomach"),
    ("cardia", "stomach"),
    ("pylorus", "stomach"),
    ("testis", "testis"),
    ("tongue", "tongue"),
    ("umbilical", "umbilical_cord"),
    ("bladder", "bladder"),
    ("bone", "bone"),
    ("femur", "bone"),
    ("fat", "adipose_tissue"),
    ("heart", "heart"),
    ("thymus", "thymus"),
]

# organs in the dataset that are not in the default catalog
EXTRA_CATALOG = [
    ("epiglottis", "اپی‌گلوت", "epiglottis with an elastic cartilage core covered by stratified squamous epithelium", "organ"),
    ("peritoneum", "صفاق", "peritoneum with flat mesothelium over loose connective tissue and fat", "organ"),
    ("umbilical_cord", "بند ناف", "umbilical cord with gelatinous Wharton jelly and thick-walled umbilical vessels", "organ"),
]

MASK_WORDS = re.compile(r"mask|label|ambiguous|vague|distance|boundary|weight|overlay", re.I)
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def fetch(url, dest):
    tmp = dest.with_name(dest.name + ".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "histoscope/1.0 (dataset download)", "Accept": "*/*"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        if done and resp.status != 206:
            done = 0
        total = resp.length + done if resp.length else 0
        with open(tmp, "ab" if done else "wb") as f:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / total * 100:5.1f}%  ({done / 1e6:.0f} / {total / 1e6:.0f} MB)",
                          end="", flush=True)
    print()
    if total and done < total:
        raise IOError("connection closed before the download finished")
    tmp.rename(dest)


def download(cache):
    dest = cache / ARCHIVE
    if dest.exists():
        print(f"[skip] {dest} already downloaded")
        return dest
    for url in SOURCES:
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
    raise SystemExit(
        "\nDownload failed. Download NuInsSeg.zip in a browser from\n"
        "  https://zenodo.org/records/10518968\n"
        f"and pass it with:  --zip /path/to/NuInsSeg.zip")


def organ_key(folder):
    name = folder.lower()
    for word, key in ORGAN_MAP:
        if word in name:
            return key
    return None


def tissue_images(zf):
    """Yield (organ folder, member name) for raw tissue images only."""
    for name in zf.namelist():
        if not name.lower().endswith(IMG_EXT):
            continue
        parts = [p for p in name.split("/") if p]
        if len(parts) < 2:
            continue
        dirs = parts[:-1]
        if any(MASK_WORDS.search(d) for d in dirs):
            continue
        tissue_idx = next((i for i, d in enumerate(dirs) if "tissue" in d.lower()
                           and "image" in d.lower()), None)
        if tissue_idx is not None:
            if tissue_idx == 0:
                continue
            organ = dirs[tissue_idx - 1]
        else:
            organ = dirs[-1]
        yield organ, name


def main():
    from app import catalog
    from app.config import APPROVED_DIR, DATA_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, help="use an already downloaded NuInsSeg.zip")
    ap.add_argument("--cache", type=Path, default=DATA_DIR / "cache")
    ap.add_argument("--per-label", type=int, default=40, help="max images per label")
    ap.add_argument("--keep-archive", action="store_true")
    ap.add_argument("--no-rebuild", action="store_true",
                    help="only copy images; rebuild the bank later from the admin panel")
    args = ap.parse_args()

    args.cache.mkdir(parents=True, exist_ok=True)
    archive = args.zip or download(args.cache)

    known = catalog.by_key()
    for key, fa, en, group in EXTRA_CATALOG:
        if key not in known:
            catalog.add(key, fa, en, group)
            print(f"[catalog] added {key}")
    known = catalog.by_key()

    from PIL import Image

    counts, skipped = {}, set()
    with zipfile.ZipFile(archive) as zf:
        for organ, member in tissue_images(zf):
            key = organ_key(organ)
            if key is None or key not in known:
                skipped.add(organ)
                continue
            if counts.get(key, 0) >= args.per_label:
                continue
            dest_dir = APPROVED_DIR / key
            dest_dir.mkdir(parents=True, exist_ok=True)
            stem = re.sub(r"[^\w\-]+", "_", f"{organ}_{Path(member).stem}").strip("_")
            dest = dest_dir / f"{PREFIX}{stem}.png"
            if not dest.exists():
                with Image.open(io.BytesIO(zf.read(member))) as img:
                    img.convert("RGB").save(dest, "PNG")
            counts[key] = counts.get(key, 0) + 1

    if not counts:
        raise SystemExit("no tissue images found in the archive - the layout may have changed")

    print("\nimages per label:")
    for key, n in sorted(counts.items()):
        print(f"  {key:<20} {n:>3}  ({known[key]['fa']})")
    if skipped:
        print("skipped folders:", ", ".join(sorted(skipped)))

    if not args.keep_archive and not args.zip:
        archive.unlink(missing_ok=True)

    if args.no_rebuild:
        print("\nImages copied. Rebuild the bank from the admin panel.")
        return

    from app.foundation import foundation
    if not foundation.ready:
        print(f"\nfoundation model not available ({foundation.error}).")
        print("Images were copied; rebuild the bank from the admin panel once the model is installed.")
        return
    print("\n[bank] computing embeddings (a few minutes on CPU)...")
    n = foundation.bank_rebuild(APPROVED_DIR)
    print(f"[bank] {n} images in the bank. Restart the service to load it.")


if __name__ == "__main__":
    main()
