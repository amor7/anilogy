"""
Adds tissue-type reference images from the Atlas of Digital Pathology v2
(ADPv2, part I: healthy colon tissue patches with hierarchical tissue labels,
CC BY-NC 4.0 - non-commercial use only).

Only patches with one clear main structure are used (see classify). The dataset is
44 GB, so nothing is downloaded whole: the small label files are read first,
then only the chosen images are pulled out of the remote zip archives with
HTTP range requests.

  python scripts/seed_adpv2.py --inspect        print the label file layout
  python scripts/seed_adpv2.py --per-label 120

Yang et al., ADPv2: A Hierarchical Histological Tissue Type-Annotated Dataset
for Potential Biomarker Discovery of Colorectal Disease (2025).
https://zenodo.org/records/15307021
"""
import argparse
import csv
import io
import random
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

RECORD = "https://zenodo.org/api/records/15307021/files"
BATCHES = range(1, 13)
PREFIX = "adp_"
UA = {"User-Agent": "histoscope/1.0 (dataset download)", "Accept": "*/*"}

# Patches carry several labels at once (connective tissue, vessels and blood
# cells sit in almost every field). Each patch is classified by its main
# structure; the codes below only count as background.
EPITHELIUM = {"SE", "SS", "NSM", "KSE", "SCL", "F", "VESGC", "BBNGC", "GD", "GL", "ST",
              "CG", "OG", "PG", "BG", "SBC", "LBC", "MG", "EMG", "AMG"}
SQUAMOUS = {"SS", "NSM", "KSE"}
COLUMNAR = {"SCL", "F", "VESGC", "BBNGC", "SBC", "LBC", "GD", "GL"}
MUCOUS_GLANDS = {"MG", "EMG", "AMG"}
NERVE = {"NT", "NF", "GC"}
MAIN = {"SMC": "smooth_muscle", "AT": "adipose_tissue", "LA": "lymphoid_tissue"}
CONNECTIVE = {"CT", "LP", "FB"}


def classify(positive):
    """Catalog key for a patch with one clear main structure, else None."""
    epi = positive & EPITHELIUM
    others = {MAIN[c] for c in positive & MAIN.keys()}
    if positive & NERVE:
        others.add("nervous_tissue")
    if epi:
        if others:
            return None  # epithelium next to muscle, fat... : not one tissue
        kinds = set()
        if epi & SQUAMOUS:
            kinds.add("stratified_squamous_epithelium")
        if epi & MUCOUS_GLANDS:
            kinds.add("glandular_tissue")
        if epi & COLUMNAR:
            kinds.add("simple_columnar_epithelium")
        return kinds.pop() if len(kinds) == 1 else None
    if len(others) == 1:
        return others.pop()
    if others:
        return None
    if positive & CONNECTIVE:
        return "loose_connective_tissue"
    if "RBC" in positive and positive <= {"RBC", "V"}:
        return "blood"
    return None


def url(name):
    return f"{RECORD}/{name}/content"


def fetch_bytes(u, retries=4):
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt}: {e}")
            time.sleep(5 * attempt)


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with a block cache,
    so zipfile can read the central directory and single members."""

    BLOCK = 1 << 20

    def __init__(self, u):
        self.url = u
        self.pos = 0
        self.cache = {}
        req = urllib.request.Request(u, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.url = r.geturl()  # follow the redirect once
            total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1]
        if not total.isdigit():
            raise IOError("server does not support range requests")
        self.size = int(total)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _block(self, index):
        if index not in self.cache:
            start = index * self.BLOCK
            end = min(start + self.BLOCK, self.size) - 1
            for attempt in range(1, 5):
                try:
                    req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        self.cache[index] = r.read()
                    break
                except (urllib.error.URLError, TimeoutError):
                    if attempt == 4:
                        raise
                    time.sleep(3 * attempt)
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[index]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            index, offset = divmod(self.pos, self.BLOCK)
            chunk = self._block(index)[offset:offset + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def parse_labels(text):
    """Return {patch id: set of positive codes}. Patches annotated more than
    once keep only the codes every annotation agrees on."""
    rows = list(csv.reader(io.StringIO(text)))
    header = [h.strip() for h in rows[0]]
    codes = header[1:]
    labels, width_issue = {}, 0
    for row in rows[1:]:
        if not row:
            continue
        values = row[1:]
        if len(values) != len(codes):
            width_issue += 1
            n = min(len(values), len(codes))
            values, used = values[-n:], codes[-n:]
        else:
            used = codes
        positive = {c for c, v in zip(used, values) if v.strip() == "1"}
        pid = row[0].strip()
        labels[pid] = labels[pid] & positive if pid in labels else positive
    return labels, codes, width_issue


def main():
    from app import catalog
    from app.config import APPROVED_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=120)
    ap.add_argument("--batches", default="1,2,3,4,5,6,7,8,9,10,11,12",
                    help="batches to read; stops early once every label is full")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--no-rebuild", action="store_true")
    ap.add_argument("--allow-width-mismatch", action="store_true",
                    help="align short rows to the last header columns (only after --inspect)")
    args = ap.parse_args()

    batches = [int(b) for b in args.batches.split(",")]
    known = catalog.by_key()
    rng = random.Random(args.seed)

    if args.inspect:
        text = fetch_bytes(url("colon_annotations_batch_1.csv")).decode("utf-8", "replace")
        labels, codes, issues = parse_labels(text)
        print("columns:", codes)
        print("rows:", len(labels), "rows with a different width:", issues)
        used = EPITHELIUM | NERVE | MAIN.keys() | CONNECTIVE | {"RBC", "V"}
        print("codes used:", sorted(c for c in codes if c in used))
        print("codes not in the file:", sorted(c for c in used if c not in codes))
        tally = {}
        for pos in labels.values():
            k = classify(pos)
            if k:
                tally[k] = tally.get(k, 0) + 1
        print("usable patches per label:", dict(sorted(tally.items())))
        zf = zipfile.ZipFile(RemoteFile(url("colon_batch_1.zip")))
        print("archive entries:", len(zf.namelist()), "first:", zf.namelist()[:5])
        return

    counts = {}
    for b in batches:
        targets = {"stratified_squamous_epithelium", "simple_columnar_epithelium",
                   "glandular_tissue", "smooth_muscle", "adipose_tissue", "lymphoid_tissue",
                   "nervous_tissue", "loose_connective_tissue", "blood"}
        if all(counts.get(k, 0) >= args.per_label for k in targets if k in known):
            break
        print(f"[batch {b}] reading labels")
        text = fetch_bytes(url(f"colon_annotations_batch_{b}.csv")).decode("utf-8", "replace")
        labels, codes, issues = parse_labels(text)
        if issues and not args.allow_width_mismatch:
            raise SystemExit(
                f"\n{issues} label rows do not match the header width, so columns could be\n"
                "misread. Run with --inspect and check the output before importing.")
        wanted = {}
        for pid, pos in labels.items():
            k = classify(pos)
            if k and k in known:
                wanted.setdefault(k, []).append(pid)
        print("  usable patches:", {k: len(v) for k, v in sorted(wanted.items())})

        print(f"[batch {b}] opening archive (only the needed images are read)")
        zf = zipfile.ZipFile(RemoteFile(url(f"colon_batch_{b}.zip")))
        by_id = {}
        for name in zf.namelist():
            stem = Path(name).stem
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                by_id.setdefault(stem, name)
                by_id.setdefault(stem.split("_")[0], name)

        from PIL import Image
        for key, ids in sorted(wanted.items()):
            rng.shuffle(ids)
            room = args.per_label - counts.get(key, 0)
            out_dir = APPROVED_DIR / key
            out_dir.mkdir(parents=True, exist_ok=True)
            for pid in ids:
                if room <= 0:
                    break
                member = by_id.get(pid)
                if not member:
                    continue
                dest = out_dir / f"{PREFIX}{pid}_b{b}.jpg"
                if not dest.exists():
                    with Image.open(io.BytesIO(zf.read(member))) as img:
                        img.convert("RGB").save(dest, "JPEG", quality=92)
                counts[key] = counts.get(key, 0) + 1
                room -= 1
            print(f"  {key:<32} {counts.get(key, 0):>4}")

    print("\nimages per label:")
    for key, n in sorted(counts.items()):
        print(f"  {key:<32} {n:>4}  ({known[key]['fa']})")
    if not counts:
        raise SystemExit("no images were matched - run with --inspect and check the layout")


if __name__ == "__main__":
    main()
