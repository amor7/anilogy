"""
Adds reference images of normal human tissue from the GTEx project
(25,503 H&E whole slide images from ~40 tissue sites, CC BY) to the image bank.

Slides are read over the network from the public NCI Imaging Data Commons
bucket. Only the tiles needed for each patch are fetched, so a whole slide is
never downloaded.

  python scripts/seed_gtex.py --list                 show the tissue mapping
  python scripts/seed_gtex.py --test                 1 slide of 2 tissues, no bank rebuild
  python scripts/seed_gtex.py                        full run
  python scripts/seed_gtex.py --only thyroid,prostate --slides 20

Patches are taken at two magnifications (about 20x and 10x) so the bank covers
both close-up and wider photos.

GTEx Consortium, The GTEx Consortium atlas of genetic regulatory effects
across human tissues, Science 369 (2020). Images via NCI Imaging Data Commons.
"""
import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

PREFIX = "gtex_"
PATCH = 512
DEFAULT_SCALES = "0.5,1.0"  # microns per pixel: 0.25 ~40x, 0.5 ~20x, 1.0 ~10x

GTEX_MAP = {
    "Skin of lower leg": "skin",
    "Skin of suprapubic region": "skin",
    "Skeletal muscle": "skeletal_muscle",
    "Tibial artery": "artery",
    "Aorta": "artery",
    "Coronary artery": "artery",
    "Tibial nerve": "peripheral_nerve",
    "Adipose tissue": "adipose_tissue",
    "Omentum": "adipose_tissue",
    "Esophageal mucous membrane": "esophagus",
    # these sites are sampled from the muscle layer only
    "Esophageal muscle": "smooth_muscle",
    "Sigmoid colon": "smooth_muscle",
    "Gastroesophageal junction": "smooth_muscle",
    "Stomach": "stomach",
    "Transverse colon": "colon",
    "Ileum": "small_intestine",
    "Thyroid": "thyroid",
    "Breast": "breast",
    "Spleen": "spleen",
    "Pancreas": "pancreas",
    "Lung": "lung",
    "Heart": "heart",
    "Auricular appendage": "heart",
    "Adrenal gland": "adrenal",
    "Liver": "liver",
    "Prostate": "prostate",
    "Testis": "testis",
    "Renal cortex": "kidney",
    "Renal medulla": "kidney",
    "Cerebral cortex": "cerebrum",
    "Cerebellum": "cerebellum",
    "Pituitary": "pituitary",
    "Ovary": "ovary",
    "Uterus": "uterus",
    "Fallopian tube": "fallopian_tube",
    "Endocervix": "cervix",
    "Exocervix": "cervix",
    "Vagina": "vagina",
    "Minor salivary gland": "salivary_gland",
    "Urinary bladder": "bladder",
}

EXTRA_CATALOG = [
    ("vagina", "واژن", "vagina with non-keratinized stratified squamous epithelium over dense lamina propria", "organ"),
    ("cervix", "دهانه رحم", "uterine cervix with mucinous endocervical glands and squamous ectocervix", "organ"),
]


# ---------- slide selection ----------

def load_gtex_index():
    from idc_index import IDCClient

    client = IDCClient()
    client.fetch_index("sm_index")
    series = client.index[client.index.collection_id == "gtex"][
        ["SeriesInstanceUID", "PatientID", "series_aws_url", "series_size_MB"]]
    sm = client.sm_index[["SeriesInstanceUID", "primaryAnatomicStructure_CodeMeaning",
                          "min_PixelSpacing_2sf"]]
    return series.merge(sm, on="SeriesInstanceUID")


def pick_slides(df, key_filter, slides_per_label, seed, done):
    """Spread each label's budget across its GTEx sites and across donors."""
    rng = random.Random(seed)
    plan = {}
    by_label = {}
    for site, key in GTEX_MAP.items():
        if key_filter and key not in key_filter:
            continue
        by_label.setdefault(key, []).append(site)
    for key, sites in by_label.items():
        per_site = math.ceil(slides_per_label / len(sites))
        chosen, donors = [], set()
        for site in sites:
            rows = df[df.primaryAnatomicStructure_CodeMeaning == site]
            rows = rows.drop_duplicates("PatientID").to_dict("records")
            rng.shuffle(rows)
            rows = [r for r in rows
                    if r["SeriesInstanceUID"] not in done and r["PatientID"] not in donors]
            for r in rows[:per_site]:
                donors.add(r["PatientID"])
                chosen.append(dict(r, site=site))
        plan[key] = chosen[:slides_per_label]
    return plan


# ---------- patch extraction ----------

def tissue_mask(rgb):
    """Boolean mask of stained tissue on an RGB uint8 array."""
    arr = rgb.astype(np.float32)
    mx, mn = arr.max(axis=2), arr.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1)
    return (sat > 0.08) & (mx > 50) & (mx < 245)


def candidate_points(mask, footprint, count, rng, min_fraction=0.75, tries=400):
    """Random top-left positions (thumbnail pixels) whose footprint is mostly tissue."""
    h, w = mask.shape
    fw, fh = max(1, int(round(footprint[0]))), max(1, int(round(footprint[1])))
    if fw >= w or fh >= h:
        return []
    ys, xs = np.nonzero(mask[: h - fh, : w - fw])
    if len(xs) == 0:
        return []
    integral = np.pad(mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    points = []
    for _ in range(tries):
        i = rng.randrange(len(xs))
        x, y = int(xs[i]), int(ys[i])
        total = (integral[y + fh, x + fw] - integral[y, x + fw]
                 - integral[y + fh, x] + integral[y, x])
        if total / (fw * fh) >= min_fraction:
            if all(abs(x - px) > fw or abs(y - py) > fh for px, py in points):
                points.append((x, y))
                if len(points) >= count:
                    break
    return points


def slide_mpp(slide, fallback):
    try:
        mpp = slide.mpp
        value = float(getattr(mpp, "width", mpp))
        if 0.05 < value < 5:
            return value
    except Exception:
        pass
    return float(fallback) * 1000 if fallback and float(fallback) < 0.01 else 0.5


def extract_from_slide(row, out_dir, patches_per_scale, seed, scales, prefix=PREFIX):
    from wsidicom import WsiDicom

    url = row["series_aws_url"].rstrip("*").rstrip("/") + "/"
    rng = random.Random(f"{seed}-{row['SeriesInstanceUID']}")
    saved = []
    with WsiDicom.open(url, file_options={"s3": {"anon": True}}) as slide:
        base_w, base_h = slide.size.width, slide.size.height
        base_mpp = slide_mpp(slide, row.get("min_PixelSpacing_2sf"))
        thumb = np.asarray(slide.read_thumbnail((1024, 1024)).convert("RGB"))
        mask = tissue_mask(thumb)
        tw, th = mask.shape[1], mask.shape[0]
        for target in scales:
            level = max(0, int(round(math.log2(target / base_mpp))))
            down = 2 ** level
            lw, lh = base_w // down, base_h // down
            # finer than the scan itself (e.g. 40x from a 20x scan): read a
            # smaller field and enlarge it to the patch size
            read = PATCH if target >= base_mpp * 0.75 else max(64, int(round(PATCH * target / base_mpp)))
            footprint = (read * tw / lw, read * th / lh)
            # wide fields (5x and below) show organ architecture and usually
            # include some tissue edge, so they need less tissue coverage
            wide = target > 1.5
            points = candidate_points(mask, footprint, patches_per_scale, rng,
                                      min_fraction=0.5 if wide else 0.75)
            for n, (x, y) in enumerate(points):
                lx, ly = int(x * lw / tw), int(y * lh / th)
                if lx + read > lw or ly + read > lh:
                    continue
                patch = slide.read_region((lx, ly), level, (read, read)).convert("RGB")
                if read != PATCH:
                    patch = patch.resize((PATCH, PATCH), Image.BICUBIC)
                if tissue_mask(np.asarray(patch)).mean() < (0.3 if wide else 0.5):
                    continue
                uid = row["SeriesInstanceUID"].replace(".", "")[-14:]
                mag = 10 / target
                mag_text = f"{mag:g}".replace(".", "p")
                name = f"{prefix}{uid}_{mag_text}x_{n}.jpg"
                patch.save(out_dir / name, "JPEG", quality=92)
                saved.append(name)
    return saved


# ---------- main ----------

def main():
    from app import catalog
    from app.config import APPROVED_DIR, DATA_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", type=int, default=12, help="slides per label")
    ap.add_argument("--patches", type=int, default=3, help="patches per slide and magnification")
    ap.add_argument("--scales", default=DEFAULT_SCALES,
                    help="microns per pixel, comma separated: 0.25 ~40x, 0.5 ~20x, "
                         "1.0 ~10x, 2.0 ~5x, 4.0 ~2.5x")
    ap.add_argument("--only", help="comma separated catalog keys")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--list", action="store_true", help="show available slides per label and exit")
    ap.add_argument("--test", action="store_true", help="one slide from two labels, no bank rebuild")
    ap.add_argument("--no-rebuild", action="store_true")
    args = ap.parse_args()

    known = catalog.by_key()
    for key, fa, en, group in EXTRA_CATALOG:
        if key not in known:
            catalog.add(key, fa, en, group)
            print(f"[catalog] added {key}")
    known = catalog.by_key()

    print("[index] loading the GTEx slide index...")
    df = load_gtex_index()

    if args.list:
        counts = df.primaryAnatomicStructure_CodeMeaning.value_counts()
        for site, n in counts.items():
            print(f"  {site:<30} {n:>5}  -> {GTEX_MAP.get(site, '(not used)')}")
        return

    key_filter = set(args.only.split(",")) if args.only else None
    if args.test:
        key_filter = key_filter or {"thyroid", "prostate"}
        args.slides, args.no_rebuild = 1, True

    done_path = DATA_DIR / "cache" / "gtex_done.json"
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()

    plan = pick_slides(df, key_filter, args.slides, args.seed, done)
    scales = [float(x) for x in args.scales.split(",")]
    jobs = [(key, row) for key, rows in plan.items() for row in rows if key in known]
    print(f"[plan] {len(jobs)} slides for {len(plan)} labels")

    counts, failed = {}, 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for key, row in jobs:
            out_dir = APPROVED_DIR / key
            out_dir.mkdir(parents=True, exist_ok=True)
            futures[pool.submit(extract_from_slide, row, out_dir, args.patches, args.seed,
                                scales)] = (key, row)
        for i, fut in enumerate(as_completed(futures), 1):
            key, row = futures[fut]
            try:
                saved = fut.result()
                counts[key] = counts.get(key, 0) + len(saved)
                done.add(row["SeriesInstanceUID"])
                status = f"{len(saved)} patches"
            except Exception as e:
                failed += 1
                status = f"failed: {type(e).__name__}: {str(e)[:120]}"
            print(f"  [{i}/{len(jobs)}] {key:<18} {row['site']:<28} {status}", flush=True)
            if i % 10 == 0:
                done_path.write_text(json.dumps(sorted(done)))
    done_path.write_text(json.dumps(sorted(done)))

    print(f"\nfinished in {(time.time() - started) / 60:.1f} min, {failed} slides failed")
    print("patches per label:")
    for key, n in sorted(counts.items()):
        print(f"  {key:<20} {n:>4}  ({known[key]['fa']})")

    if not counts:
        raise SystemExit("no patches were extracted")
    if args.no_rebuild:
        if args.test:
            print("\nTest finished. Run without --test to add images for every tissue.")
        return

    from app.foundation import foundation
    if not foundation.ready:
        print(f"foundation model not available ({foundation.error}); rebuild the bank later.")
        return
    print("\n[bank] computing embeddings for the whole bank (several minutes on CPU)...")
    n = foundation.bank_rebuild(APPROVED_DIR)
    print(f"[bank] {n} images in the bank")
    for group, r in foundation.probe_report.items():
        print(f"  {group}: held-out accuracy {r['heldout_accuracy'] * 100:.1f}% "
              f"({r['labels']} labels, {r['heldout_images']} test images)")


if __name__ == "__main__":
    main()
