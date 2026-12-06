"""
Adds reference images of normal tissue from TCGA to the image bank.

TCGA collected "solid tissue normal" samples next to many tumours (sample
codes 10-19 in the barcode, e.g. TCGA-XX-XXXX-11A-...). They come from dozens
of hospitals and scanners and are mostly frozen sections, which makes the
bank more robust to images from other sources. Tumour slides are never used.

  python scripts/seed_tcga.py --list
  python scripts/seed_tcga.py --test
  python scripts/seed_tcga.py --slides 12 --patches 2 --scales 4.0,2.0,1.0,0.5,0.25

Slides are read over the network from NCI Imaging Data Commons; only the
tiles needed for each patch are fetched.
"""
import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_gtex import DEFAULT_SCALES, extract_from_slide  # noqa: E402

PREFIX = "tcga_"
NORMAL_SAMPLE = re.compile(r"^TCGA-\w{2}-\w{4}-1\d[A-Z]-")

SITE_MAP = {
    "Kidney": "kidney",
    "Breast": "breast",
    "Lung": "lung",
    "Ovary": "ovary",
    "Stomach": "stomach",
    "Prostate": "prostate",
    "Colon": "colon",
    "Rectum": "colon",
    "Thyroid": "thyroid",
    "Liver": "liver",
    "Esophagus": "esophagus",
    "Uterus": "uterus",
    "Pancreas": "pancreas",
    "Bladder": "bladder",
    "Thymus": "thymus",
    "Cervix": "cervix",
    "Brain": "cerebrum",
    "Adrenal cortex": "adrenal",
    "Skin": "skin",
    # "Head and Neck" mixes several sites and "Bile duct" normals are mostly
    # liver, so both are left out on purpose
}


def load_normal_slides():
    from idc_index import IDCClient

    client = IDCClient()
    client.fetch_index("sm_index")
    series = client.index[client.index.collection_id.str.startswith("tcga")][
        ["SeriesInstanceUID", "PatientID", "series_aws_url", "collection_id"]]
    sm = client.sm_index[["SeriesInstanceUID", "primaryAnatomicStructure_CodeMeaning",
                          "min_PixelSpacing_2sf", "ContainerIdentifier"]]
    df = series.merge(sm, on="SeriesInstanceUID")
    return df[df.ContainerIdentifier.astype(str).str.match(NORMAL_SAMPLE)]


def pick(df, key_filter, per_label, seed, done):
    rng = random.Random(seed)
    plan = {}
    for site, key in SITE_MAP.items():
        if key_filter and key not in key_filter:
            continue
        rows = df[df.primaryAnatomicStructure_CodeMeaning == site]
        rows = rows.drop_duplicates("PatientID").to_dict("records")
        rng.shuffle(rows)
        rows = [dict(r, site=site) for r in rows if r["SeriesInstanceUID"] not in done]
        plan.setdefault(key, [])
        donors = {r["PatientID"] for r in plan[key]}
        for r in rows:
            if len(plan[key]) >= per_label:
                break
            if r["PatientID"] not in donors:
                plan[key].append(r)
                donors.add(r["PatientID"])
    return plan


def main():
    from app import catalog
    from app.config import APPROVED_DIR, DATA_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", type=int, default=12, help="slides per label")
    ap.add_argument("--patches", type=int, default=2, help="patches per slide and magnification")
    ap.add_argument("--scales", default=DEFAULT_SCALES)
    ap.add_argument("--only", help="comma separated catalog keys")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--test", action="store_true", help="one slide of two labels")
    ap.add_argument("--no-rebuild", action="store_true")
    args = ap.parse_args()

    print("[index] loading the TCGA slide index...")
    df = load_normal_slides()

    if args.list:
        counts = df.primaryAnatomicStructure_CodeMeaning.value_counts()
        for site, n in counts.items():
            print(f"  {site:<24} {n:>5}  -> {SITE_MAP.get(site, '(not used)')}")
        return

    known = catalog.by_key()
    key_filter = set(args.only.split(",")) if args.only else None
    if args.test:
        key_filter = key_filter or {"kidney", "thyroid"}
        args.slides, args.no_rebuild = 1, True

    done_path = DATA_DIR / "cache" / "tcga_done.json"
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()

    plan = pick(df, key_filter, args.slides, args.seed, done)
    scales = [float(x) for x in args.scales.split(",")]
    jobs = [(k, r) for k, rows in plan.items() for r in rows if k in known]
    print(f"[plan] {len(jobs)} normal-tissue slides for {len(plan)} labels")

    counts, failed, started = {}, 0, time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for key, row in jobs:
            out_dir = APPROVED_DIR / key
            out_dir.mkdir(parents=True, exist_ok=True)
            futures[pool.submit(extract_from_slide, row, out_dir, args.patches, args.seed,
                                scales, PREFIX)] = (key, row)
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
            print(f"  [{i}/{len(jobs)}] {key:<14} {row['collection_id']:<10} {status}", flush=True)
            if i % 10 == 0:
                done_path.write_text(json.dumps(sorted(done)))
    done_path.write_text(json.dumps(sorted(done)))

    print(f"\nfinished in {(time.time() - started) / 60:.1f} min, {failed} slides failed")
    for key, n in sorted(counts.items()):
        print(f"  {key:<20} {n:>4}  ({known[key]['fa']})")
    if not counts:
        raise SystemExit("no patches were extracted")
    if args.test:
        print("\nTest finished. Run without --test to add images for every organ.")


if __name__ == "__main__":
    main()
