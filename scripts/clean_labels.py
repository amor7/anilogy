"""
Finds reference images whose label is very likely wrong for what they show
(e.g. a "bladder" sample that is only the muscle wall, or an "esophagus"
normal that is really gastric mucosa) and moves them to data/quarantine/.

Images from the judged sources (default: TCGA) are scored by a classifier
trained only on the trusted sources (GTEx and NuInsSeg, sampled from the named
organ site), so mislabeled images cannot vouch for each other. An image is
flagged when its label is not in the model's top 3 with under 5% probability,
or when the model is confident (60%+) it shows another organ and gives its
label 15% or less.

  python scripts/clean_labels.py                 report only
  python scripts/clean_labels.py --apply         move flagged images and drop them from the bank
  python scripts/clean_labels.py --restore       move every quarantined image back
                                                 (then run: histoscope rebuild-bank --update)

Only organ labels from the chosen sources are judged (default: tcga). Nothing
is deleted.
"""
import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import catalog  # noqa: E402
from app.config import APPROVED_DIR, DATA_DIR  # noqa: E402
from app.probe import LinearProbe, slide_id  # noqa: E402

TOP = 3
MAX_PROB = 0.05
CONFIDENT_OTHER = 0.60
WEAK_OWN = 0.15
TRUSTED = ("gtex_", "nuinsseg_")
QUARANTINE = DATA_DIR / "quarantine"


def restore():
    moved = 0
    for f in QUARANTINE.rglob("*"):
        if f.is_file():
            dest = APPROVED_DIR / f.parent.name / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), dest)
            moved += 1
    print(f"[restore] {moved} images moved back. Now run: sudo histoscope rebuild-bank --update")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--sources", default="tcga", help="file prefixes to judge, comma separated")
    args = ap.parse_args()

    if args.restore:
        restore()
        return

    bank = DATA_DIR / "bank"
    X = np.load(bank / "vectors.npy").astype(np.float64)
    meta = json.loads((bank / "meta.json").read_text(encoding="utf-8"))
    entries = catalog.by_key()
    prefixes = tuple(p.strip() + "_" for p in args.sources.split(","))
    organ = [i for i, m in enumerate(meta) if entries.get(m["label"], {}).get("group") == "organ"]
    trusted = [i for i in organ if meta[i]["file"].startswith(TRUSTED)]
    labels = sorted({meta[i]["label"] for i in trusted})
    idx = {k: n for n, k in enumerate(labels)}
    judged_rows = np.array([i for i in organ if meta[i]["file"].startswith(prefixes)
                            and meta[i]["label"] in idx])
    if not len(judged_rows):
        print("nothing to judge")
        return

    print(f"training the judge on {len(trusted)} trusted images ({len(labels)} organs)")
    probe = LinearProbe(labels).fit(X[trusted], np.array([idx[meta[i]["label"]] for i in trusted]))
    rows = judged_rows
    y = np.array([idx[meta[i]["label"]] for i in rows])
    proba = probe.predict_proba(X[rows])

    rank = (proba > proba[np.arange(len(y)), y][:, None]).sum(1)
    p_true = proba[np.arange(len(y)), y]
    p_top = proba.max(1)
    judged = np.ones(len(rows), dtype=bool)
    flagged = ((rank >= TOP) & (p_true < MAX_PROB)) | ((p_top >= CONFIDENT_OTHER) & (rank > 0) & (p_true <= WEAK_OWN))

    per_label = Counter(meta[rows[j]]["label"] for j in np.flatnonzero(flagged))
    total = Counter(meta[rows[j]]["label"] for j in np.flatnonzero(judged))
    looks_like = defaultdict(Counter)
    for j in np.flatnonzero(flagged):
        looks_like[meta[rows[j]]["label"]][labels[proba[j].argmax()]] += 1

    print(f"\n{flagged.sum()} of {judged.sum()} judged images look mislabeled:")
    for label, n in per_label.most_common():
        common = ", ".join(f"{entries[k]['fa']} {c}" for k, c in looks_like[label].most_common(2))
        print(f"  {entries[label]['fa']:<24} {n:>4} of {total[label]:<5} look like: {common}")

    if not args.apply:
        print("\nNothing changed. Run with --apply to move these images to quarantine.")
        return

    drop = set()
    for j in np.flatnonzero(flagged):
        i = rows[j]
        m = meta[i]
        src = APPROVED_DIR / m["label"] / m["file"]
        if src.exists():
            dest = QUARANTINE / m["label"] / m["file"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dest)
        drop.add(int(i))
    keep = [i for i in range(len(meta)) if i not in drop]
    np.save(bank / "vectors.npy", X[keep].astype(np.float16))
    (bank / "meta.json").write_text(json.dumps([meta[i] for i in keep], ensure_ascii=False),
                                    encoding="utf-8")
    print(f"\n[apply] {len(drop)} images moved to {QUARANTINE} and removed from the bank")


if __name__ == "__main__":
    main()
