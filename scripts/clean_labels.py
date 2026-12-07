"""
Finds reference images whose label is very likely wrong for what they show
(e.g. a "bladder" sample that is only the muscle wall, or an "esophagus"
normal that is really gastric mucosa) and moves them to data/quarantine/.

Every judged image is scored by a classifier that never saw its slide: the
bank is split into 5 folds by slide and each fold is scored by a model trained
on the other four, using every source. Training on every source matters: a
judge trained only on GTEx (paraffin sections, one scanner) mistakes the look
of TCGA frozen sections for wrong labels. An image is flagged only when the
model is confident (70%+) that it shows another organ and gives its own label
10% or less.

  python scripts/clean_labels.py --drop tcga:esophagus   quarantine one source/label pair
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

FOLDS = 5
CONFIDENT_OTHER = 0.70
WEAK_OWN = 0.10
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


def quarantine(meta, X, drop, bank):
    for i in drop:
        m = meta[i]
        src = APPROVED_DIR / m["label"] / m["file"]
        if src.exists():
            dest = QUARANTINE / m["label"] / m["file"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dest)
    keep = [i for i in range(len(meta)) if i not in drop]
    np.save(bank / "vectors.npy", X[keep].astype(np.float16))
    (bank / "meta.json").write_text(json.dumps([meta[i] for i in keep], ensure_ascii=False),
                                    encoding="utf-8")


def drop_pair(spec):
    """Some source/label pairs are wrong as a group, which no statistical check
    can see from inside the data. Example: TCGA esophageal "normal" samples
    mostly come from junction tumours and show gastric mucosa."""
    source, _, label = spec.partition(":")
    bank = DATA_DIR / "bank"
    X = np.load(bank / "vectors.npy")
    meta = json.loads((bank / "meta.json").read_text(encoding="utf-8"))
    drop = {i for i, m in enumerate(meta)
            if m["label"] == label and m["file"].startswith(source + "_")}
    on_disk = [f for f in (APPROVED_DIR / label).glob(f"{source}_*")] if (APPROVED_DIR / label).exists() else []
    if not drop and not on_disk:
        print(f"no {source} images under {label}")
        return
    quarantine(meta, X, drop, bank)
    for f in on_disk:  # files not in the bank yet
        if f.exists():
            dest = QUARANTINE / label / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), dest)
    print(f"[drop] {len(drop)} {source} images of {label} moved to quarantine and removed from the bank")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--sources", default="tcga", help="file prefixes to judge, comma separated")
    ap.add_argument("--drop", help="quarantine every image of SOURCE:LABEL, e.g. tcga:esophagus")
    args = ap.parse_args()

    if args.restore:
        restore()
        return
    if args.drop:
        drop_pair(args.drop)
        return

    bank = DATA_DIR / "bank"
    X = np.load(bank / "vectors.npy").astype(np.float64)
    meta = json.loads((bank / "meta.json").read_text(encoding="utf-8"))
    entries = catalog.by_key()
    prefixes = tuple(p.strip() + "_" for p in args.sources.split(","))
    organ = [i for i, m in enumerate(meta) if entries.get(m["label"], {}).get("group") == "organ"]
    counts = Counter(meta[i]["label"] for i in organ)
    organ = [i for i in organ if counts[meta[i]["label"]] >= FOLDS]
    labels = sorted({meta[i]["label"] for i in organ})
    idx = {k: n for n, k in enumerate(labels)}

    rng = np.random.default_rng(0)
    slides = sorted({slide_id(meta[i]["file"]) for i in organ})
    fold_of = dict(zip(slides, rng.integers(0, FOLDS, len(slides))))
    rows = np.array(organ)
    fold = np.array([fold_of[slide_id(meta[i]["file"])] for i in rows])
    y = np.array([idx[meta[i]["label"]] for i in rows])

    proba = np.zeros((len(rows), len(labels)))
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        probe = LinearProbe(labels).fit(X[rows[train]], y[train])
        proba[test] = probe.predict_proba(X[rows[test]])
        print(f"  fold {k + 1}/{FOLDS} scored")

    p_true = proba[np.arange(len(y)), y]
    p_top = proba.max(1)
    other = proba.argmax(1) != y
    judged = np.array([meta[i]["file"].startswith(prefixes) for i in rows])
    flagged = judged & other & (p_top >= CONFIDENT_OTHER) & (p_true <= WEAK_OWN)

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

    drop = {int(rows[j]) for j in np.flatnonzero(flagged)}
    quarantine(meta, X, drop, bank)
    print(f"\n[apply] {len(drop)} images moved to {QUARANTINE} and removed from the bank")


if __name__ == "__main__":
    main()
