"""
Measures how well the bank classifier works and where it fails, using the
stored embeddings only (no model is loaded, the site can keep running).

  python scripts/evaluate.py

Reports, for organs and for tissue types:
  * learning curve: accuracy when training on 25/50/75/100% of the training
    slides, always tested on the same held-out slides. A curve that is still
    rising means more slides will help; a flat one means they will not.
  * accuracy by magnification and by image source
  * the weakest labels and the most frequent confusions
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import catalog  # noqa: E402
from app.config import DATA_DIR  # noqa: E402
from app.probe import LinearProbe, is_held_out, slide_id  # noqa: E402

MIN_PER_LABEL = 5
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def zoom_of(name, slides_with_2p5x):
    parts = name.split("_")
    if not name.startswith(("gtex_", "tcga_")) or len(parts) < 4:
        return "other"
    z = parts[2]
    # the first GTEx run named its 20x patches "5x"; slides cut at five zooms
    # have a 2.5x patch, which tells the two apart
    if z == "5x" and parts[1] not in slides_with_2p5x:
        return "20x"
    return z.replace("p", ".")


def split(meta, rows):
    """Training slides grouped per label, and the fixed held-out images."""
    by_label = defaultdict(list)
    for i in rows:
        by_label[meta[i]["label"]].append(i)
    train, test = defaultdict(list), []
    for label, items in by_label.items():
        if len(items) < MIN_PER_LABEL:
            continue
        slides = defaultdict(list)
        for i in items:
            slides[slide_id(meta[i]["file"])].append(i)
        held = [g for s_, g in slides.items() if is_held_out(s_)]
        kept = [g for s_, g in sorted(slides.items()) if not is_held_out(s_)]
        if not held or not kept:
            continue
        test += [i for g in held for i in g]
        train[label] = kept
    return train, test


def main():
    bank = DATA_DIR / "bank"
    X = np.load(bank / "vectors.npy").astype(np.float64)
    meta = json.loads((bank / "meta.json").read_text(encoding="utf-8"))
    entries = catalog.by_key()
    slides_with_2p5x = {m["file"].split("_")[1] for m in meta if "_2p5x_" in m["file"]}
    print(f"bank: {len(meta)} images, {X.shape[1]}-dim features\n")

    for group, title in catalog.GROUPS.items():
        rows = [i for i, m in enumerate(meta) if entries.get(m["label"], {}).get("group") == group]
        train, test = split(meta, rows)
        labels = sorted(train)
        if len(labels) < 2:
            continue
        idx = {k: n for n, k in enumerate(labels)}
        test = [i for i in test if meta[i]["label"] in idx]
        y_test = np.array([idx[meta[i]["label"]] for i in test])
        print(f"=== {group} ({title}): {len(labels)} labels, {len(test)} held-out images ===")

        print("learning curve (share of training slides -> accuracy):")
        final = None
        for frac in FRACTIONS:
            chosen = []
            rng = np.random.default_rng(1)
            for label, groups in train.items():
                k = max(1, int(round(len(groups) * frac)))
                order = rng.permutation(len(groups))[:k]
                chosen += [i for j in order for i in groups[j]]
            y = np.array([idx[meta[i]["label"]] for i in chosen])
            probe = LinearProbe(labels).fit(X[chosen], y)
            proba = probe.predict_proba(X[test])
            pred = proba.argmax(1)
            acc = (pred == y_test).mean()
            print(f"  {int(frac * 100):>3}%  {len(chosen):>6} images  {acc * 100:5.1f}%")
            final = pred
        ok = final == y_test

        if group == "organ":
            systems = sorted({catalog.system_of(k) or "?" for k in labels})
            col = np.array([systems.index(catalog.system_of(k) or "?") for k in labels])
            sys_proba = np.zeros((len(test), len(systems)))
            for j, c in enumerate(col):
                sys_proba[:, c] += proba[:, j]
            sys_ok = sys_proba.argmax(1) == col[y_test]
            confident = sys_proba.max(1) >= catalog.SYSTEM_CONFIDENT
            print(f"body system: {sys_ok.mean() * 100:.1f}% correct "
                  f"({len(systems)} systems); when shown as confident: "
                  f"{sys_ok[confident].mean() * 100:.1f}% of {confident.sum()} images")

        print("by magnification:")
        zooms = defaultdict(list)
        for i, good in zip(test, ok):
            zooms[zoom_of(meta[i]["file"], slides_with_2p5x)].append(good)
        for z in sorted(zooms, key=lambda k: (k == "other", float(k.rstrip("x")) if k != "other" else 0)):
            v = zooms[z]
            print(f"  {z:<6} {np.mean(v) * 100:5.1f}%  ({len(v)} images)")

        print("by source:")
        sources = defaultdict(list)
        for i, good in zip(test, ok):
            sources[meta[i]["file"].split("_")[0]].append(good)
        for s_, v in sorted(sources.items()):
            print(f"  {s_:<9} {np.mean(v) * 100:5.1f}%  ({len(v)} images)")

        per = defaultdict(list)
        for i, good in zip(test, ok):
            per[meta[i]["label"]].append(good)
        worst = sorted(per.items(), key=lambda kv: np.mean(kv[1]))[:8]
        print("weakest labels:")
        for label, v in worst:
            print(f"  {entries[label]['fa']:<28} {np.mean(v) * 100:5.1f}%  ({len(v)} images)")

        confusions = Counter((labels[a], labels[b]) for a, b in zip(y_test, final) if a != b)
        print("most frequent confusions (true -> predicted):")
        for (a, b), n in confusions.most_common(8):
            print(f"  {entries[a]['fa']} -> {entries[b]['fa']}: {n}")
        print()


if __name__ == "__main__":
    main()
