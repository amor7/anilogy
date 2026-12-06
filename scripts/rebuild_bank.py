"""
Recomputes the image bank from data/approved/ and retrains the classifier.
Run it while the web service is stopped (the histoscope command does that).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import APPROVED_DIR  # noqa: E402
from app.foundation import foundation  # noqa: E402


def main():
    if not foundation.ready:
        raise SystemExit(f"foundation model not available: {foundation.error}")
    print(f"[bank] image encoder: {foundation.bank_encoder}")
    started = time.time()

    def progress(done, total):
        print(f"\r  {done}/{total} images", end="", flush=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true",
                    help="only add new images (and drop deleted ones) instead of a full rebuild")
    args = ap.parse_args()
    if args.update and not foundation.bank_stale and len(foundation.bank_meta):
        added, removed = foundation.bank_update(APPROVED_DIR, progress=progress)
        print(f"\n[bank] +{added} new, -{removed} removed, {len(foundation.bank_meta)} total "
              f"in {(time.time() - started) / 60:.1f} min")
    else:
        n = foundation.bank_rebuild(APPROVED_DIR, progress=progress)
        print(f"\n[bank] {n} images in {(time.time() - started) / 60:.1f} min")
    for group, r in foundation.probe_report.items():
        print(f"  {group}: held-out accuracy {r['heldout_accuracy'] * 100:.1f}% "
              f"({r['labels']} labels, {r['heldout_images']} test images)")


if __name__ == "__main__":
    main()
