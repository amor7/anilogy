"""
Copies organ images that are almost pure examples of a basic tissue type into
that tissue's label as well, so the "tissue" group learns from them:
  heart (myocardium)     -> cardiac muscle
  peripheral nerve       -> nervous tissue
Only GTEx and TCGA patches are used (they come from a single organ site).
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import APPROVED_DIR  # noqa: E402

PAIRS = [("heart", "cardiac_muscle"), ("peripheral_nerve", "nervous_tissue")]
SOURCES = ("gtex_", "tcga_")


def main():
    for organ, tissue in PAIRS:
        src, dst = APPROVED_DIR / organ, APPROVED_DIR / tissue
        if not src.is_dir():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in src.iterdir():
            if f.name.startswith(SOURCES) and not (dst / f.name).exists():
                shutil.copy2(f, dst / f.name)
                copied += 1
        print(f"  {organ} -> {tissue}: +{copied}")


if __name__ == "__main__":
    main()
