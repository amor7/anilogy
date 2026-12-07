"""
Copies organ images that are almost pure examples of a basic tissue type into
that tissue's label as well, so the "tissue" group learns from them:
  heart (myocardium)          -> cardiac muscle
  peripheral nerve            -> nervous tissue
  esophageal mucosa at 40x    -> stratified squamous epithelium (at that
                                 zoom the field is almost all epithelium)
Only GTEx and TCGA patches are used (they come from a single organ site).
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import APPROVED_DIR  # noqa: E402

# organ, tissue, file-name filter
PAIRS = [
    ("heart", "cardiac_muscle", lambda n: n.startswith(("gtex_", "tcga_"))),
    ("peripheral_nerve", "nervous_tissue", lambda n: n.startswith(("gtex_", "tcga_"))),
    # GTEx samples the esophageal mucosa site separately from its muscle layer
    ("esophagus", "stratified_squamous_epithelium",
     lambda n: n.startswith("gtex_") and "_40x_" in n),
]


def main():
    for organ, tissue, wanted in PAIRS:
        src, dst = APPROVED_DIR / organ, APPROVED_DIR / tissue
        if not src.is_dir():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in src.iterdir():
            if wanted(f.name) and not (dst / f.name).exists():
                try:
                    os.link(f, dst / f.name)  # same image, no extra space
                except OSError:
                    shutil.copy2(f, dst / f.name)
                copied += 1
        print(f"  {organ} -> {tissue}: +{copied}")


if __name__ == "__main__":
    main()
