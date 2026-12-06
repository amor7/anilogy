"""
Downloads the QuiltNet pathology foundation model weights (~600 MB).

  python scripts/fetch_foundation.py
  python scripts/fetch_foundation.py --out /opt/histoscope/models/quiltnet

Tries Hugging Face first and then a public mirror. Interrupted downloads are
resumed. If the server cannot reach either source, download the file in a
browser and copy it to models/quiltnet/open_clip_pytorch_model.bin.
"""
import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path

FILE = "open_clip_pytorch_model.bin"
REPO = "wisdomik/QuiltNet-B-32"
SOURCES = [
    f"https://huggingface.co/{REPO}/resolve/main/{FILE}",
    f"https://hf-mirror.com/{REPO}/resolve/main/{FILE}",
]
MIN_SIZE = 500 * 1024 * 1024
CHUNK = 1024 * 1024
RETRIES = 4


def fetch(url, dest):
    tmp = dest.with_name(dest.name + ".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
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
    if done < MIN_SIZE:
        raise IOError(f"file too small ({done} bytes) - download incomplete or blocked")
    tmp.rename(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "models" / "quiltnet")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / FILE

    if dest.exists() and dest.stat().st_size >= MIN_SIZE:
        print(f"[skip] {dest} already exists")
        return

    for url in SOURCES:
        for attempt in range(1, RETRIES + 1):
            try:
                print(f"[download] {url}  (attempt {attempt}/{RETRIES})")
                fetch(url, dest)
                print(f"[ok] saved to {dest}")
                return
            except (urllib.error.URLError, IOError, TimeoutError) as e:
                print(f"\n  failed: {e}")
                if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404, 451):
                    break
                time.sleep(5 * attempt)
        print("  switching to the next source")

    raise SystemExit(
        "\nCould not download the model on this server.\n"
        f"Download it in a browser:\n  {SOURCES[0]}\n"
        f"then copy it to:\n  {dest}\n")


if __name__ == "__main__":
    main()
