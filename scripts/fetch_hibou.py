"""
Downloads the Hibou-B image encoder (HistAI, Apache 2.0) from Hugging Face.

The repository asks users to accept its conditions first:
  1. sign in at https://huggingface.co and open https://huggingface.co/histai/hibou-b
  2. accept the conditions
  3. create a read token at https://huggingface.co/settings/tokens
then run this script with the token in HF_TOKEN (the histoscope command asks for it).
"""
import argparse
import os
import sys
from pathlib import Path

REPO = "histai/hibou-b"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "models" / "hibou-b")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")
    try:
        path = snapshot_download(
            REPO, local_dir=args.out, token=token,
            allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt"])
    except GatedRepoError:
        sys.exit("\nAccess denied: open https://huggingface.co/histai/hibou-b while signed in,\n"
                 "accept the conditions, then run this again with a token from that account.")
    except HfHubHTTPError as e:
        sys.exit(f"\nDownload failed: {e}")

    weights = list(Path(path).glob("*.safetensors"))
    if not weights:
        snapshot_download(REPO, local_dir=args.out, token=token, allow_patterns=["*.bin"])
    print(f"[ok] Hibou-B saved to {args.out}")


if __name__ == "__main__":
    main()
