"""Download the Retinal DR Longitudinal dataset (about 2.4 GB) into <data>/raw.

Usage:  python scripts/01_download.py <data_root>
The dataset is CC BY-NC 4.0 (non-commercial use, with credit) and its card does not allow the raw images
to be redistributed. They are therefore not kept in this repository; this script fetches them from Hugging Face.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "usama10/retinal-dr-longitudinal"

if __name__ == "__main__":
    raw = Path(sys.argv[1]) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    # token=False: the dataset is public, so never send a saved (possibly expired) access token
    path = snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=str(raw), max_workers=8, token=False)
    n = sum(1 for p in Path(path).rglob("*.jpg"))
    if n < 2000:
        sys.exit(f"DOWNLOAD INCOMPLETE: only {n} jpg files under {path}")
    print(f"DOWNLOAD DONE: {n} jpg files under {path}")
