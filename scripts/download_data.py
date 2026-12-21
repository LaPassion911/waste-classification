"""Download the proposed dataset (Garbage Classification V2, Kaggle sumn2u) into data/raw.
Requires: pip install kagglehub ; a Kaggle token may be required (~/.kaggle/kaggle.json).
"""
from pathlib import Path
import shutil
import kagglehub

DATASET = "sumn2u/garbage-classification-v2"   # chosen by the team (data/README.md)
dest = Path(__file__).resolve().parents[1] / "data" / "raw" / "garbage-classification-v2"
src = Path(kagglehub.dataset_download(DATASET))
print("kagglehub cache:", src)
if not dest.exists():
    shutil.copytree(src, dest)
n = sum(1 for p in dest.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
print(f"{n:,} images under {dest}")
