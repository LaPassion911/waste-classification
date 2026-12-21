"""One-call Colab setup, run by the first code cell of EVERY notebook.

Colab gives each notebook its own runtime, so this runs once per notebook session:
  1. copy the project code from Google Drive to the fast local disk (/content/AI_Project);
  2. pip install the few packages Colab lacks (environment/requirements-colab.txt; never torch);
  3. prepare the data (scripts/colab_prepare_data.py: cached 256-px images + split check).

Drive layout (one-time upload, see docs/COLAB_RUNBOOK.md):
  MyDrive/AI_Project/                                  the project code (this repo, without data/raw)
  MyDrive/AI_Project_data/garbage-classification-v2.zip  the Kaggle zip
  MyDrive/AI_Project_outputs/                          created automatically; all results go here

Usage:  python /content/drive/MyDrive/AI_Project/scripts/colab_setup.py [--with-originals]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

DRIVE = Path(os.environ.get("AI_DRIVE_ROOT", "/content/drive/MyDrive"))
DRIVE_CODE = DRIVE / "AI_Project"
DATA_ZIP = DRIVE / "AI_Project_data" / "garbage-classification-v2.zip"
CACHE_ZIP = DRIVE / "AI_Project_data" / "cache_256.zip"
ROOT = Path(os.environ.get("AI_PROJECT_ROOT", "/content/AI_Project"))


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-originals", action="store_true", help="also unpack the full-size images")
    args = ap.parse_args()
    if not DRIVE_CODE.exists():
        sys.exit(f"{DRIVE_CODE} not found: upload the project folder to Google Drive first")
    if not DATA_ZIP.exists():
        sys.exit(f"{DATA_ZIP} not found: upload the Kaggle zip to Google Drive first")

    # 1. code: always refresh from Drive (so edits on Drive reach the runtime); data/outputs are excluded
    run(["rsync", "-a", "--delete", "--exclude", "data/raw/", "--exclude", "data/processed/",
         "--exclude", ".venv/", "--exclude", "outputs/", "--exclude", "models/*.pt", "--exclude", "models/*.onnx",
         "--exclude", "notebooks/", "--exclude", "results/predictions/", "--exclude", "results/figures/",
         "--exclude", "AI_Project_data/", "--exclude", "*.zip", "--exclude", "*.ipynb",
         f"{DRIVE_CODE}/", f"{ROOT}/"])

    # 2. packages (Colab already has torch/torchvision/opencv/sklearn/pandas/matplotlib/seaborn)
    run([sys.executable, "-m", "pip", "install", "-q", "-r", ROOT / "environment" / "requirements-colab.txt"])

    # 3. data
    env = dict(os.environ, AI_PROJECT_ROOT=str(ROOT))
    cmd = [sys.executable, ROOT / "scripts" / "colab_prepare_data.py", "--zip", DATA_ZIP, "--cache-zip", CACHE_ZIP]
    if args.with_originals:
        cmd.append("--with-originals")
    run(cmd, env=env)
    print("Colab setup finished.")


if __name__ == "__main__":
    main()
