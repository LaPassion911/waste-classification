"""Prepare the dataset inside a Google Colab runtime (also works on Windows/Linux).

Colab reads thousands of small files from Google Drive very slowly, so the dataset is kept on
Drive as ONE zip (the original Kaggle download) and unpacked to the runtime's local disk.

    python scripts/colab_prepare_data.py --zip <Drive>/AI_Project_data/garbage-classification-v2.zip \
        [--cache-zip <Drive>/AI_Project_data/cache_256.zip] [--with-originals]

1. If --cache-zip exists: unpack the 256-px cache (fast; built by an earlier session).
   Otherwise: unpack only original/ from the Kaggle zip, build the 256-px cache with OpenCV
   (src/waste_cls/data.py: build_cache) and, if --cache-zip is given, save it to Drive for next time.
2. --with-originals also unpacks original/ when the cache already exists (notebook 01 needs the
   full-size files for the image-size statistics).
3. Check that every path in data/splits/{train,val,test}.csv has its cached image, so all models
   see exactly the same committed split. Re-running is safe (existing files are skipped).
"""
from pathlib import Path
import argparse
import csv
import os
import shutil
import sys
import time
import zipfile

ROOT = Path(os.environ.get("AI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
DEST = ROOT / "data" / "raw" / "garbage-classification-v2"
VARIANT = "original"
EXPECTED = 12259


def split_paths() -> list[str]:
    out = []
    for split in ("train", "val", "test"):
        with open(ROOT / "data" / "splits" / f"{split}.csv", newline="") as fh:
            out += [row["path"] for row in csv.DictReader(fh)]
    return out


def extract_originals(zip_path: str) -> None:
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if m.filename.startswith(VARIANT + "/") and not m.is_dir()]
        todo = [m for m in members if not (DEST / m.filename).exists()]
        print(f"{len(members)} files in {VARIANT}/, {len(todo)} to extract -> {DEST}")
        for m in todo:
            z.extract(m, DEST)
    n = sum(1 for p in (DEST / VARIANT).rglob("*") if p.is_file())
    print(f"{n} original images on disk (expected {EXPECTED})")
    if n != EXPECTED:
        sys.exit(f"PROBLEM: {n} original images, expected {EXPECTED}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to garbage-classification-v2.zip")
    ap.add_argument("--cache-zip", default=None, help="where the 256-px cache zip is (or will be) kept")
    ap.add_argument("--with-originals", action="store_true")
    args = ap.parse_args()

    from waste_cls.config import load_config, resolve
    from waste_cls.data import build_cache, cache_path

    cfg = load_config()
    cache_dir = resolve(cfg["data"]["cache"]["dir"])
    paths = split_paths()
    t0 = time.time()

    if args.cache_zip and Path(args.cache_zip).exists():
        print(f"unpacking cache {args.cache_zip} -> {cache_dir.parent}")
        with zipfile.ZipFile(args.cache_zip) as z:
            z.extractall(cache_dir.parent)
        if args.with_originals:
            extract_originals(args.zip)
    else:
        extract_originals(args.zip)
        print("building the 256-px cache with OpenCV (INTER_AREA) ...")
        print(build_cache(cfg, paths))
        if args.cache_zip:
            Path(args.cache_zip).parent.mkdir(parents=True, exist_ok=True)
            tmp = shutil.make_archive("/tmp/cache_256" if os.name != "nt" else str(ROOT / "cache_256"), "zip",
                                      root_dir=cache_dir.parent, base_dir=cache_dir.name)
            shutil.copy(tmp, args.cache_zip)
            print(f"cache saved to {args.cache_zip} for the next sessions")

    missing = [p for p in paths if not cache_path(cfg, p).exists()]
    print(f"split images: {len(paths)}, cached: {len(paths) - len(missing)}, missing: {len(missing)} "
          f"({time.time() - t0:.0f}s)")
    if len(paths) != EXPECTED or missing:
        sys.exit(f"PROBLEM: split paths={len(paths)}, missing cache files={len(missing)}")
    print("OK: dataset ready, every split path has its cached image")


if __name__ == "__main__":
    main()
