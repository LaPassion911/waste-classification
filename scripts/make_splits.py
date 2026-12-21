"""Create ONE stratified train/val/test split (70/15/15, seed 42) shared by every model.

Garbage Dataset (Kaggle sumn2u/garbage-classification-v2, version 12) ships THREE copies of
every image: original/, standardized_256/ and standardized_384/ (36,777 files in total =
3 x 12,259 images). Scanning the whole folder would triple-count images and leak copies of the
same photo across train/val/test. This script therefore reads exactly ONE variant.

Also removes exact duplicate files (identical bytes) BEFORE splitting, so no image can appear
in more than one split. Writes data/splits/{train,val,test}.csv (columns: path,label) and
data/splits/split_report.txt.

Two steps, so the slow part (hashing ~12k images) never has to be repeated:
  1. data/splits/manifest.csv (path,label,md5) is built if missing (or with --rehash).
  2. The split is computed from the manifest.
Paths are POSIX and relative to the project root, so the same CSVs work on Windows and Colab.
Usage: python scripts/make_splits.py [--manifest-only] [--rehash]
"""
from pathlib import Path
import hashlib
import sys
import pandas as pd

SEED = 42
VARIANT = "original"          # or "standardized_384" / "standardized_256" (decide once, document it)
EXTS = {".jpg", ".jpeg", ".png"}
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "raw" / "garbage-classification-v2"
OUT = ROOT / "data" / "splits"


def find_variant_root(base: Path, variant: str) -> Path:
    hits = [p for p in base.rglob(variant) if p.is_dir()]
    if len(hits) != 1:
        sys.exit(f"Expected exactly one '{variant}' folder under {base}, found {len(hits)}: {hits}")
    return hits[0]


MANIFEST = OUT / "manifest.csv"


def build_manifest(image_root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(image_root.rglob("*")):
        if p.suffix.lower() in EXTS:
            label = p.relative_to(image_root).parts[0]          # class = first folder below the variant
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            rows.append((p.relative_to(ROOT).as_posix(), label, digest))
    df = pd.DataFrame(rows, columns=["path", "label", "md5"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    return df


def main() -> None:
    image_root = find_variant_root(DATASET_DIR, VARIANT)
    if MANIFEST.exists() and "--rehash" not in sys.argv:
        df = pd.read_csv(MANIFEST)
    else:
        df = build_manifest(image_root)
    if "--manifest-only" in sys.argv:
        print(f"manifest written: {len(df)} images -> {MANIFEST}")
        return
    from sklearn.model_selection import train_test_split
    n_all = len(df)
    dups = df[df.duplicated("md5", keep=False)]
    conflicting = dups.groupby("md5")["label"].nunique()
    conflicting = conflicting[conflicting > 1].index
    df = df[~df.md5.isin(conflicting)].drop_duplicates("md5")   # drop cross-class dups entirely, keep one of same-class dups
    train, tmp = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    val, test = train_test_split(tmp, test_size=0.50, stratify=tmp.label, random_state=SEED)
    lines = [f"variant={VARIANT} root={image_root.relative_to(ROOT).as_posix()}",
             f"images found={n_all} exact-duplicate files removed={n_all - len(df)} "
             f"(of which cross-class conflicts={len(conflicting)} hashes)", f"seed={SEED} split=70/15/15 stratified"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["path", "label"]].to_csv(OUT / f"{name}.csv", index=False)
        lines.append(f"{name}: {len(part)} {part.label.value_counts().sort_index().to_dict()}")
    (OUT / "split_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
