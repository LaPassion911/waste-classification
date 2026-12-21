"""The committed split is final: unchanged bytes, right sizes, no leakage, stratified."""
import hashlib

import pandas as pd
import pytest

from conftest import raw_data_present
from waste_cls.config import resolve
from waste_cls.data import read_split


def test_split_files_unchanged(cfg):
    d = resolve(cfg["data"]["splits_dir"])
    for line in (d / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split()
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == h, f"{name} was modified"


def test_sizes_and_no_overlap(cfg):
    s = {k: read_split(cfg, k) for k in ("train", "val", "test")}
    assert {k: len(v) for k, v in s.items()} == {"train": 8581, "val": 1839, "test": 1839}
    p = {k: set(v["path"]) for k, v in s.items()}
    assert not (p["train"] & p["val"]) and not (p["train"] & p["test"]) and not (p["val"] & p["test"])
    assert sum(map(len, p.values())) == 12259


def test_no_duplicate_content_across_splits(cfg):
    man = pd.read_csv(resolve(cfg["data"]["splits_dir"]) / "manifest.csv")
    assert man["md5"].is_unique and len(man) == 12259


def test_labels_and_paths(cfg):
    root = cfg["data"]["image_root"]
    for k in ("train", "val", "test"):
        df = read_split(cfg, k)
        assert set(df["label"]) == set(cfg["project"]["classes"])
        assert df["path"].str.startswith(root + "/").all()
        assert (df["path"].str.split("/").str[-2] == df["label"]).all(), "folder name must equal the label"


def test_stratified(cfg):
    s = {k: read_split(cfg, k)["label"].value_counts(normalize=True) for k in ("train", "val", "test")}
    assert (s["train"] - s["test"]).abs().max() < 0.005
    assert (s["train"] - s["val"]).abs().max() < 0.005


def test_split_images_exist(cfg):
    if not raw_data_present(cfg):
        pytest.skip("raw images not unpacked on this machine")
    for k in ("train", "val", "test"):
        assert all(resolve(p).exists() for p in read_split(cfg, k)["path"])
