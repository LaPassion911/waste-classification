import numpy as np
import pandas as pd
import pytest
import torch

from conftest import raw_data_present
from waste_cls import data as D


def test_resize_short_side_keeps_aspect():
    img = np.zeros((600, 900, 3), np.uint8)
    out = D.resize_short_side(img, 256)
    assert out.shape == (256, 384, 3)
    small = D.resize_short_side(np.zeros((100, 200, 3), np.uint8), 256)
    assert small.shape == (256, 512, 3)


def test_clahe_keeps_shape_and_changes_contrast():
    rng = np.random.default_rng(0)
    img = (rng.random((128, 128, 3)) * 60 + 100).astype(np.uint8)   # low-contrast image
    out = D.apply_clahe(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.std() > img.std()


def test_transforms(cfg):
    t = torch.randint(0, 255, (3, 256, 300), dtype=torch.uint8)
    ev = D.build_transform(cfg, train=False)
    assert ev(t).shape == (3, 224, 224)
    assert torch.equal(ev(t), ev(t)), "val/test transform must be deterministic"
    tr = D.build_transform(cfg, train=True)
    assert tr(t).shape == (3, 224, 224) and tr(t).dtype == torch.float32
    assert D.build_transform(cfg, train=False, size=64)(t).shape == (3, 64, 64)


def test_cache_path(cfg):
    p = cfg["data"]["image_root"] + "/glass/glass_1.jpg"
    cp = D.cache_path(cfg, p)
    assert cp.as_posix().endswith(cfg["data"]["cache"]["dir"] + "/glass/glass_1.jpg")
    with pytest.raises(ValueError):
        D.cache_path(cfg, "elsewhere/x.jpg")


def test_class_weights():
    df = pd.DataFrame({"y": [0, 0, 0, 1]})
    w = D.class_weights(df, 2)
    assert torch.allclose(w, torch.tensor([4 / 6, 4 / 2]))


def test_preprocess_array(cfg):
    x = D.preprocess_array(np.zeros((480, 640, 3), np.uint8), cfg, clahe=True)
    assert x.shape == (1, 3, 224, 224)


def test_dataset_reads_real_image(cfg):
    if not raw_data_present(cfg):
        pytest.skip("raw images not unpacked")
    df = D.read_split(cfg, "val").head(2)
    ds = D.WasteDataset(df, cfg, D.build_transform(cfg, False), clahe=False)
    x, y = ds[0]
    assert x.shape == (3, 224, 224) and y == df["y"].iloc[0]
