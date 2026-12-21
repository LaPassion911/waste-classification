"""Data pipeline shared by all eight models.

Preprocessing order (identical for every model; only the final size differs for the MLP):
  1. OpenCV decode (``cv2.imdecode``) + BGR->RGB colour-space conversion.
  2. OpenCV resize so the shorter side is 256 px (``INTER_AREA``), aspect ratio kept.
     Done once per runtime and cached on local disk (``data/processed/cache_256``) for speed.
  3. Optional OpenCV CLAHE on the L channel of LAB (decided by the ablation in notebook 01).
  4. torchvision: train = random-resized-crop + flip + rotation + colour jitter (augmentation);
     val/test = plain resize to the model size (no randomness). Then ImageNet normalisation.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from .config import resolve
from .utils import seed_worker

# ----------------------------------------------------------------------------------- split files

def read_split(cfg: dict, split: str) -> pd.DataFrame:
    """Read the FINAL split CSV (path,label) and add the integer class index ``y``."""
    df = pd.read_csv(resolve(cfg["data"]["splits_dir"]) / f"{split}.csv")
    classes = cfg["project"]["classes"]
    unknown = set(df["label"]) - set(classes)
    if unknown:
        raise ValueError(f"labels not in config classes: {unknown}")
    df["y"] = df["label"].map({c: i for i, c in enumerate(classes)}).astype(int)
    return df


def smoke_subset(df: pd.DataFrame, per_class: int = 3) -> pd.DataFrame:
    """A tiny, deterministic subset for CPU smoke tests (never used for results)."""
    return df.groupby("label", group_keys=False).head(per_class).reset_index(drop=True)


def class_weights(train_df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights N / (K * n_c), computed from the TRAIN split only."""
    counts = np.bincount(train_df["y"].to_numpy(), minlength=num_classes).astype(float)
    return torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32)

# ------------------------------------------------------------------------------ OpenCV functions

def imread_rgb(path: str | Path) -> np.ndarray:
    """Read any image with OpenCV (unicode-safe on Windows) and convert BGR -> RGB."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_short_side(img: np.ndarray, short: int = 256) -> np.ndarray:
    """OpenCV resize keeping the aspect ratio. INTER_AREA when shrinking (no aliasing)."""
    h, w = img.shape[:2]
    scale = short / min(h, w)
    if abs(scale - 1.0) < 1e-6:
        return img
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, size, interpolation=interp)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE (Contrast Limited Adaptive Histogram Equalisation) on the L channel of LAB.

    Only lightness is equalised, so the colours that separate e.g. glass from plastic are kept.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

# ------------------------------------------------------------------------------------ the cache

def cache_path(cfg: dict, rel_path: str) -> Path:
    root = Path(cfg["data"]["image_root"]).as_posix().rstrip("/") + "/"
    rel = Path(rel_path).as_posix()
    if not rel.startswith(root):
        raise ValueError(f"{rel_path} is not under {root}")
    return resolve(cfg["data"]["cache"]["dir"]) / Path(rel[len(root):]).with_suffix(".jpg")


def load_base_image(cfg: dict, rel_path: str) -> np.ndarray:
    """Steps 1-2: the 256-px RGB image, from the cache when it exists."""
    cp = cache_path(cfg, rel_path)
    if cp.exists():
        return imread_rgb(cp)
    return resize_short_side(imread_rgb(resolve(rel_path)), cfg["data"]["cache"]["short_side"])


def build_cache(cfg: dict, rel_paths, workers: int | None = None) -> dict:
    """Write the 256-px copies (JPEG quality 95) once; re-running skips existing files."""
    short = cfg["data"]["cache"]["short_side"]

    def one(rel):
        cp = cache_path(cfg, rel)
        if cp.exists():
            return "skipped"
        img = resize_short_side(imread_rgb(resolve(rel)), short)
        cp.parent.mkdir(parents=True, exist_ok=True)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError(f"cannot encode {rel}")
        enc.tofile(str(cp))
        return "written"

    with ThreadPoolExecutor(max_workers=workers or (os.cpu_count() or 2) * 2) as ex:
        res = list(ex.map(one, list(rel_paths)))
    return {"written": res.count("written"), "skipped": res.count("skipped")}

# ------------------------------------------------------------------------------- transforms

def build_transform(cfg: dict, train: bool, size: int | None = None) -> v2.Compose:
    size = size or cfg["data"]["image_size"]
    norm = cfg["data"]["normalize"]
    aug = cfg["data"]["augmentation"]
    tail = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(norm["mean"], norm["std"])]
    if not train:
        return v2.Compose([v2.Resize((size, size), antialias=True), *tail])
    cj = aug["color_jitter"]
    return v2.Compose([
        v2.RandomResizedCrop(size, scale=tuple(aug["random_resized_crop_scale"]), antialias=True),
        v2.RandomHorizontalFlip(aug["horizontal_flip"]),
        v2.RandomRotation(aug["rotation_degrees"]),
        v2.ColorJitter(cj["brightness"], cj["contrast"], cj["saturation"], cj["hue"]),
        *tail,
    ])


def denormalize(x: torch.Tensor, cfg: dict) -> np.ndarray:
    """CHW normalised tensor -> HWC float image in [0, 1] for plotting."""
    m = torch.tensor(cfg["data"]["normalize"]["mean"]).view(3, 1, 1)
    s = torch.tensor(cfg["data"]["normalize"]["std"]).view(3, 1, 1)
    return (x.detach().cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()

# -------------------------------------------------------------------------------- dataset

class WasteDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: dict, transform, clahe: bool = False):
        self.paths = df["path"].tolist()
        self.ys = df["y"].tolist()
        self.cfg, self.transform, self.clahe = cfg, transform, clahe

    def __len__(self) -> int:
        return len(self.paths)

    def load_rgb(self, i: int) -> np.ndarray:
        img = load_base_image(self.cfg, self.paths[i])
        if self.clahe:
            o = self.cfg["opencv"]
            img = apply_clahe(img, o["clahe_clip_limit"], o["clahe_tile_grid"])
        return img

    def __getitem__(self, i: int):
        img = torch.from_numpy(np.ascontiguousarray(self.load_rgb(i))).permute(2, 0, 1)
        return self.transform(img), self.ys[i]


def preprocess_array(rgb: np.ndarray, cfg: dict, clahe: bool, size: int | None = None) -> torch.Tensor:
    """Inference-time preprocessing of one RGB uint8 image: identical to the val/test pipeline."""
    img = resize_short_side(rgb, cfg["data"]["cache"]["short_side"])
    if clahe:
        o = cfg["opencv"]
        img = apply_clahe(img, o["clahe_clip_limit"], o["clahe_tile_grid"])
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
    return build_transform(cfg, train=False, size=size)(t).unsqueeze(0)


def make_loaders(cfg: dict, splits: dict, batch_size: int, size: int | None = None,
                 clahe: bool = False, seed: int = 42) -> dict:
    """DataLoaders for the given {name: DataFrame}. Only 'train' is shuffled and augmented."""
    workers = 0 if os.name == "nt" else cfg["data"]["num_workers"]
    loaders = {}
    for name, df in splits.items():
        train = name == "train"
        ds = WasteDataset(df, cfg, build_transform(cfg, train, size), clahe)
        g = torch.Generator()
        g.manual_seed(seed)
        loaders[name] = DataLoader(
            ds, batch_size=batch_size, shuffle=train, num_workers=workers,
            pin_memory=torch.cuda.is_available(), drop_last=False,
            worker_init_fn=seed_worker, generator=g, persistent_workers=workers > 0,
        )
    return loaders
