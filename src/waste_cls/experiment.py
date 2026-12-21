"""Glue used by the notebooks: test predictions (computed once, then cached) and result records."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .evaluate import compute_metrics
from .train import predict
from .utils import hardware_info, load_json, save_json


def test_predictions(model, loader, df: pd.DataFrame, classes: list[str], device, amp: bool, csv_path,
                     max_batches: int | None = None) -> pd.DataFrame:
    """Predict the TEST split once and save the predictions. If the CSV already exists (e.g. the
    notebook is re-run after a Colab disconnect) it is loaded instead, so the test set is never
    used again for anything."""
    csv_path = Path(csv_path)
    if csv_path.exists():
        print(f"loaded saved test predictions: {csv_path.name} (the test set is not evaluated again)")
        return pd.read_csv(csv_path)
    y, yp, prob, _ = predict(model, loader, device, amp, max_batches)
    out = df.iloc[: len(y)][["path", "label", "y"]].copy()
    out["pred"] = yp
    out["pred_label"] = [classes[i] for i in yp]
    out["confidence"] = prob.max(1)
    out["correct"] = out["y"] == out["pred"]
    for i, c in enumerate(classes):
        out[f"p_{c}"] = prob[:, i]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(csv_path, index=False)
    print(f"test predictions saved: {csv_path.name} ({len(out)} images)")
    return out


def metrics_from_predictions(pred_df: pd.DataFrame, classes: list[str]) -> dict:
    return compute_metrics(pred_df["y"].to_numpy(), pred_df["pred"].to_numpy(), classes)


def write_record(path, record: dict, smoke: bool) -> dict:
    """Write the per-model JSON that notebook 08 reads. Smoke-test records are flagged so that they
    can never be mistaken for results."""
    record = dict(record)
    record["smoke_test"] = bool(smoke)
    record["hardware"] = hardware_info()
    save_json(record, path)
    print(f"record saved: {path}")
    return record


def stage_summary(result: dict) -> dict:
    keep = ("lr", "weight_decay", "scheduler", "epochs_planned", "epochs_run", "best_epoch",
            "best_val_macro_f1", "train_time_s", "stopped_early")
    return {k: result[k] for k in keep}


def history_table(result: dict) -> pd.DataFrame:
    h = pd.DataFrame(result["history"]).set_index("epoch")
    return h.round({"lr": 7, "train_loss": 4, "train_acc": 4, "val_loss": 4, "val_acc": 4, "val_macro_f1": 4, "time_s": 1})


def load_record(path):
    return load_json(path) if Path(path).exists() else None


def fmt_secs(s: float) -> str:
    s = float(s)
    return f"{s / 60:.1f} min" if s >= 90 else f"{s:.0f} s"


def np_seed_choice(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df.iloc[np.random.default_rng(seed).choice(len(df), size=min(n, len(df)), replace=False)]


def gpu_memory_note() -> str:
    if not torch.cuda.is_available():
        return "no CUDA device"
    return f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
