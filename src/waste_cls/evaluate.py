"""Metrics, model size and timing. Macro-F1 is the primary comparison metric (imbalanced classes)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)


def compute_metrics(y_true, y_pred, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    out = {"n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out.update({f"{avg}_precision": float(p), f"{avg}_recall": float(r), f"{avg}_f1": float(f)})
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class"] = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                        for i, c in enumerate(classes)}
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()  # rows = true, cols = predicted
    return out


def report_text(y_true, y_pred, classes: list[str]) -> str:
    return classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
                                 digits=4, zero_division=0)


def per_class_table(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(metrics["per_class"]).T[["precision", "recall", "f1", "support"]]


def top_confusions(metrics: dict, classes: list[str], k: int = 8) -> pd.DataFrame:
    cm = np.array(metrics["confusion_matrix"])
    rows = [(classes[i], classes[j], int(cm[i, j]), cm[i, j] / max(cm[i].sum(), 1))
            for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    df = pd.DataFrame(rows, columns=["true", "predicted", "count", "share_of_true_class"])
    return df.sort_values("count", ascending=False).head(k).reset_index(drop=True)


def file_size_mb(path: str | Path) -> float:
    return os.path.getsize(path) / 2**20


def save_weights(model: torch.nn.Module, path: str | Path) -> float:
    """Save fp32 weights only (state_dict) and return the real file size in MB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return file_size_mb(path)


@torch.no_grad()
def benchmark_latency(model: torch.nn.Module, device, size: int, warmup: int = 10, repeats: int = 50,
                      batch: int = 1, amp: bool = False) -> dict:
    """Mean/median latency of one forward pass of ``batch`` images (no data loading).

    Warm-up runs are discarded; CUDA is synchronised around every timed call.
    """
    model.eval().to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    use_amp = amp and device.type == "cuda"

    def run():
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            model(x)

    for _ in range(warmup):
        run()
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"device": str(device), "batch": batch, "input": size, "amp": use_amp, "warmup": warmup,
            "repeats": repeats, "mean_ms": float(t.mean()), "median_ms": float(np.median(t)),
            "std_ms": float(t.std()), "per_image_ms": float(t.mean() / batch),
            "images_per_s": float(1000 * batch / t.mean())}


def benchmark_all(model: torch.nn.Module, size: int, cfg_bench: dict, amp: bool, smoke: bool = False) -> dict:
    """GPU batch-1 latency, GPU throughput (batch 64) and CPU batch-1 latency."""
    out = {}
    home = next(model.parameters()).device
    w = 1 if smoke else cfg_bench["warmup"]
    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        out["gpu_name"] = torch.cuda.get_device_name(0)
        out["gpu_batch1"] = benchmark_latency(model, gpu, size, w, 3 if smoke else cfg_bench["gpu_repeats"], 1, amp)
        out["gpu_throughput"] = benchmark_latency(model, gpu, size, w, 3 if smoke else 20,
                                                  cfg_bench["throughput_batch"], amp)
    cpu = torch.device("cpu")
    out["cpu_threads"] = torch.get_num_threads()
    out["cpu_batch1"] = benchmark_latency(model.float(), cpu, size, w, 2 if smoke else cfg_bench["cpu_repeats"], 1)
    model.to(home)
    return out
