"""Inference for the bonus apps (FastAPI, Gradio, webcam): load trained models once, predict top-k.

Weights are looked up in the models directory ($AI_MODELS_DIR, default <root>/models):
  <key>_final.pt   PyTorch fp32 state_dict saved by notebooks 01-07 (key = config.yaml name)
  <key>_int8.onnx  INT8 ONNX model from notebook 09 (served as "<key>_int8")
The preprocessing is exactly the val/test pipeline of training (data.preprocess_array).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import load_config, project_root, results_dir
from .data import preprocess_array
from .models import build_baseline, build_pretrained, load_weights
from .utils import load_json


def models_dir() -> Path:
    return Path(os.environ.get("AI_MODELS_DIR", project_root() / "models"))


def preprocessing_decision() -> bool:
    for p in (results_dir() / "metrics" / "preprocessing_decision.json",):
        if p.exists():
            return bool(load_json(p)["use_clahe"])
    return False


@dataclass
class LoadedModel:
    key: str
    display: str
    kind: str            # pretrained | baseline | onnx-int8
    size: int
    runner: object = field(repr=False)
    file: str = ""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "onnx-int8":
            return self.runner.run(None, {"input": x})[0]
        with torch.inference_mode():
            return self.runner(torch.from_numpy(x)).numpy()


def available(cfg: dict | None = None) -> dict[str, Path]:
    """Model keys whose weight files exist (scan only, nothing is loaded)."""
    cfg = cfg or load_config()
    d, out = models_dir(), {}
    for key in list(cfg["models"]) + list(cfg["baselines"]):
        if (d / f"{key}_final.pt").exists():
            out[key] = d / f"{key}_final.pt"
        if (d / f"{key}_int8.onnx").exists():
            out[f"{key}_int8"] = d / f"{key}_int8.onnx"
    return out


def load_model(key: str, path: Path, cfg: dict) -> LoadedModel:
    if key.endswith("_int8"):
        import onnxruntime as ort

        base = key[: -len("_int8")]
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return LoadedModel(key, cfg["models"].get(base, cfg["baselines"].get(base, {})).get("display", base) + " (INT8 ONNX)",
                           "onnx-int8", cfg["data"]["image_size"], sess, path.name)
    if key in cfg["models"]:
        model = build_pretrained(cfg, key, pretrained=False)
        kind, size, disp = "pretrained", cfg["data"]["image_size"], cfg["models"][key]["display"]
    else:
        model = build_baseline(cfg, key)
        kind, disp = "baseline", cfg["baselines"][key]["display"]
        size = cfg["data"]["mlp_image_size"] if key == "mlp" else cfg["data"]["image_size"]
    load_weights(model, path).eval()
    return LoadedModel(key, disp, kind, size, model, path.name)


class Predictor:
    """Holds every available model in memory (loaded once) and predicts top-k classes."""

    def __init__(self, cfg: dict | None = None, keys: list[str] | None = None):
        self.cfg = cfg or load_config()
        self.classes = self.cfg["project"]["classes"]
        self.clahe = preprocessing_decision()
        torch.set_grad_enabled(False)
        found = available(self.cfg)
        self.models = {k: load_model(k, p, self.cfg) for k, p in found.items() if keys is None or k in keys}

    def default_key(self) -> str | None:
        best = results_dir() / "metrics" / "best_model.json"
        if best.exists():
            k = load_json(best)["deployment_model"]
            if k in self.models:
                return k
        return next(iter(self.models), None)

    def predict(self, rgb: np.ndarray, key: str, k: int = 3) -> dict:
        m = self.models[key]
        t0 = time.perf_counter()
        x = preprocess_array(rgb, self.cfg, self.clahe, m.size).numpy()
        logits = m(x)[0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(p)[::-1][:k]
        return {"model": key, "display": m.display,
                "top": [{"class": self.classes[i], "confidence": float(p[i])} for i in top],
                "inference_ms": (time.perf_counter() - t0) * 1000}
