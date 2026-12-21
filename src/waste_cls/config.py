"""Paths and configuration. Nothing here hard-codes a Windows or Colab path.

* project root  = $AI_PROJECT_ROOT, else the folder that contains ``src/``
* outputs root  = $AI_OUTPUT_DIR,   else <root>/<outputs.dir from config.yaml>
* smoke test    = $WASTE_SMOKE == "1" (tiny CPU run that checks the code; never reported as a result)
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

SUBDIRS = ("checkpoints", "metrics", "figures", "predictions")


def project_root() -> Path:
    env = os.environ.get("AI_PROJECT_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else project_root() / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(rel: str | Path) -> Path:
    """Turn a root-relative path from config.yaml or a split CSV into an absolute path."""
    p = Path(rel)
    return p if p.is_absolute() else project_root() / p


def is_smoke() -> bool:
    return os.environ.get("WASTE_SMOKE", "0") == "1"


def output_dir(cfg: dict) -> Path:
    env = os.environ.get("AI_OUTPUT_DIR")
    out = Path(env) if env else resolve(cfg["outputs"]["dir"])
    for sub in SUBDIRS:
        (out / sub).mkdir(parents=True, exist_ok=True)
    return out


def results_dir() -> Path:
    """The committed copy of the metrics/figures that were produced on Colab."""
    return project_root() / "results"
