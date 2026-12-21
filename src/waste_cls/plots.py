"""Figures used by the notebooks. Every function saves the figure and returns it for display."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save(fig, path):
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def history_curves(stages: dict, title: str, path=None):
    """Loss / accuracy / macro-F1 per epoch; each stage continues the x-axis of the previous one."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    offset = 0
    for name, hist in stages.items():
        if not hist:
            continue
        h = pd.DataFrame(hist)
        ep = h["epoch"] + offset
        axes[0].plot(ep, h["train_loss"], "-o", ms=3, label=f"{name} train")
        axes[0].plot(ep, h["val_loss"], "--o", ms=3, label=f"{name} val")
        axes[1].plot(ep, h["train_acc"], "-o", ms=3, label=f"{name} train")
        axes[1].plot(ep, h["val_acc"], "--o", ms=3, label=f"{name} val")
        axes[2].plot(ep, h["val_macro_f1"], "-o", ms=3, label=f"{name} val")
        offset += len(h)
        for a in axes:
            a.axvline(offset + 0.5, color="grey", lw=0.6, ls=":")
    for a, t in zip(axes, ["loss (class-weighted CE)", "accuracy", "validation macro-F1"]):
        a.set_title(t)
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def confusion(cm, classes, title: str, path=None, normalise: bool = True):
    cm = np.asarray(cm, dtype=float)
    data = cm / cm.sum(1, keepdims=True).clip(min=1) if normalise else cm
    fig, ax = plt.subplots(figsize=(8, 6.8))
    annot = np.array([[f"{int(c)}\n{d:.0%}" if normalise else f"{int(c)}" for c, d in zip(rc, rd)]
                      for rc, rd in zip(cm, data)])
    sns.heatmap(data, annot=annot, fmt="", cmap="Blues", xticklabels=classes, yticklabels=classes,
                vmin=0, vmax=1 if normalise else None, cbar=False, ax=ax, annot_kws={"fontsize": 7.5})
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title + (" (row-normalised: recall per class)" if normalise else ""))
    fig.tight_layout()
    return _save(fig, path)


def per_class_f1(per_class: dict, title: str, path=None):
    """Horizontal bar of F1 per class for one or more models: {model: metrics['per_class']}."""
    df = pd.DataFrame({m: {c: v["f1"] for c, v in pc.items()} for m, pc in per_class.items()})
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(df) * max(1, len(df.columns) / 2) + 1.5))
    df.plot.barh(ax=ax, width=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()
    fig.tight_layout()
    return _save(fig, path)
