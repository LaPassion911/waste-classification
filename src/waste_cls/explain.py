"""Grad-CAM on correct AND incorrect test predictions (pytorch-grad-cam)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .data import WasteDataset, build_transform, denormalize


def pick_examples(pred_df: pd.DataFrame, n_correct: int, n_incorrect: int) -> pd.DataFrame:
    """Most confident correct predictions (one per true class first) and most confident mistakes
    (the most informative errors: the model was sure and wrong), spread over true classes."""
    def spread(df, n):
        df = df.sort_values("confidence", ascending=False)
        first = df.drop_duplicates("label")
        rest = df.drop(first.index)
        return pd.concat([first, rest]).head(n)

    ok = spread(pred_df[pred_df["correct"]], n_correct).assign(kind="correct")
    bad = spread(pred_df[~pred_df["correct"]], n_incorrect).assign(kind="incorrect")
    return pd.concat([ok, bad]).reset_index(drop=True)


def centre_mass(cam: np.ndarray) -> float:
    """Share of the heat-map mass inside the central 50% x 50% box: a rough hint of whether the
    model looked at the (usually centred) object or at the background. A heuristic, not a proof."""
    h, w = cam.shape
    inner = cam[h // 4: 3 * h // 4, w // 4: 3 * w // 4].sum()
    return float(inner / max(cam.sum(), 1e-8))


def gradcam_figure(model: torch.nn.Module, layer: torch.nn.Module, examples: pd.DataFrame, cfg: dict,
                   classes: list[str], clahe: bool, size: int, device, title: str, out_path):
    """Plot original | Grad-CAM overlay for every example and return a table for the notebook."""
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(True)  # Grad-CAM needs gradients w.r.t. the feature map
    ds = WasteDataset(examples, cfg, build_transform(cfg, train=False, size=size), clahe)
    rows, n = [], len(examples)
    fig, axes = plt.subplots(n, 2, figsize=(6.4, 3.1 * n), squeeze=False)
    with GradCAM(model=model, target_layers=[layer]) as cam:
        for i, r in examples.iterrows():
            x, _ = ds[i]
            mask = cam(input_tensor=x.unsqueeze(0).to(device), targets=[ClassifierOutputTarget(int(r["pred"]))])[0]
            rgb = denormalize(x, cfg).astype(np.float32)
            overlay = show_cam_on_image(rgb, mask, use_rgb=True)
            cm = centre_mass(mask)
            colour = "green" if r["kind"] == "correct" else "red"
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title(f"{r['kind']}: true = {r['label']}", fontsize=9, color=colour)
            axes[i, 1].imshow(overlay)
            axes[i, 1].set_title(f"pred = {classes[int(r['pred'])]} ({r['confidence']:.1%})", fontsize=9, color=colour)
            for a in axes[i]:
                a.axis("off")
            rows.append({"kind": r["kind"], "true": r["label"], "pred": classes[int(r["pred"])],
                         "confidence": round(float(r["confidence"]), 4), "cam_centre_mass": round(cm, 3),
                         "path": r["path"]})
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    return fig, pd.DataFrame(rows)
