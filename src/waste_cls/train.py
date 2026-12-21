"""One training engine for all eight models: AdamW, optional cosine schedule, class-weighted
cross-entropy, mixed precision on CUDA, early stopping on validation macro-F1, and a checkpoint
after every epoch so a Colab disconnect loses at most one epoch."""
from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .models import set_train_mode
from .utils import load_json, save_json


@torch.no_grad()
def predict(model: nn.Module, loader, device, amp: bool = False, max_batches: int | None = None,
            criterion: nn.Module | None = None):
    """Return (y_true, y_pred, probabilities, mean loss) for a loader. No augmentation, no grad."""
    model.eval()
    ys, probs, loss_sum, n = [], [], 0.0, 0
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * len(y)
        n += len(y)
        ys.append(y.cpu().numpy())
        probs.append(torch.softmax(logits, 1).cpu().numpy())
    y_true, p = np.concatenate(ys), np.concatenate(probs)
    return y_true, p.argmax(1), p, (loss_sum / n if criterion is not None else math.nan)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp, frozen_backbone,
                    max_batches=None) -> tuple[float, float]:
    set_train_mode(model, frozen_backbone)
    loss_sum, correct, n = 0.0, 0, 0
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


def atomic_save(obj, path: Path) -> None:
    """torch.save to a temporary file, then rename: a disconnect during the write (Colab, Drive)
    leaves the previous complete file in place instead of a truncated one."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state(loader=None) -> dict:
    gen = getattr(loader, "generator", None)
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loader": gen.get_state() if gen is not None else None}


def _set_rng_state(s: dict | None, loader=None) -> None:
    """Restore the random-number generators saved in last.pt (augmentation, dropout and the
    shuffling order of the training loader), so the resumed epochs continue the same sequence."""
    if not s:
        return
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    gen = getattr(loader, "generator", None)
    if s.get("loader") is not None and gen is not None:
        gen.set_state(s["loader"])


def run_stage(model: nn.Module, loaders: dict, *, stage_dir: str | Path, epochs: int, lr: float,
              weight_decay: float, scheduler: str, patience: int | None, device, amp: bool,
              frozen_backbone: bool, class_w: torch.Tensor | None, max_batches: int | None = None,
              checkpoints: bool = True, save_best: bool = True, log: Callable = print) -> dict:
    """Train the currently trainable parameters; select the epoch with the best val macro-F1.

    Files in ``stage_dir``: ``best.pt`` (weights of the best epoch), ``last.pt`` (resume state,
    written after EVERY epoch and deleted when the stage ends) and ``result.json`` (history + timing).
    ``last.pt`` holds the model weights, optimizer, AMP scaler, scheduler, random-number states and
    the stage state (completed epochs, history, best score/epoch, early-stopping counter, elapsed
    time). If ``result.json`` exists the stage is already finished: the best weights are reloaded
    and nothing is retrained. ``save_best=False`` (tuning trials) keeps only the resume state, so
    trials stay resumable without storing extra weights on Drive.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    result_path, best_path, last_path = stage_dir / "result.json", stage_dir / "best.pt", stage_dir / "last.pt"
    keep_best = checkpoints and save_best
    if result_path.exists():
        log(f"[resume] {stage_dir.name}: already finished, loading saved result")
        if keep_best and best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        return load_json(result_path)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if scheduler == "cosine" else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    criterion = nn.CrossEntropyLoss(weight=class_w.to(device) if class_w is not None else None)

    st = {"epoch": 0, "history": [], "best": -1.0, "best_epoch": -1, "bad": 0, "elapsed": 0.0}
    if checkpoints and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        if sched is not None:
            sched.load_state_dict(ck["scheduler"])
        st = ck["state"]
        _set_rng_state(ck.get("rng"), loaders.get("train"))
        log(f"[resume] {stage_dir.name}: continuing after epoch {st['epoch']}")

    stopped_early = False
    for epoch in range(st["epoch"], epochs):
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device,
                                          amp, frozen_backbone, max_batches)
        y, yp, _, va_loss = predict(model, loaders["val"], device, amp, max_batches, criterion)
        va_acc = float((y == yp).mean())
        va_f1 = float(f1_score(y, yp, average="macro", zero_division=0))
        cur_lr = optimizer.param_groups[0]["lr"]
        if sched is not None:
            sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        st["elapsed"] += dt
        st["history"].append({"epoch": epoch + 1, "lr": cur_lr, "train_loss": tr_loss, "train_acc": tr_acc,
                              "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1, "time_s": dt})
        if va_f1 > st["best"] + 1e-6:
            st.update(best=va_f1, best_epoch=epoch + 1, bad=0)
            if keep_best:
                atomic_save(model.state_dict(), best_path)
            mark = "*"
        else:
            st["bad"] += 1
            mark = ""
        st["epoch"] = epoch + 1
        log(f"epoch {epoch + 1:2d}/{epochs} | lr {cur_lr:.2e} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} macro-F1 {va_f1:.4f} {mark}| {dt:.0f}s")
        stop = patience is not None and st["bad"] >= patience
        if checkpoints:
            atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scaler": scaler.state_dict(), "scheduler": sched.state_dict() if sched else None,
                         "rng": _rng_state(loaders.get("train")), "state": st}, last_path)
        if stop:
            stopped_early = True
            log(f"early stopping: no val macro-F1 improvement for {patience} epochs")
            break

    result = {"lr": lr, "weight_decay": weight_decay, "scheduler": scheduler, "epochs_planned": epochs,
              "epochs_run": len(st["history"]), "best_epoch": st["best_epoch"],
              "best_val_macro_f1": st["best"], "train_time_s": st["elapsed"],
              "stopped_early": stopped_early, "history": st["history"]}
    save_json(result, result_path)
    if checkpoints:
        last_path.unlink(missing_ok=True)
    if keep_best:
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    return result


def tune_lr(make_model: Callable[[], nn.Module], loaders: dict, grid: list[float], *, base_dir: str | Path,
            epochs: int, log: Callable = print, **stage_kw) -> dict:
    """Small grid search over the learning rate, judged on VALIDATION macro-F1 only.

    Every trial starts from the same weights (``make_model``) and gets the same short budget.
    Each trial writes a resume checkpoint (``last.pt``) after every epoch, so a disconnect in the
    middle of a trial continues from its last finished epoch. When the trial ends only its
    ``result.json`` is kept (no weights), to keep Google Drive usage small. A finished trial
    (``result.json`` present) is not repeated.
    """
    trials = []
    for lr in grid:
        log(f"--- trial lr={lr:g}")
        trial_dir = Path(base_dir) / f"lr_{lr:g}"
        if (trial_dir / "result.json").exists():
            model = None                     # finished trial: no need to build the model
            r = load_json(trial_dir / "result.json")
            log(f"[resume] {trial_dir.name}: already finished, loading saved result")
        else:
            model = make_model()
            r = run_stage(model, loaders, stage_dir=trial_dir, epochs=epochs, lr=lr,
                          patience=None, checkpoints=True, save_best=False, log=log, **stage_kw)
        trials.append({"lr": lr, "best_val_macro_f1": r["best_val_macro_f1"], "train_time_s": r["train_time_s"]})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    best = max(trials, key=lambda t: t["best_val_macro_f1"])
    return {"grid": grid, "epochs_per_trial": epochs, "trials": trials, "best_lr": best["lr"],
            "tuning_time_s": sum(t["train_time_s"] for t in trials)}
