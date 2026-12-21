"""Training engine on a tiny synthetic problem: learning, checkpoint selection, resume, tuning."""
import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from waste_cls import train as T
from waste_cls.utils import seed_everything


def loaders():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 8, generator=g)
    y = (x[:, 0] > 0).long()
    ds = TensorDataset(x, y)
    return {"train": DataLoader(ds, batch_size=16, shuffle=True, generator=g), "val": DataLoader(ds, batch_size=32)}


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(8, 16)
        self.fc = nn.Linear(16, 2)

    def forward(self, x):
        return self.fc(torch.relu(self.body(x)))


KW = dict(weight_decay=0.0, scheduler="cosine", device=torch.device("cpu"), amp=False,
          frozen_backbone=False, class_w=None, log=lambda *a: None)


def test_learns_and_saves(tmp_path):
    seed_everything(0)
    r = T.run_stage(Net(), loaders(), stage_dir=tmp_path / "s", epochs=15, lr=0.05, patience=None, **KW)
    assert r["best_val_macro_f1"] > 0.9
    assert (tmp_path / "s" / "best.pt").exists() and not (tmp_path / "s" / "last.pt").exists()
    assert len(r["history"]) == 15 and r["train_time_s"] > 0
    saved = json.loads((tmp_path / "s" / "result.json").read_text())
    assert saved["best_epoch"] == r["best_epoch"]


def test_finished_stage_is_not_retrained(tmp_path):
    seed_everything(0)
    m = Net()
    r1 = T.run_stage(m, loaders(), stage_dir=tmp_path / "s", epochs=3, lr=0.05, patience=None, **KW)
    m2 = Net()
    r2 = T.run_stage(m2, loaders(), stage_dir=tmp_path / "s", epochs=3, lr=0.05, patience=None, **KW)
    assert r1["history"] == r2["history"]
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b), "the best weights must be reloaded"


def test_resume_after_interruption(tmp_path):
    seed_everything(0)
    calls = {"n": 0}

    def crash(msg):
        if msg.startswith("epoch"):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt  # simulated Colab disconnect during epoch 3's bookkeeping

    with pytest.raises(KeyboardInterrupt):
        T.run_stage(Net(), loaders(), stage_dir=tmp_path / "s", epochs=5, lr=0.05, patience=None,
                    **{**KW, "log": crash})
    assert (tmp_path / "s" / "last.pt").exists()
    msgs = []
    r = T.run_stage(Net(), loaders(), stage_dir=tmp_path / "s", epochs=5, lr=0.05, patience=None,
                    **{**KW, "log": msgs.append})
    assert any("continuing after epoch 2" in m for m in msgs)
    assert [h["epoch"] for h in r["history"]] == [1, 2, 3, 4, 5]


def test_resumed_run_matches_uninterrupted_run(tmp_path):
    """Weights, optimizer, scheduler and random-number states (incl. the loader's shuffle order)
    are restored, so an interrupted + resumed stage gives the same history as one without a break."""
    seed_everything(0)
    ref = T.run_stage(Net(), loaders(), stage_dir=tmp_path / "ref", epochs=5, lr=0.05, patience=None, **KW)

    calls = {"n": 0}

    def crash(msg):
        if msg.startswith("epoch"):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt

    seed_everything(0)
    ld = loaders()
    with pytest.raises(KeyboardInterrupt):
        T.run_stage(Net(), ld, stage_dir=tmp_path / "s", epochs=5, lr=0.05, patience=None, **{**KW, "log": crash})
    ck = torch.load(tmp_path / "s" / "last.pt", weights_only=False)
    assert {"model", "optimizer", "scaler", "scheduler", "rng", "state"} <= set(ck)
    assert ck["state"]["epoch"] == 2 and ck["scheduler"] is not None
    res = T.run_stage(Net(), loaders(), stage_dir=tmp_path / "s", epochs=5, lr=0.05, patience=None, **KW)
    for a, b in zip(ref["history"], res["history"]):
        assert a["train_loss"] == pytest.approx(b["train_loss"]) and a["val_macro_f1"] == pytest.approx(b["val_macro_f1"])


def test_tuning_trial_resumes_mid_trial(tmp_path):
    seed_everything(0)
    calls = {"n": 0}

    def crash(msg):
        if msg.startswith("epoch"):
            calls["n"] += 1
            if calls["n"] == 2:              # during the first trial's 2nd epoch bookkeeping
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        T.tune_lr(Net, loaders(), [0.05, 0.0], base_dir=tmp_path / "t", epochs=3, **{**KW, "log": crash})
    assert (tmp_path / "t" / "lr_0.05" / "last.pt").exists(), "a trial must checkpoint every epoch"
    msgs = []
    res = T.tune_lr(Net, loaders(), [0.05, 0.0], base_dir=tmp_path / "t", epochs=3, **{**KW, "log": msgs.append})
    assert any("lr_0.05: continuing after epoch 1" in m for m in msgs)
    assert len(res["trials"]) == 2 and not any((tmp_path / "t").rglob("*.pt"))
    msgs.clear()
    T.tune_lr(Net, loaders(), [0.05, 0.0], base_dir=tmp_path / "t", epochs=3, **{**KW, "log": msgs.append})
    assert sum("already finished" in m for m in msgs) == 2, "finished trials are not repeated"


def test_early_stopping(tmp_path):
    seed_everything(0)
    r = T.run_stage(Net(), loaders(), stage_dir=tmp_path / "s", epochs=30, lr=0.0, patience=2, **KW)
    assert r["stopped_early"] and r["epochs_run"] == 3


def test_tune_lr_picks_best(tmp_path):
    seed_everything(0)
    res = T.tune_lr(Net, loaders(), [0.0, 0.05], base_dir=tmp_path / "t", epochs=4,
                    **{k: v for k, v in KW.items()})
    assert res["best_lr"] == 0.05 and len(res["trials"]) == 2
    assert not any((tmp_path / "t").rglob("*.pt")), "tuning trials must not store weights"
