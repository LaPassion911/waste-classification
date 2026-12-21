import numpy as np
import torch

from waste_cls import evaluate as E

C = ["a", "b", "c"]


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = E.compute_metrics(y, p, C)
    assert m["accuracy"] == 4 / 6
    # per class: a P=1/2 R=1/2, b P=2/3 R=1, c P=1 R=1/2
    assert np.isclose(m["macro_precision"], (0.5 + 2 / 3 + 1) / 3)
    assert np.isclose(m["macro_recall"], (0.5 + 1 + 0.5) / 3)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]   # rows = true
    assert m["per_class"]["b"]["support"] == 2


def test_class_order_kept_with_missing_class():
    m = E.compute_metrics(np.array([0, 0]), np.array([0, 0]), C)
    assert len(m["confusion_matrix"]) == 3 and m["per_class"]["c"]["support"] == 0


def test_top_confusions():
    m = E.compute_metrics(np.array([0, 0, 0, 1]), np.array([1, 1, 0, 1]), C)
    t = E.top_confusions(m, C)
    assert (t.iloc[0]["true"], t.iloc[0]["predicted"], t.iloc[0]["count"]) == ("a", "b", 2)


def test_size_and_latency(tmp_path):
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    mb = E.save_weights(model, tmp_path / "m.pt")
    assert 0 < mb < 0.1
    b = E.benchmark_latency(model, torch.device("cpu"), 32, warmup=1, repeats=3)
    assert b["mean_ms"] > 0 and b["repeats"] == 3
