"""FastAPI endpoints with a temporary model folder (random MobileNetV2 + custom CNN weights)."""
import importlib
import io

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory, cfg):
    from waste_cls import models as M

    d = tmp_path_factory.mktemp("models")
    torch.save(M.build_pretrained(cfg, "mobilenetv2", pretrained=False).state_dict(), d / "mobilenetv2_final.pt")
    torch.save(M.build_baseline(cfg, "custom_cnn").state_dict(), d / "custom_cnn_final.pt")
    mp = pytest.MonkeyPatch()
    mp.setenv("AI_MODELS_DIR", str(d))
    import api.app as appmod

    appmod = importlib.reload(appmod)
    with TestClient(appmod.app) as c:
        yield c
    mp.undo()


def jpeg(w=320, h=240):
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["models_loaded"] == 2


def test_models(client):
    keys = {m["key"] for m in client.get("/models").json()}
    assert keys == {"mobilenetv2", "custom_cnn"}


@pytest.mark.parametrize("model", ["mobilenetv2", "custom_cnn"])
def test_predict_top3(client, model):
    r = client.post("/predict", params={"model": model}, files={"file": ("x.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["model"] == model and len(d["top3"]) == 3
    conf = [t["confidence"] for t in d["top3"]]
    assert conf == sorted(conf, reverse=True) and 0 < sum(conf) <= 1.0001


def test_default_model(client):
    r = client.post("/predict", files={"file": ("x.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 200


def test_errors(client):
    assert client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")}).status_code == 400
    assert client.post("/predict", files={"file": ("x.jpg", b"", "image/jpeg")}).status_code == 400
    assert client.post("/predict", params={"model": "resnet999"},
                       files={"file": ("x.jpg", jpeg(), "image/jpeg")}).status_code == 422
    assert client.post("/predict", files={"file": ("x.jpg", jpeg(8, 8), "image/jpeg")}).status_code == 400
    assert client.post("/predict").status_code == 422
    big = io.BytesIO(b"\xff" * (11 * 2**20))
    assert client.post("/predict", files={"file": ("x.jpg", big, "image/jpeg")}).status_code == 413
