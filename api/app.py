"""FastAPI backend (bonus): serves the trained waste classifiers.

Run from the project root (with the .venv active):
    uvicorn api.app:app --host 127.0.0.1 --port 8000
then open http://127.0.0.1:8000/docs (Swagger UI).

* All models whose weights are in models/ (<key>_final.pt, <key>_int8.onnx) are loaded ONCE at startup.
* GET  /health   service status
* GET  /models   the models that can be chosen
* POST /predict  multipart image upload + optional ?model=<key>  ->  top-3 classes with confidences
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from api.schemas import ClassScore, Health, ModelInfo, Prediction  # noqa: E402
from waste_cls.config import load_config, results_dir  # noqa: E402
from waste_cls.inference import Predictor, available  # noqa: E402
from waste_cls.utils import load_json  # noqa: E402

MAX_BYTES = 10 * 2**20
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
CFG = load_config()

# The choice list in Swagger is built from the weight files present (scan only; loading happens at startup).
ModelKey = Enum("ModelKey", {k: k for k in available(CFG)} or {"none": "none"}, type=str)
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = Predictor(CFG)          # every model is loaded here, once
    yield
    STATE.clear()


app = FastAPI(
    title="Waste & Recycling Classifier API",
    description="CV track #6 team project. Upload a photo of one waste item and get the top-3 of 10 classes "
                "(battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash) "
                "from any of the compared models.",
    version="1.0.0",
    lifespan=lifespan,
)


def predictor() -> Predictor:
    return STATE["predictor"]


@app.get("/health", response_model=Health, tags=["service"])
def health():
    p = predictor()
    return Health(status="ok" if p.models else "no models loaded: put <key>_final.pt files in models/",
                  models_loaded=len(p.models), default_model=p.default_key(), clahe=p.clahe)


@app.get("/models", response_model=list[ModelInfo], tags=["models"])
def list_models():
    p, default = predictor(), predictor().default_key()
    out = []
    for k, m in p.models.items():
        rec = results_dir() / "metrics" / f"{k}.json"
        f1 = None
        if rec.exists():
            r = load_json(rec)
            if not r.get("smoke_test"):
                f1 = r["test"][r["final_stage"]]["macro_f1"]
        out.append(ModelInfo(key=k, display=m.display, kind=m.kind, input_size=m.size, weights_file=m.file,
                             test_macro_f1=f1, default=k == default))
    return out


@app.post("/predict", response_model=Prediction, tags=["prediction"],
          responses={400: {"description": "not a valid image"}, 404: {"description": "unknown model"},
                     413: {"description": "file too large"}, 415: {"description": "unsupported file type"}})
async def predict(file: UploadFile = File(..., description="a JPEG/PNG/WebP/BMP photo, at most 10 MB"),
                  model: ModelKey | None = Query(None, description="model key; empty = the deployment model")):
    p = predictor()
    if not p.models:
        raise HTTPException(503, "no models are loaded on the server")
    key = model.value if model is not None else p.default_key()
    if key not in p.models:
        raise HTTPException(404, f"unknown model '{key}'. Available: {sorted(p.models)}")
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"unsupported content type '{file.content_type}'; send one of {sorted(ALLOWED_TYPES)}")
    data = await file.read()
    if not data:
        raise HTTPException(400, "the uploaded file is empty")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"file is {len(data) / 2**20:.1f} MB; the limit is 10 MB")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "the file could not be decoded as an image")
    if min(bgr.shape[:2]) < 16:
        raise HTTPException(400, f"image too small ({bgr.shape[1]}x{bgr.shape[0]}); at least 16x16 px")
    res = p.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), key, k=3)
    return Prediction(model=key, display=res["display"], filename=file.filename,
                      top3=[ClassScore(label=t["class"], confidence=t["confidence"]) for t in res["top"]],
                      inference_ms=res["inference_ms"])
