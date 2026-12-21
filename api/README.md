# FastAPI backend (bonus)

Serves the trained classifiers locally with Uvicorn. Every model whose weights are in `models/`
(`<key>_final.pt`, `<key>_int8.onnx`) is **loaded once at startup**, not per request.

## Run

From the project root, with the `.venv` (see the main README):

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Swagger UI: <http://127.0.0.1:8000/docs>. Every endpoint can be tried there ("Try it out").

## Endpoints

| Method | Path | Input | Output |
|---|---|---|---|
| GET | `/health` | — | status, number of loaded models, default model, whether CLAHE is applied |
| GET | `/models` | — | the selectable models: key, name, kind, input size, weights file, test macro-F1 (from `results/metrics`) |
| POST | `/predict` | multipart `file` (JPEG/PNG/WebP/BMP, ≤ 10 MB); optional query `model` (dropdown in Swagger) | `model`, `display`, `top3` = [{`label`, `confidence`}] × 3, `inference_ms`, `filename` |

Without `model`, the deployment model is used (highest validation macro-F1, `results/metrics/best_model.json`).

## Errors

| Code | When |
|---|---|
| 400 | empty file, not decodable as an image, image smaller than 16×16 |
| 413 | file larger than 10 MB |
| 415 | content type is not an image type |
| 422 | missing `file`, or `model` is not one of the loaded models |
| 503 | no model weights found in `models/` |

## Example (PowerShell, curl.exe)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict?model=mobilenetv2" -F "file=@C:\path\to\bottle.jpg;type=image/jpeg"
```

Tests: `tests/test_api.py` (temporary random-weight models; checks every endpoint and error code).
The preprocessing is the validation/test preprocessing of training (`waste_cls.data.preprocess_array`).
