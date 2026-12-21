"""Small front end (bonus): a Gradio page that sends an image to the FastAPI backend.

Start the API first, then (from the project root, .venv active):
    python app/gradio_app.py            # opens http://127.0.0.1:7860
Option: --api http://127.0.0.1:8000  (the backend address)
"""
from __future__ import annotations

import argparse
import mimetypes
from pathlib import Path

import gradio as gr
import requests


def build(api: str) -> gr.Blocks:
    def models():
        try:
            ms = requests.get(f"{api}/models", timeout=5).json()
        except requests.RequestException:
            return [], None
        choices = [(f"{m['display']}" + (f"  (test macro-F1 {m['test_macro_f1']:.3f})" if m["test_macro_f1"] else ""), m["key"])
                   for m in ms]
        default = next((m["key"] for m in ms if m["default"]), choices[0][1] if choices else None)
        return choices, default

    def classify(path, key):
        if path is None:
            raise gr.Error("Please upload or capture an image first.")
        mime = mimetypes.guess_type(path)[0] or "image/jpeg"
        with open(path, "rb") as fh:
            try:
                r = requests.post(f"{api}/predict", params={"model": key} if key else None,
                                  files={"file": (Path(path).name, fh, mime)}, timeout=60)
            except requests.RequestException as e:
                raise gr.Error(f"API not reachable at {api}: start it with `uvicorn api.app:app`. ({e})")
        if r.status_code != 200:
            raise gr.Error(f"API error {r.status_code}: {r.json().get('detail')}")
        d = r.json()
        return ({t["label"]: t["confidence"] for t in d["top3"]},
                f"**Model:** {d['display']} · **server time:** {d['inference_ms']:.0f} ms")

    choices, default = models()
    with gr.Blocks(title="Waste classifier") as demo:
        gr.Markdown("# ♻️ Waste & Recycling Classifier\nUpload a photo of **one** waste item. "
                    "The FastAPI backend returns the top-3 of 10 classes.")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="filepath", sources=["upload", "webcam", "clipboard"], label="photo")
                model = gr.Dropdown(choices=choices, value=default, label="model")
                refresh = gr.Button("refresh model list", size="sm")
                btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=3, label="top-3 prediction")
                info = gr.Markdown()
        if not choices:
            gr.Markdown(f"⚠ No models found at `{api}`: is the API running, and are weights in `models/`?")
        btn.click(classify, [img, model], [label, info])
        refresh.click(lambda: gr.Dropdown(choices=models()[0], value=models()[1]), None, model)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build(a.api).launch(server_name="127.0.0.1", server_port=a.port)
