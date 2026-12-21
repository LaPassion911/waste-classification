"""Real-time webcam client (bonus): live class + confidence from the laptop camera.

Runs LOCALLY (Colab has no direct webcam access) and loads the model directly, so no server is needed:
    python app/webcam_client.py                       # deployment model (results/metrics/best_model.json)
    python app/webcam_client.py --model mobilenetv2   # any key with weights in models/
    python app/webcam_client.py --model convnext_tiny_int8   # the INT8 ONNX model from notebook 09
How it ignores you (--method held, the default; app/held_item.py): a ready-made Google MediaPipe model marks hair, face,
skin and clothes in every picture. Only an object that touches your hand is cut out and classified.
  1. "Hands down": keep the hands out of the picture for a few seconds and move the head slowly left and right.
  2. Hold up ONE item. Without a hand in the picture nothing is classified. Space repeats step 1 (camera moved).
Other methods: --method colour (the earlier version without MediaPipe, app/item_finder.py) and --method square
(classifies the complete square, pauses while a face is inside it).
Keys (click the camera window first): Space = repeat the start, Esc or q = quit,
f or F11 = full screen on/off, d = show/hide details (item outline, top 3, the cut-out); a box with the label marks the item,
s = save a screenshot to docs/screenshots/ (it shows your face: do not publish it).

The model knows only the 10 waste classes, so it names one for ANY new object. Display rules (they change neither the
model nor any reported metric): scores are averaged over the last predictions; below --min-confidence the label is
"not sure". The models run in a background thread, so the picture stays smooth while a prediction is calculated.
At exit the measured speed is written to results/metrics/bonus_webcam_<model>.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
from held_item import HeldItemFinder, Segmenter  # noqa: E402
from item_finder import ItemFinder  # noqa: E402
from waste_cls.config import results_dir  # noqa: E402
from waste_cls.inference import Predictor, available  # noqa: E402
from waste_cls.utils import hardware_info, load_json, save_json  # noqa: E402


def deployment_key(found: dict) -> str:
    best = results_dir() / "metrics" / "best_model.json"
    if best.exists():
        k = load_json(best)["deployment_model"]
        if f"{k}_int8" in found:      # prefer the quantised version on a laptop CPU
            return f"{k}_int8"
        if k in found:
            return k
    return next(iter(found))


FACE_MODEL = ROOT / "app" / "assets" / "face_detection_yunet_2023mar.onnx"
PERSON_MODEL = ROOT / "app" / "assets" / "selfie_multiclass_256x256.tflite"
SCENE_S, HAND_S = 5.0, 5.0   # seconds for step 1 (hands down) and step 2 (empty hand)
PANEL = 340        # minimum width of the text panel to the right of the picture
GREEN, ORANGE = (0, 200, 0), (0, 165, 255)


def load_face_detector():
    """OpenCV YuNet detector, or None when its model file is not installed."""
    return cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (320, 320), score_threshold=0.7) if FACE_MODEL.exists() else None


def square(h: int, w: int, share: float):
    s = int(share * min(h, w))
    return (w - s) // 2, (h - s) // 2, s, s


def screen_size() -> tuple[int, int]:
    if sys.platform == "win32":
        import ctypes

        return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    return 1280, 720


class Keys:
    """Letter keys by their place on the keyboard (Windows), so they also work with an Arabic layout or Caps Lock."""

    CODES = {"f": (0x46, 0x7A), "s": (0x53,), "d": (0x44,), "q": (0x51,)}     # 0x7A = F11

    def __init__(self, window: str):
        self.window, self.down = window, set()
        self.user32 = None
        if sys.platform == "win32":
            import ctypes

            self.user32 = ctypes.WinDLL("user32")
            self.user32.FindWindowW.restype = self.user32.GetForegroundWindow.restype = ctypes.c_void_p
            self.read("", False)                                    # forget keys pressed before the start

    def read(self, typed: str, active: bool | None = None) -> set[str]:
        if self.user32 is None:
            return {typed.lower()} & set(self.CODES)
        if active is None:                                          # only while the camera window is in front
            active = self.user32.GetForegroundWindow() == self.user32.FindWindowW(None, self.window)
        hit = set()
        for name, codes in self.CODES.items():
            for code in codes:
                state = self.user32.GetAsyncKeyState(code)
                if state & 0x8001 and code not in self.down and active:
                    hit.add(name)
                (self.down.add if state & 0x8000 else self.down.discard)(code)
        return hit


def draw(frame, box, title, ok, scores, status, screen, outline=None, seen=None, target=None):
    """Full-screen canvas: the picture on the left, the result panel on the right (no text covers the item)."""
    sw, sh = screen
    h, w = frame.shape[:2]
    k = min(sh / h, (sw - PANEL) / w)
    pw, ph = int(w * k), int(h * k)
    pic = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_LINEAR)
    colour = GREEN if ok else ORANGE
    x0, y0, bw, bh = (int(v * k) for v in box)
    cv2.rectangle(pic, (x0 + 2, y0 + 2), (x0 + bw - 3, y0 + bh - 3), colour, 4)
    if outline is not None:
        cv2.polylines(pic, [((e + [box[0], box[1]]) * k).astype(np.int32) for e in outline], True, (255, 200, 0), 3, cv2.LINE_AA)
    if target is not None:                         # detection box around the item, with its label
        (tx, ty, tw, th), label = target
        tx, ty, tw, th = (int(v * k) for v in (tx + box[0], ty + box[1], tw, th))
        cv2.rectangle(pic, (tx, ty), (tx + tw, ty + th), colour, 3, cv2.LINE_AA)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        ly = ty - 8 if ty - lh - 16 > 0 else ty + th + lh + 12
        cv2.rectangle(pic, (tx, ly - lh - 8), (tx + lw + 12, ly + 6), colour, -1)
        cv2.putText(pic, label, (tx + 6, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    out = np.full((sh, sw, 3), 24, np.uint8)
    top = (sh - ph) // 2
    out[top:top + ph, :pw] = pic

    def text(line, y, size, col, thick=1):
        cv2.putText(out, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, col, thick, cv2.LINE_AA)

    x, y = pw + 20, 70
    for line in title:
        text(line, y, 1.1, colour, 2)
        y += 44
    y += 30
    for name, v in scores:
        text(f"{name}  {v:.0%}", y, 0.65, (230, 230, 230))
        cv2.rectangle(out, (x, y + 12), (sw - 20, y + 26), (70, 70, 70), -1)
        cv2.rectangle(out, (x, y + 12), (x + int((sw - 20 - x) * v), y + 26), colour, -1)
        y += 70
    bottom = sh - 30 - 26 * len(status)
    side = min(190, bottom - y - 20, sw - 20 - x)
    if seen is not None and side >= 60:
        text("the model sees:", y, 0.5, (165, 165, 165))
        out[y + 10:y + 10 + side, x:x + side] = cv2.resize(seen, (side, side), interpolation=cv2.INTER_AREA)
    for i, line in enumerate(reversed(status)):
        text(line, sh - 30 - 26 * i, 0.5, (165, 165, 165))
    return out


class Analyser:
    """Finds the item in one picture and classifies it; runs in the background thread."""

    def __init__(self, method: str, predictor: Predictor, key: str, detector):
        self.method, self.p, self.key = method, predictor, key
        self.held = HeldItemFinder(Segmenter(PERSON_MODEL)) if method == "held" else None
        self.colour = ItemFinder(detector)

    def learn_scene(self, crops) -> None:
        ok = self.held.learn(crops[::max(1, len(crops) // 12)]) if self.held else self.colour.learn_scene(crops[-10:])
        if not ok:
            print("no face found at the start: sit so that the camera sees your head, then press Space")

    def learn_hand(self, crops) -> bool:
        return self.colour.learn_hand(crops[::max(1, len(crops) // 12)]) > 0

    def __call__(self, crop) -> dict:
        out = {"message": None, "outline": None, "seen": None, "scores": None, "ms": 0.0, "box": None, "views": []}
        if self.method == "square":
            out["seen"] = crop
            if self.colour.faces(crop):
                out["message"] = ["Move your", "face out of", "the square"]
        elif self.method == "held":
            item = self.held.find(crop)
            out["outline"], out["seen"], out["box"] = item["outline"], item["cut"], item["box"]
            if item["cut"] is not None:            # vote of two views: cut-out and box with real background
                out["views"] = [item["cut"], self.held.box_crop(crop, item["box"])]
            if item["cut"] is None:
                out["message"] = ["Item not", "clear, turn", "or move it"] if item["hand"] else ["Hold up", "one item"]
        else:
            item = self.colour.find(crop)
            if item["changed"] > 0.6:
                out["message"] = ["You moved:", "press Space"]
            elif item["cut"] is None:
                out["message"] = ["Show one", "item"]
            else:
                out["outline"], out["seen"] = [item["outline"]], item["cut"]
        if out["message"] is None:
            scores, ms = {c: 0.0 for c in self.p.classes}, 0.0
            views = out["views"] or [out["seen"]]
            for view in views:
                res = self.p.predict(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), self.key, k=len(self.p.classes))
                ms += res["inference_ms"]
                for c in res["top"]:
                    scores[c["class"]] += c["confidence"] / len(views)
            out["scores"], out["ms"] = scores, ms / len(views)
        return out


def overlap(a, b) -> float:
    """Intersection over union of two boxes (x, y, w, h)."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max(1, a[2] * a[3] + b[2] * b[3] - inter)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model key (see models/); default = deployment model")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after N seconds (0 = until q)")
    ap.add_argument("--box", type=float, default=0.95, help="square size for --method colour and square (0.3 to 1)")
    ap.add_argument("--min-confidence", type=float, default=0.6, help="below this the label is 'not sure'")
    ap.add_argument("--method", choices=["held", "colour", "square"], default="held", help="how the item is found (see above)")
    ap.add_argument("--no-face-check", action="store_true", help="do not look for faces (e.g. to show a magazine cover)")
    ap.add_argument("--details", action="store_true", help="start with the details shown (key d)")
    ap.add_argument("--window", action="store_true", help="start in a normal window instead of full screen")
    ap.add_argument("--smooth", type=int, default=3, help="average the last N predictions")
    a = ap.parse_args()
    if not (0.3 <= a.box <= 1 and 0 <= a.min_confidence <= 1 and a.smooth >= 1):
        ap.error("use --box 0.3 to 1, --min-confidence 0 to 1, --smooth at least 1")

    found = available()
    if not found:
        sys.exit("No weights in models/. Download <key>_final.pt (README → Saved models) first.")
    key = a.model or deployment_key(found)
    if key not in found:
        sys.exit(f"model '{key}' not found. Available: {sorted(found)}")
    p = Predictor(keys=[key])          # load only the model we use
    print(f"model: {p.models[key].display} ({p.models[key].kind}), CLAHE: {p.clahe}")
    detector = None if a.no_face_check or a.method == "held" else load_face_detector()
    try:
        analyse = Analyser(a.method, p, key, detector)
    except (ImportError, FileNotFoundError) as e:
        print(f"MediaPipe is not available ({e}); using --method colour")
        a.method, detector = "colour", None if a.no_face_check else load_face_detector()
        analyse = Analyser(a.method, p, key, detector)
    print("method:", a.method)
    print("To stop: click the camera window, then press Esc or q. Space = repeat the start, f = full screen on/off.")

    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {a.camera}: is it connected and not used by another app?")
    shots = ROOT / "docs" / "screenshots"
    frames, model_times, t_start, fps = 0, [], time.perf_counter(), 0.0
    t_prev = t_start
    recent, window = deque(maxlen=a.smooth), "Waste classifier"
    screen, full = screen_size(), not a.window
    first = "ready" if a.method == "square" else "scene"
    step, step_from, shots_taken = first, time.perf_counter(), []
    waiting = {"message": ["One moment..."], "outline": None, "seen": None, "scores": None, "ms": 0.0}
    last, last_box, job, worker = waiting, None, None, ThreadPoolExecutor(1)      # job = the picture being analysed right now
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, screen[0] * 3 // 4, screen[1] * 3 // 4)

    def set_full(on: bool) -> None:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)

    set_full(full)
    keys, details = Keys(window), a.details
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera returned no frame; stopping")
                break
            fh, fw = frame.shape[:2]
            box = (0, 0, fw, fh) if a.method == "held" else square(fh, fw, a.box)
            crop = frame[box[1]:box[1] + box[3], box[0]:box[0] + box[2]].copy()
            if step in ("scene", "hand"):
                left = (SCENE_S if step == "scene" else HAND_S) - (time.perf_counter() - step_from)
                lines = {"scene": ["Hands down,", "move head", "slowly"] if a.method == "held" else ["1) Hands down", "sit still"],
                         "hand": ["2) Show your", "EMPTY hand,", "turn it"]}[step]
                last = {**waiting, "message": [*lines, f"{max(0, int(np.ceil(left)))}"]}
                if left < (1.0 if step == "scene" and a.method == "colour" else 3.0):     # first get ready
                    shots_taken.append(crop)
                if left <= 0:
                    if job is not None:
                        job.result()                # the old picture must not mix with the new start
                    job = worker.submit(analyse.learn_scene if step == "scene" else analyse.learn_hand, shots_taken)
                    step, shots_taken, last = f"learn {step}", [], waiting
            elif step.startswith("learn"):
                if job.done():
                    ok = job.result()
                    if step == "learn hand" and not ok:
                        print("no hand seen, repeating step 2")
                    again = a.method == "colour" and (step == "learn scene" or not ok)
                    step, step_from, job = "hand" if again else "ready", time.perf_counter(), None
            elif job is None or job.done():
                if job is not None:
                    last = job.result()
                    if last["scores"] is None:
                        recent.clear()              # forget old scores: they belong to another item
                    else:
                        if last["box"] is not None and last_box is not None and overlap(last["box"], last_box) < 0.3:
                            recent.clear()          # the box jumped: another item, do not mix the scores
                        last_box = last["box"]
                        recent.append(last["scores"])
                        model_times.append(last["ms"])
                job = worker.submit(analyse, crop)
            frames += 1
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1 / max(now - t_prev, 1e-6)) if frames > 1 else 0.0
            t_prev = now
            ms = f"{model_times[-1]:.0f} ms" if model_times else "-"
            status = [p.models[key].display, f"{fps:.1f} FPS | model {ms}", "Space = start again", "Esc = quit    s = screenshot", "f = full screen  d = details"]
            if last["scores"] is None:
                shown = draw(frame, box, last["message"], False, [], status, screen)
            else:
                mean = {c: float(np.mean([r[c] for r in recent])) for c in p.classes}
                top = sorted(mean.items(), key=lambda kv: -kv[1])[:3]
                sure = top[0][1] >= a.min_confidence
                title = [top[0][0], f"{top[0][1]:.0%}"] if sure else ["not sure", "show one item,", "closer"]
                label = f"{top[0][0]} {top[0][1]:.0%}" if sure else "not sure"
                shown = draw(frame, box, title, sure, top if details else [], status, screen,
                             last["outline"] if details else None, last["seen"] if details and a.method != "square" else None,
                             (last["box"], label) if last["box"] is not None else None)
            cv2.imshow(window, shown)
            k = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:      # closed with X
                break
            hit = keys.read(chr(k))
            if k == 27 or "q" in hit:
                break
            if k == ord(" "):
                step, step_from, shots_taken, last = first, time.perf_counter(), [], waiting
                recent.clear()
            if "d" in hit:
                details = not details
            if "f" in hit:
                full = not full
                set_full(full)
            if "s" in hit:
                shots.mkdir(parents=True, exist_ok=True)
                f = shots / f"webcam_{key}_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(f), shown)
                print("saved", f)
            if a.max_seconds and now - t_start > a.max_seconds:
                break
    finally:
        worker.shutdown(wait=True)
        cap.release()
        cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t_start
    if frames > 10 and model_times:
        stats = {"model": key, "kind": p.models[key].kind, "frames": frames, "seconds": elapsed,
                 "mean_fps": frames / elapsed, "model_ms_mean": float(np.mean(model_times)),
                 "model_ms_median": float(np.median(model_times)), "predictions_per_second": len(model_times) / elapsed,
                 "box_share": a.box, "smooth": a.smooth, "min_confidence": a.min_confidence, "face_check": detector is not None, "method": a.method,
                 "hardware": hardware_info()}
        out = ROOT / "results" / "metrics" / f"bonus_webcam_{key}.json"
        save_json(stats, out)
        print(f"{stats['mean_fps']:.1f} FPS over {frames} frames, model {stats['model_ms_mean']:.1f} ms -> {out}")


if __name__ == "__main__":
    main()
