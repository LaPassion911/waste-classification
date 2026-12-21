"""Audit the results that came back from Colab BEFORE any number is used in the README.

    python scripts/verify_results.py            # prints a report; exit code 1 if a check fails

Checks: split files unchanged (SHA-256); every record exists, is not a smoke test, was evaluated on the
full test split (1,839 images, per-class support = test.csv); metrics recomputed from the saved
prediction CSVs equal the recorded metrics; budgets respected (<= 5 FE + 10 FT, <= 15 baseline
epochs); GPU named; notebooks executed (outputs, no error cells, markdown present); README results
block matches comparison.csv.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("AI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waste_cls.config import load_config  # noqa: E402
from waste_cls.evaluate import compute_metrics  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from team_package_models import MODELS as PACKAGES  # noqa: E402  (owner + package folder per model, D22-D23)

# Official notebooks: 01 and 08 in notebooks/, the six model notebooks in Team_Model_Packages/<member>/.
NOTEBOOKS = [Path("notebooks/01_data_eda_preprocessing_baselines.ipynb")]
NOTEBOOKS += [Path("Team_Model_Packages") / p["folder"] / "MODEL_TRAINING_NOTEBOOK.ipynb" for p in PACKAGES.values()]
NOTEBOOKS += [Path("notebooks/08_model_comparison.ipynb")]
problems: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        problems.append(msg)


def main() -> None:
    cfg = load_config()
    classes = cfg["project"]["classes"]
    met = ROOT / "results" / "metrics"
    print("1. split files")
    d = ROOT / cfg["data"]["splits_dir"]
    for line in (d / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split()
        check(hashlib.sha256((d / name).read_bytes()).hexdigest() == h, f"{name} unchanged")
    test = pd.read_csv(d / "test.csv")
    support = test["label"].value_counts().to_dict()

    print("2. model records")
    tr = cfg["training"]
    for key in list(cfg["models"]) + list(cfg["baselines"]):
        f = met / f"{key}.json"
        if not f.exists():
            check(False, f"{key}: record missing (notebook not run / not copied)")
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        check(not r.get("smoke_test"), f"{key}: real run (not smoke test)")
        check(bool(r["hardware"].get("gpu")), f"{key}: trained on GPU {r['hardware'].get('gpu')}")
        for stage, m in r["test"].items():
            check(m["n"] == len(test), f"{key}/{stage}: evaluated on all {len(test)} test images (n={m['n']})")
            check(all(m["per_class"][c]["support"] == support[c] for c in classes), f"{key}/{stage}: per-class support = test.csv")
            p = ROOT / "results" / "predictions" / f"{key}_{stage}_test.csv"
            if p.exists():
                pdf = pd.read_csv(p)
                re = compute_metrics(pdf["y"].to_numpy(), pdf["pred"].to_numpy(), classes)
                same = all(np.isclose(re[k], m[k]) for k in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1"))
                check(same and re["confusion_matrix"] == m["confusion_matrix"], f"{key}/{stage}: metrics recomputed from predictions match")
                check(pdf["path"].tolist() == test["path"].tolist(), f"{key}/{stage}: predictions are in test.csv order")
            else:
                check(False, f"{key}/{stage}: predictions CSV missing")
        st = r["stages"]
        if r["type"] == "pretrained":
            want = PACKAGES[key]["member"]
            check(r.get("owner") == want, f"{key}: run by the official package notebook (owner {r.get('owner')}, expected {want})")
            check(st["feature_extraction"]["epochs_run"] <= tr["feature_extraction"]["epochs"]
                  and st["fine_tuning"]["epochs_run"] <= tr["fine_tuning"]["epochs"], f"{key}: epoch budget respected")
            check(set(r["test"]) == {"feature_extraction", "fine_tuning"}, f"{key}: both stages reported")
        else:
            check(st["from_scratch"]["epochs_run"] <= cfg["baselines"][key]["epochs"], f"{key}: epoch budget respected")
        check(r["seed"] == cfg["project"]["seed"], f"{key}: seed {r['seed']}")

    print("3. notebooks")
    for rel in NOTEBOOKS:
        p, n = ROOT / rel, rel.as_posix()
        if not p.exists():
            check(False, f"{n}: notebook missing")
            continue
        cells = json.loads(p.read_text(encoding="utf-8"))["cells"]
        code = [c for c in cells if c["cell_type"] == "code"]
        executed = sum(bool(c.get("outputs")) for c in code)
        # A cell without output is fine if it has an execution number (it ran, e.g. a function definition) or if it
        # has nothing to show (assignment, guard). Colab sometimes saves cells without their execution number.
        silent = [c for c in code if not c.get("outputs") and not c.get("execution_count")]
        unrun = sum(any(w in "".join(c["source"]) for w in ("print(", "display(", "plt.show(")) for c in silent)
        errors = sum(any(o.get("output_type") == "error" for o in c.get("outputs", [])) for c in code)
        mdc = sum(c["cell_type"] == "markdown" for c in cells)
        smoke = any("SMOKE TEST" in json.dumps(c.get("outputs", [])) for c in code)
        check(executed > 0 and unrun == 0 and errors == 0 and mdc >= 5 and not smoke,
              f"{n}: {executed}/{len(code)} code cells with output, {unrun} unrun, {errors} errors, {mdc} markdown cells, smoke={smoke}")

    print("4. README results block")
    comp = met / "comparison.csv"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if comp.exists():
        t = pd.read_csv(comp)
        for _, row in t.iterrows():
            check(f"{row['macro_f1']:.4f}" in readme and f"{row['accuracy']:.4f}" in readme,
                  f"README shows {row['model']} accuracy {row['accuracy']:.4f} / macro-F1 {row['macro_f1']:.4f}")
    else:
        check(False, "results/metrics/comparison.csv missing (run notebook 08)")

    print(f"\n{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
