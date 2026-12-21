"""Copy the Colab outputs (downloaded from Google Drive) into the repository.

    python scripts/collect_results.py --outputs <unzipped AI_Project_outputs> [--notebooks <folder with executed .ipynb>]
                                      [--packages <downloaded Team_Model_Packages folder>]

* metrics/*.json|csv|md -> results/metrics/      (committed)
* figures/*.png          -> results/figures/      (committed)
* predictions/*.csv      -> results/predictions/  (committed; small)
* checkpoints/*_final.pt -> models/               (NOT committed: .gitignore; share via a Drive link)
* --notebooks: executed notebooks (they must contain outputs) -> notebooks/
* --packages: executed Team_Model_Packages/<member>/MODEL_TRAINING_NOTEBOOK.ipynb -> the same place in the repo
Smoke-test records are refused. Nothing in data/ is touched.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("AI_PROJECT_ROOT", Path(__file__).resolve().parents[1]))


def copy(files, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in files:
        shutil.copy2(f, dest / f.name)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--notebooks", type=Path)
    ap.add_argument("--packages", type=Path, help="downloaded Team_Model_Packages folder (executed model notebooks)")
    a = ap.parse_args()
    src = a.outputs
    if not (src / "metrics").exists():
        sys.exit(f"{src} has no metrics/ folder: point --outputs at the unzipped AI_Project_outputs")
    metrics, smoke = [], []
    for f in sorted((src / "metrics").glob("*")):
        if f.suffix == ".json":
            try:
                if json.loads(f.read_text(encoding="utf-8")).get("smoke_test"):
                    smoke.append(f.name)
                    continue
            except json.JSONDecodeError:
                sys.exit(f"REFUSED: {f.name} is not valid JSON; nothing copied")
        if f.suffix in {".json", ".csv", ".md"}:
            metrics.append(f)
    if smoke:
        sys.exit(f"REFUSED: this folder contains smoke-test records ({', '.join(smoke)}); nothing copied. "
                 "Only real Colab outputs may enter the repository.")
    print("metrics    :", copy(metrics, ROOT / "results" / "metrics"))
    print("figures    :", copy(sorted((src / "figures").glob("*.png")), ROOT / "results" / "figures"))
    print("predictions:", copy(sorted((src / "predictions").glob("*.csv")), ROOT / "results" / "predictions"))
    print("weights    :", copy(sorted((src / "checkpoints").glob("*_final.pt")), ROOT / "models"))
    if a.notebooks:
        good = [nb for nb in sorted(a.notebooks.glob("*.ipynb")) if executed_real(nb)]
        print("notebooks  :", copy(good, ROOT / "notebooks"))
    if a.packages:
        n = 0
        for nb in sorted(a.packages.glob("*/MODEL_TRAINING_NOTEBOOK.ipynb")):
            dest = ROOT / "Team_Model_Packages" / nb.parent.name
            if not dest.is_dir():
                print(f"SKIPPED (unknown package folder): {nb.parent.name}")
            elif executed_real(nb):
                shutil.copy2(nb, dest / nb.name)
                n += 1
        print("package notebooks:", n)
    print("next: python scripts/verify_results.py")


def executed_real(nb: Path) -> bool:
    """Only executed, non-smoke notebooks may replace the repository copies."""
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    label = f"{nb.parent.name}/{nb.name}"
    if "SMOKE TEST" in json.dumps([c.get("outputs", []) for c in cells]):
        print(f"SKIPPED (smoke-test run): {label}")
        return False
    if not any(c.get("outputs") for c in cells if c["cell_type"] == "code"):
        print(f"SKIPPED (no outputs, not executed): {label}")
        return False
    return True


if __name__ == "__main__":
    main()
