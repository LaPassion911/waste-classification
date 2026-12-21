# Results (evidence)

This folder holds the **outputs of the real runs**, copied from Colab's `AI_Project_outputs/` by
`scripts/collect_results.py`. It is empty until the runs are done. Nothing here is written by hand.

| Folder | Content | Written by |
|---|---|---|
| `metrics/<model>.json` | full record per model: config, tuning trials, both stages' histories and times, test metrics (both stages), confusion matrices, benchmark, Grad-CAM table, hardware | notebooks 01–07 |
| `metrics/preprocessing_decision.json` | CLAHE ablation result and decision | notebook 01 |
| `metrics/comparison.csv`, `comparison.md`, `best_model.json` | master comparison table, deployment choice | notebook 08 |
| `metrics/bonus_quantization.json` | size / CPU speed / accuracy of PyTorch fp32, ONNX fp32, ONNX INT8 | notebook 09 |
| `metrics/bonus_webcam_<model>.json` | measured webcam FPS and model latency | `app/webcam_client.py` |
| `figures/*.png` | EDA, CLAHE, training curves, confusion matrices, per-class F1, Grad-CAM, comparison graphs | notebooks |
| `predictions/<model>_<stage>_test.csv` | every test prediction with class probabilities (lets anyone recompute the metrics) | notebooks 01–07 |

Check everything with `python scripts/verify_results.py`.
