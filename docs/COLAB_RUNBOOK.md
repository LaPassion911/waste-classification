# Colab runbook: how to produce the real results

All training runs on **Google Colab (T4 GPU)**. The laptop is used for editing, notebook 08 (comparison),
notebook 09 (quantisation, CPU) and the bonus apps. Nothing in this repository contains results until
these steps have been done; nothing may be reported before that.

## 0. One-time upload to Google Drive (the person whose Drive is used)

| Upload | To |
|---|---|
| this project folder, **without** `.venv/`, `data/raw/`, `data/processed/`, `outputs/` | `MyDrive/AI_Project/` |
| `data/raw/garbage-classification-v2.zip` (1,147,864,104 bytes) | `MyDrive/AI_Project_data/garbage-classification-v2.zip` |

A clean copy for the upload (leaves out the 2 GB `.venv`, the images and weights) can be made with:

```powershell
robocopy "$env:USERPROFILE\Desktop\AI_Project" "$env:USERPROFILE\Desktop\AI_Project_upload\AI_Project" /E /XD .venv raw processed outputs __pycache__ .pytest_cache .ipynb_checkpoints /XF *.pt *.onnx
```

Then drag `Desktop\AI_Project_upload\AI_Project` into *My Drive* in the browser.

`MyDrive/AI_Project_outputs/` is created automatically. Every result is written there, so a disconnect
loses at most one epoch. Free Google Drive space needed: about 6–8 GB at peak (VGG16 resume checkpoints
are ≈1.6 GB and are deleted automatically when its stage finishes).

> If each owner runs their notebook in **their own** Google account (recommended: it spreads the free
> GPU quota and gives each member their own run as contribution evidence), the simplest set-up is
> **shared folders**: the Drive owner shares `AI_Project`, `AI_Project_data` and `AI_Project_outputs`
> with the member as *Editor*; the member opens *Shared with me*, right-clicks each folder → *Organize →
> Add shortcut* → *My Drive*. The shortcuts appear as `MyDrive/AI_Project`, … inside Colab, so no path
> changes are needed and all results land in the same outputs folder. (Alternative: each owner does step 0
> in their own Drive; then notebook 01's `preprocessing_decision.json` must be copied into their uploaded
> project folder at `results/metrics/`, see step 3.)

## 1. Check the runtime (once): `notebooks/00_colab_setup.ipynb`

Open it from Drive → *Open with Google Colaboratory* → *Runtime → Change runtime type → T4 GPU* →
*Runtime → Run all*. Accept the Google Drive permission pop-up. The setup cell prints its log only when it
finishes; the first time (unzip + building the image cache) that takes a few minutes, later runs are faster. Expected: `nvidia-smi` shows a Tesla T4; the setup prints
`OK: dataset ready, every split path has its cached image`; all six timm names print `OK`; split sizes
8581 / 1839 / 1839. The first run builds `MyDrive/AI_Project_data/cache_256.zip` (later notebooks reuse it).

## 2. Run the notebooks (each: T4 runtime → *Run all*)

| Order | Notebook | Owner (runs it, then writes its discussion cell) | What it saves to `AI_Project_outputs/` |
|---|---|---|---|
| 1 | `01_data_eda_preprocessing_baselines.ipynb` | Nour (EDA), Areej (CLAHE), Youssef Amr (MLP), Youssef Farag (CNN) | `metrics/preprocessing_decision.json`, `metrics/mlp.json`, `metrics/custom_cnn.json`, EDA figures, `checkpoints/mlp_final.pt`, `checkpoints/custom_cnn_final.pt` |
| 2 | `Team_Model_Packages/Ali_ResNet50/MODEL_TRAINING_NOTEBOOK.ipynb` | Ali | `metrics/resnet50.json`, figures, predictions, `checkpoints/resnet50_final.pt` |
| 2 | `Team_Model_Packages/Nour_DenseNet121/MODEL_TRAINING_NOTEBOOK.ipynb` | Nour | same pattern (`densenet121`) |
| 2 | `Team_Model_Packages/Yehia_ConvNeXt_Tiny/MODEL_TRAINING_NOTEBOOK.ipynb` | Yehia | same pattern (`convnext_tiny`) |
| 2 | `Team_Model_Packages/Youssef_Farag_EfficientNetB0/MODEL_TRAINING_NOTEBOOK.ipynb` | Youssef Farag | same pattern (`efficientnetb0`) |
| 2 | `Team_Model_Packages/Youssef_Amr_VGG16/MODEL_TRAINING_NOTEBOOK.ipynb` | Youssef Amr | same pattern (`vgg16`) |
| 2 | `Team_Model_Packages/Areej_MobileNetV2/MODEL_TRAINING_NOTEBOOK.ipynb` | Areej | same pattern (`mobilenetv2`) |
| 3 | `08_model_comparison.ipynb` | Ali (integration) | run **locally** after step 4 (reads `results/metrics/`) |
| 4 | `09_bonus_onnx_quantization.ipynb` | Yehia | run **locally** on the laptop CPU after notebook 08 |

The six package notebooks are the **official** model notebooks (owners updated 2026-12-12, `docs/DECISIONS.md`
D22–D23).

The six model notebooks are independent of each other and can run at the same time (different runtimes or
different accounts). Each must be run with *Run all* from top to bottom so the saved `.ipynb` shows every
output in order. **After a disconnect:** reconnect and *Run all* again. Finished tuning trials and stages
are loaded, unfinished ones (tuning trials included) continue from their last finished epoch, and saved
test predictions are reused, so the test set is never evaluated twice.

**Free Colab GPU time is limited per account and per day** (on 2026-12-11 the account used for notebook 01
was refused a GPU after roughly 3–4 hours of use). Plan about one model per account per day, and never
accept "Connect without GPU" for a training notebook.

If a model runs out of GPU memory (unlikely with the configured batch sizes), lower its `batch_size` in
`configs/config.yaml`, record the change in `docs/DECISIONS.md`, delete that model's
`checkpoints/<model>/` folder and run again.

## 3. After notebook 01

Copy `MyDrive/AI_Project_outputs/metrics/preprocessing_decision.json` to the repository's
`results/metrics/` (and to `MyDrive/AI_Project/results/metrics/` in every Drive used for the six package notebooks).
The model notebooks read it from the outputs folder, or from `results/metrics/` if it is not there.

## 4. Bring the results back to the repository (laptop)

1. In Google Drive, download `AI_Project_outputs` (right-click → Download; Drive zips it), the executed
   notebook 01 from `MyDrive/AI_Project/notebooks/` and the executed package notebooks from
   `MyDrive/AI_Project/Team_Model_Packages/`. Unzip, e.g. to `Downloads\AI_Project_outputs`,
   `Downloads\notebooks` and `Downloads\Team_Model_Packages`.
   With several accounts, merge everyone's `AI_Project_outputs` folders (file names never clash).
2. Copy them into the repository (results → `results/`, weights → `models/`, executed notebooks → their
   place in the repository):

```powershell
.\.venv\Scripts\python.exe scripts\collect_results.py --outputs "$env:USERPROFILE\Downloads\AI_Project_outputs" --notebooks "$env:USERPROFILE\Downloads\notebooks" --packages "$env:USERPROFILE\Downloads\Team_Model_Packages"
```

3. Run notebook 08 locally (Jupyter in the `.venv`), *Run all*. It writes `results/metrics/comparison.csv`,
   `best_model.json` and the comparison figures.
4. Run notebook 09 locally (CPU), *Run all*. It needs `models/<best>_final.pt` and writes
   `results/metrics/bonus_quantization.json` and `models/<best>_int8.onnx`.
5. Update the README results section from the files, then audit everything:

```powershell
.\.venv\Scripts\python.exe scripts\update_readme_results.py
```

```powershell
.\.venv\Scripts\python.exe scripts\verify_results.py
```

`verify_results.py` must end with `0 problem(s)` before any number is presented.

6. Owners write their discussion cells (section 12 of their package notebook, section 11 of 01, section 6 of 08) using
   only the printed numbers, then save the notebook (do not re-run it).
7. Upload the `models/*_final.pt` files to a shared Google Drive folder, set it to *Anyone with the link
   can view*, and put the link in `models/README.md` and the README (section "Saved models").

## 5. What to check in every executed notebook (owner's checklist)

- The setup cell shows `"gpu": "Tesla T4"` (or the GPU used) and no `SMOKE TEST` banner.
- Split table: 8581 / 1839 / 1839.
- Both tuning tables, both training tables and the curves are visible.
- The test classification report has `support` summing to 1839.
- The confusion matrix, per-class F1, efficiency table, error-analysis tables and Grad-CAM figure (green and red titles) are visible.
- `record saved: …/metrics/<model>.json` is printed.
