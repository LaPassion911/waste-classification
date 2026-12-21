# ♻️ Waste & Recycling Image Classification: 6 pretrained CNNs vs 2 baselines

**Course:** Basic of AI Skills: Computer Vision and NLP Team Projects (2026) · **Track:** Computer Vision,
idea #6 *Waste and Recycling Classification* · **Team of 6** → 6 pretrained models + MLP and custom-CNN baselines.

Automatic sorting needs to know what a piece of waste is made of. We classify photos of single waste items
into **10 classes** and compare six ImageNet-pretrained CNNs, each trained with **feature extraction and then
fine-tuning**, against two networks trained from scratch, on one fixed split with one seed and an equal
budget. We report accuracy, precision, recall, F1, confusion matrices, parameters, size, training and
inference time, error analysis and Grad-CAM explanations. Bonus: ONNX/INT8 quantisation, FastAPI backend,
Gradio front end and a real-time webcam client.

> **Status (2026-12-15):** all eight models were trained on Google Colab (Tesla T4). The comparison and the
> ONNX/INT8 bonus were run on a laptop CPU. How to reproduce the runs: [`docs/COLAB_RUNBOOK.md`](docs/COLAB_RUNBOOK.md).

## Contents
[Dataset](#dataset) · [Models](#models) · [Method](#method) · [Results](#results) · [Setup](#setup) ·
[Running the notebooks](#running-the-notebooks) · [API and apps](#bonus-api-front-end-webcam-quantisation) ·
[Saved models](#saved-models) · [Repository layout](#repository-layout) · [Team](#team)

## Dataset

| | |
|---|---|
| Source | **Garbage Dataset (GD) v12**, Kaggle [`sumn2u/garbage-classification-v2`](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2); paper: Kunwar et al., *The Garbage Dataset (GD): A Multi-Class Image Benchmark for Automated Waste Segregation*, arXiv:2602.10500 |
| Licence | MIT (as listed on Kaggle) |
| **Variant (team decision)** | the `original/` folder only: **12,259 images**. The zip's `standardized_256/` and `standardized_384/` folders are copies of the same photos and are not used (leakage). Kaggle's page says 13,348 images; the download contains 12,259 (verified file by file). |
| **Classes (team decision)** | all 10: battery 756, biological 699, cardboard 1,411, clothes 1,892, glass 1,736, metal 930, paper 1,336, plastic 1,597, shoes 1,449, trash 453 (imbalance ≈4.2×) |
| Split | stratified 70/15/15, seed 42, exact duplicates removed by MD5 (none found): **train 8,581 / validation 1,839 / test 1,839**. Files: `data/splits/*.csv` (final, SHA-256 in `SHA256SUMS.txt`) |

Details and download instructions: [`data/README.md`](data/README.md). EDA (class distribution, samples,
image sizes): notebook 01.

## Models

| Model (team decision) | timm weights (ImageNet-1k) | Official notebook (in the owner's package) | Owner |
|---|---|---|---|
| ResNet50 | `resnet50.tv_in1k` | [Ali_ResNet50](Team_Model_Packages/Ali_ResNet50/MODEL_TRAINING_NOTEBOOK.ipynb) | Ali |
| DenseNet121 | `densenet121.tv_in1k` | [Nour_DenseNet121](Team_Model_Packages/Nour_DenseNet121/MODEL_TRAINING_NOTEBOOK.ipynb) | Nour |
| ConvNeXt-Tiny | `convnext_tiny.fb_in1k` | [Yehia_ConvNeXt_Tiny](Team_Model_Packages/Yehia_ConvNeXt_Tiny/MODEL_TRAINING_NOTEBOOK.ipynb) | Yehia |
| EfficientNetB0 | `efficientnet_b0.ra_in1k` | [Youssef_Farag_EfficientNetB0](Team_Model_Packages/Youssef_Farag_EfficientNetB0/MODEL_TRAINING_NOTEBOOK.ipynb) | Youssef Farag |
| VGG16 | `vgg16.tv_in1k` | [Youssef_Amr_VGG16](Team_Model_Packages/Youssef_Amr_VGG16/MODEL_TRAINING_NOTEBOOK.ipynb) | Youssef Amr |
| MobileNetV2 | `mobilenetv2_100.ra_in1k` | [Areej_MobileNetV2](Team_Model_Packages/Areej_MobileNetV2/MODEL_TRAINING_NOTEBOOK.ipynb) | Areej |
| MLP baseline (from scratch, 64×64 input) | — | [01 §8](notebooks/01_data_eda_preprocessing_baselines.ipynb) | Youssef Amr |
| Custom CNN baseline (from scratch) | — | [01 §9](notebooks/01_data_eda_preprocessing_baselines.ipynb) | Youssef Farag |

Each member's folder in `Team_Model_Packages/` holds the official, executed notebook of their model. All six
notebooks share one template, so every model is trained and evaluated the same way (`docs/DECISIONS.md` D23).

InceptionV3 and Xception (the other two models in the instructor's pool) are not used. Framework: **PyTorch + timm**.

## Method

**Preprocessing (identical for all 8 models).** OpenCV decode + BGR→RGB → OpenCV resize, shorter side 256
(`INTER_AREA`) → **CLAHE** on the LAB lightness channel *if* the validation ablation in notebook 01 enables it
→ train: random resized crop 224, horizontal flip, ±15° rotation, colour jitter / val+test: resize 224×224
→ ImageNet normalisation. Augmentation is applied to the training split only.

**OpenCV technique.** CLAHE (contrast-limited adaptive histogram equalisation), shown before/after with
lightness histograms in notebook 01 §6, and **measured** rather than assumed: MobileNetV2 feature extraction
with vs without CLAHE on the validation set; it is used only if it gains ≥ 0.5 macro-F1 points. **Result:** CLAHE
lowered validation macro-F1 from 0.7377 to 0.7019, so it is **off** for all eight models.

**Transfer learning (every pretrained model).**
1. *Feature extraction:* ImageNet weights, new 10-class classifier, backbone and BatchNorm statistics frozen,
   5 epochs, AdamW.
2. *Fine-tuning:* from the best stage-1 checkpoint, all layers unfrozen, 10 epochs, AdamW + cosine decay.

**Hyperparameter tuning (validation only, same grid for all).** Stage-1 lr ∈ {3e-4, 1e-3, 3e-3}, stage-2
lr ∈ {3e-5, 1e-4, 3e-4}, baselines lr ∈ {3e-4, 1e-3, 3e-3}; 2-epoch trials (3 for baselines).

**Fair-comparison rules.** Same split files, seed 42, preprocessing, epoch cap (5 + 10 for pretrained,
15 for baselines), early stopping (patience 3 on validation macro-F1), class-weighted cross-entropy,
mixed precision, metric code and timing method, one GPU type (Colab T4). Only batch sizes differ (GPU memory).
Checkpoints, the final stage and the deployment model are chosen on **validation** macro-F1; the **test set is
evaluated once**. All choices and their reasons: [`docs/DECISIONS.md`](docs/DECISIONS.md).

**Metrics.** Accuracy; macro and weighted precision, recall and F1 (**macro-F1 is the primary metric**
because of the class imbalance); per-class report; confusion matrix; parameters; size of the saved fp32
weights; training time per stage; inference latency (GPU batch 1, GPU batch 64 throughput, CPU batch 1).

**Explainability.** Grad-CAM on the most confident correct and incorrect test predictions of every model.

## Results

<!-- RESULTS:START -->
All numbers below are read from `results/metrics/` (test split, 1,839 images; each model's final stage chosen on validation). Timing hardware: GPU = Tesla T4; CPU = the Colab runtime CPU, batch 1.

| #   | Model          | Type       | Final stage   | Accuracy   | Macro P   | Macro R   | Macro F1   | Weighted F1   | Params (M)   | Size (MB)   | Train time (min)   | GPU ms/img   | CPU ms/img   |
|:----|:---------------|:-----------|:--------------|:-----------|:----------|:----------|:-----------|:--------------|:-------------|:------------|:-------------------|:-------------|:-------------|
| 1   | ConvNeXt-Tiny  | pretrained | fine_tuning   | 0.9603     | 0.9570    | 0.9557    | 0.9563     | 0.9603        | 27.83        | 106.2       | 19.9               | 17.28        | 137.9        |
| 2   | DenseNet121    | pretrained | fine_tuning   | 0.9603     | 0.9540    | 0.9547    | 0.9543     | 0.9603        | 6.96         | 27.2        | 25.1               | 21.29        | 144.6        |
| 3   | EfficientNetB0 | pretrained | fine_tuning   | 0.9521     | 0.9423    | 0.9428    | 0.9423     | 0.9523        | 4.02         | 15.6        | 24.1               | 16.67        | 61.3         |
| 4   | ResNet50       | pretrained | fine_tuning   | 0.9467     | 0.9396    | 0.9430    | 0.9411     | 0.9467        | 23.53        | 90.1        | 25.1               | 11.80        | 156.8        |
| 5   | MobileNetV2    | pretrained | fine_tuning   | 0.9331     | 0.9237    | 0.9270    | 0.9251     | 0.9330        | 2.24         | 8.8         | 24.2               | 12.23        | 28.5         |
| 6   | VGG16          | pretrained | fine_tuning   | 0.9146     | 0.9043    | 0.9083    | 0.9057     | 0.9147        | 134.30       | 512.3       | 20.2               | 11.98        | 719.8        |
| 7   | Custom CNN     | baseline   | from_scratch  | 0.6678     | 0.6555    | 0.6787    | 0.6617     | 0.6673        | 1.18         | 4.5         | 24.3               | 2.02         | 91.5         |
| 8   | MLP            | baseline   | from_scratch  | 0.4867     | 0.4609    | 0.4829    | 0.4545     | 0.4866        | 6.43         | 24.5        | 8.2                | 0.53         | 1.5          |

**Deployment model** (highest *validation* macro-F1): **ConvNeXt-Tiny**, test macro-F1 0.9563.

**Quantisation bonus** (convnext_tiny, CPU: Intel64 Family 6 Model 78 Stepping 3, GenuineIntel, 2 threads):

|              |   size_MB |   cpu_ms_b1_mean |   test_accuracy |   test_macro_f1 |   agree_with_pytorch |
|:-------------|----------:|-----------------:|----------------:|----------------:|---------------------:|
| pytorch_fp32 |  106.224  |         132.214  |          0.9614 |          0.958  |               1      |
| onnx_fp32    |  106.229  |         106.368  |          0.9614 |          0.958  |               1      |
| onnx_int8    |   27.2032 |          82.5087 |          0.9516 |          0.9463 |               0.9734 |

![Test macro-F1 and accuracy](results/figures/comparison_metrics.png)
![Accuracy vs speed vs size](results/figures/comparison_tradeoff.png)
![Feature extraction vs fine-tuning](results/figures/comparison_fe_vs_ft.png)
![F1 per class](results/figures/comparison_per_class_f1.png)
![Confusion matrices](results/figures/comparison_confusion_matrices.png)
![Validation curves](results/figures/comparison_val_curves.png)

**Grad-CAM examples** (correct = green titles, incorrect = red titles):

![convnext_tiny_gradcam](results/figures/convnext_tiny_gradcam.png)
![densenet121_gradcam](results/figures/densenet121_gradcam.png)
![efficientnetb0_gradcam](results/figures/efficientnetb0_gradcam.png)
![mobilenetv2_gradcam](results/figures/mobilenetv2_gradcam.png)
![resnet50_gradcam](results/figures/resnet50_gradcam.png)
![vgg16_gradcam](results/figures/vgg16_gradcam.png)
<!-- RESULTS:END -->

The full discussion (best model and why, accuracy / size / speed trade-offs, error analysis) is in
[notebook 08](notebooks/08_model_comparison.ipynb); the error analysis of each model is in section 9 of its notebook.

## Setup

### Local (Windows, Python 3.12): editing, tests, notebooks 08/09, bonus apps

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests -q
```

If PowerShell blocks `Activate.ps1`, call the interpreter directly (`.\.venv\Scripts\python.exe …`) instead
of changing the execution policy. The dataset zip goes to `data/raw/` ([`data/README.md`](data/README.md)).

### Google Colab (all training)

Upload the project folder to `MyDrive/AI_Project/` and the Kaggle zip to
`MyDrive/AI_Project_data/garbage-classification-v2.zip`, then open a notebook from Drive with Colab on a
**T4 GPU** and *Run all*. The first cell of every notebook mounts Drive, copies the code, installs
`environment/requirements-colab.txt` (Colab's own torch is kept) and prepares the data. Results are written
to `MyDrive/AI_Project_outputs/`. Step-by-step: [`docs/COLAB_RUNBOOK.md`](docs/COLAB_RUNBOOK.md).

## Running the notebooks

| Order | Notebook | Where | Purpose |
|---|---|---|---|
| 0 | `00_colab_setup` | Colab | runtime check (GPU, data, model names) |
| 1 | `01_data_eda_preprocessing_baselines` | Colab | EDA, preprocessing, OpenCV/CLAHE decision, MLP + CNN baselines |
| 2 | `Team_Model_Packages/<Member_Model>/MODEL_TRAINING_NOTEBOOK` (×6) | Colab | one per model: tuning, feature extraction, fine-tuning, test, efficiency, error analysis, Grad-CAM |
| 3 | `08_model_comparison` | laptop or Colab | comparison table, graphs, best model, trade-offs |
| 4 | `09_bonus_onnx_quantization` | laptop CPU | ONNX + INT8: size / speed / accuracy change |

Notebooks resume after a Colab disconnect (*Run all* again). For a quick CPU check of the code without
training, set `WASTE_SMOKE=1`: tiny subset, random weights, outputs flagged as smoke tests and never
accepted as results. After the Colab runs: `scripts/collect_results.py` → notebook 08 → notebook 09 →
`scripts/update_readme_results.py` → `scripts/verify_results.py`.

## Bonus: API, front end, webcam, quantisation

All bonus apps run on the laptop with the trained weights in `models/` ([Saved models](#saved-models)).

**FastAPI backend** ([`api/`](api/README.md)): loads every model in `models/` once at startup.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> (Swagger UI). Endpoints: `GET /health`, `GET /models`,
`POST /predict` (multipart `file` + optional `model` query parameter) → top-3 classes with confidences.
Invalid input gets a clear error: 415 wrong file type, 413 over 10 MB, 400 empty/undecodable/too small, 422 unknown model.

**Gradio front end** (calls the API; start the API first):

```powershell
.\.venv\Scripts\python.exe app\gradio_app.py
```

**Real-time webcam client** (OpenCV, loads the model directly; uses the INT8 ONNX model if present; full screen; `Esc` or `q` quits, `f` switches full screen, `s` saves a screenshot):

```powershell
.\.venv\Scripts\python.exe app\webcam_client.py
```

**Quantisation / ONNX:** notebook 09 exports the deployment model to ONNX, quantises it to INT8 (static,
calibrated on training images, settings chosen on validation) and reports size, CPU latency and test accuracy for PyTorch fp32 / ONNX fp32 / ONNX INT8.

The webcam client classifies only the item you hold: a **ready-made Google MediaPipe model (not trained by us)** marks hair,
face, skin and clothes, and the object that touches the hand is found (`app/held_item.py`) and marked with a box and its label; the
classifier scores the cut-out and the box crop and averages the two. Only the user is followed: the largest face is the user and only
that person's hand counts, so people moving behind are ignored. The class itself always comes
from our own model. Start with the hands down, then hold up one item; `Space` repeats the start,
`f`/`F11` switches full screen, `d` shows the details. Install the extra
packages once (details in `environment/requirements-bonus.txt`):

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps mediapipe==1.4.0 absl-py==2.5.1 sounddevice==0.5.6
```

Without MediaPipe the client falls back to `--method colour` (OpenCV only, `app/item_finder.py`, with the YuNet face detector,
MIT licence, from [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)).
All processing is local. The classifier always picks one of its 10 classes, so other objects still get a waste label
or "not sure".

## Saved models

Weights are not stored in git (size). After training, `<model>_final.pt` (fp32 `state_dict`, timm
architecture + pinned tag from `configs/config.yaml`) for all 8 models will be shared here:
**Download: [GitHub Release `v1.0-weights`](https://github.com/LaPassion911/waste-classification/releases/tag/v1.0-weights)**. Put the files in `models/` to use the apps
(the webcam client only needs `convnext_tiny_int8.onnx`, 27 MB).
See [`models/README.md`](models/README.md).

## Repository layout

```text
├── api/            FastAPI backend (bonus): app.py, schemas.py
├── app/            Gradio front end, real-time webcam client (bonus)
├── configs/        config.yaml: the single source of settings (seed, classes, models, budget, grid)
├── data/           README (source, licence, download), splits/ (final CSVs + SHA-256); raw/ is git-ignored
├── docs/           DECISIONS (choices and reasons), COLAB_RUNBOOK (how to reproduce the runs)
├── models/         trained weights (git-ignored; download link in models/README.md)
├── notebooks/      00 setup · 01 data + baselines · 08 comparison · 09 quantisation
├── Team_Model_Packages/  one folder per member: the official, executed model notebook
├── results/        metrics JSON/CSV, figures, test predictions copied back from Colab (the evidence)
├── scripts/        Colab setup, data preparation, collect / verify results, README update
├── src/waste_cls/  shared code: data, models, train, evaluate, explain (Grad-CAM), plots, inference
├── tests/          pytest: split integrity, data, models, training/resume, metrics, API
└── requirements/   the instructor's original brief (PDF)
```


## Team

| No. | Full Name | Student ID | GitHub |
|---|---|---|---|
| 1 | علي محمد باكري محمد | 931260056 | [@LaPassion911](https://github.com/LaPassion911) |
| 2 | نورالدين مصطفى عبدالفتاح عبدالغني | 931240393 | [@NourEldeenMostafa](https://github.com/NourEldeenMostafa) |
| 3 | يوسف محمد فرج عبدالعظيم | 931240433 | [@youssefmohamd](https://github.com/youssefmohamd) |
| 4 | يوسف عمرو مصطفى السيد | 931240427 | [@YoussefAmr05](https://github.com/YoussefAmr05) |
| 5 | يحيى محمد ممدوح محمد | 931240407 | [@yahiakhatab9-cpu](https://github.com/yahiakhatab9-cpu) |
| 6 | أريج سالم سعد | 931260145 | [@areejsalem249-wq](https://github.com/areejsalem249-wq) |

### Roles (initial allocation of work, not a statement about skills)

| Member | Responsibility |
|---|---|
| Ali (علي محمد باكري محمد) | Team Leader, Integration, ResNet50 |
| Nour (نورالدين مصطفى عبدالفتاح عبدالغني) | Dataset Preparation and Augmentation, DenseNet121 |
| Yehia (يحيى محمد ممدوح محمد) | Training Pipeline and Reproducibility, ConvNeXt-Tiny |
| Youssef Amr (يوسف عمرو مصطفى السيد) | VGG16, MLP Baseline |
| Youssef Farag (يوسف محمد فرج عبدالعظيم) | EfficientNetB0, Custom CNN Baseline |
| Areej (أريج سالم سعد) | MobileNetV2, Grad-CAM, OpenCV Technique |

Model ownership was updated by the team on 2026-12-12 (`docs/DECISIONS.md` D22); the other responsibilities are unchanged.

Each pretrained-model owner does both feature extraction and fine-tuning of that model. Every member
contributes through their own commits.

### Contributing

Work on a branch, commit your own work under your own name with a clear message (e.g. "Add DenseNet121
fine-tuning results"), open a pull request, and let one teammate review it. Never commit `kaggle.json`,
tokens, `data/raw/` or weight files (`.gitignore` blocks them).

## Acknowledgements

Dataset: Kunwar et al. (Garbage Dataset, MIT). Pretrained weights: timm / torchvision (ImageNet-1k).
Grad-CAM: `pytorch-grad-cam`. Webcam helpers: OpenCV YuNet face detector and the Google MediaPipe selfie
segmenter (ready-made, not trained by the team). Training ran on Google Colab.
