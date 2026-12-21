# Data — AI Project (CV #6 Waste & Recycling Classification)

The original `Ai Project` folder contained **no dataset**. The brief names the source as **"TrashNet / Garbage Classification, Kaggle"** and lets teams on the same idea differ by "dataset variant, class subset, or model set".

## Recommended dataset: **Garbage Dataset (GD)**, Kaggle `sumn2u/garbage-classification-v2`
*Status: **chosen by the user (2026-12-09)** and **downloaded + verified** (see the Status section below).*

| | Garbage Dataset (GD), recommended | TrashNet (fallback) |
|---|---|---|
| Source | https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2 (Suman Kunwar + 1 collaborator). Paper: *The Garbage Dataset (GD): A Multi-Class Image Benchmark for Automated Waste Segregation* (arXiv:2602.10500) | https://github.com/garythung/trashnet |
| Version / size | **Version 12, 1.17 GB** (Kaggle) | ≈ 2,527 images |
| Images / classes | **12,259 images per variant, 10 classes** (Kaggle's page says 13,348; the download has 12,259) | 6 classes |
| Licence | **MIT** (as shown on the Kaggle page). *Correction:* earlier preparation notes said CC BY 4.0. The Kaggle listing is the actual download source, so treat MIT as the licence of the downloaded files and cite the paper | MIT |
| Account needed | Yes: a free Kaggle account (log in through the browser, or an API token for `kagglehub`) | No |

### Verified class counts (Kaggle page, `original/` folder)
| Class | Images | | Class | Images |
|---|---:|---|---|---:|
| clothes | 1,892 | | paper | 1,336 |
| glass | 1,736 | | battery | 756 |
| plastic | 1,597 | | biological | 699 |
| shoes | 1,449 | | metal | 930 |
| cardboard | 1,411 | | **trash** | **453** |

**Imbalance:** largest / smallest = 1,892 / 453 ≈ **4.2×**. Kaggle calls the dataset "balanced", but it is not. Use stratified splits and report macro metrics; consider class weights.

### ⚠ Folder layout: three copies of every image
The download contains `original/` (various sizes), `standardized_256/` and `standardized_384/` (36,777 files = 3 × 12,259 images). **Use exactly one variant.** Scanning everything would triple-count images and put copies of the same photo in train and test (leakage). `scripts/make_splits.py` reads only `VARIANT = "original"` by default (change it once and document why). It also removes byte-identical duplicates before splitting, and writes `data/splits/split_report.txt`. Tested on a mock of this layout on 2026-12-09.

### Distinctiveness
Up to 5 teams may take this idea (brief). The dataset has about 34k Kaggle downloads, so other teams may use it too. The team's **model set** (6 of 8) and documented choices (variant, image size, augmentation, OpenCV step) make the work its own.

## Required by the brief
- Documented **train / validation / test split**, the same for all 8 models (6 pretrained + MLP + custom CNN), with the test set used only once at the end.
- Short EDA: class distribution + sample images.
- The dataset variant / class subset must be **recorded in the repo README**.

## How to obtain (after the team confirms and approves the download)
```powershell
.\.venv\Scripts\Activate.ps1
python scripts\download_data.py      # kagglehub -> data\raw\garbage-classification-v2\ (needs Kaggle login / token)
python scripts\make_splits.py        # one variant, de-duplicated, stratified 70/15/15, seed 42 -> data\splits\
```
Kaggle credentials go in `%USERPROFILE%\.kaggle\kaggle.json`. **Never commit them** (git-ignored). On Google Colab, use the same scripts.

**Status (2026-12-10):** ✅ **Downloaded and verified.**
- `data/raw/garbage-classification-v2.zip`: the full Kaggle download (1,147,864,104 bytes, SHA-256 `af6999d71c5bdf64e19030fe4d8a40086d36b2c3abda5d0fc93fc5069967efaf`). It holds all three variants (36,777 files). Keep it; it's git-ignored.
- `data/raw/garbage-classification-v2/original/<class>/`: **only the `original/` variant was unpacked** (the user chose it). 12,259 files; every one was checked against the zip (size + CRC32), with 0 errors.
- Class counts (match the table above): clothes 1892, glass 1736, plastic 1597, shoes 1449, cardboard 1411, paper 1336, metal 930, battery 756, biological 699, trash 453.
- The download ran in the user's browser, so `scripts/download_data.py` is **not needed now**. It stays as the documented way to reproduce the download on another machine.
- ✅ Split generated 2026-12-10 → `data/splits/` (train 8,581 / val 1,839 / test 1,839; stratified, seed 42; 0 duplicate files found; `split_report.txt`). It is committed; don't regenerate it.
- Colab: put a copy of the zip at `MyDrive/AI_Project_data/garbage-classification-v2.zip`; `scripts/colab_prepare_data.py` unpacks `original/` to the runtime and checks every split path.
