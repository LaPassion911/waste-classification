# Notebooks

| Notebook | Content | Runs on |
|---|---|---|
| `00_colab_setup.ipynb` | runtime check: GPU, Drive, packages, data cache, timm names | Colab |
| `01_data_eda_preprocessing_baselines.ipynb` | **shared notebook**: dataset, split integrity, EDA, preprocessing, augmentation, OpenCV CLAHE + ablation, MLP and custom-CNN baselines | Colab T4 |
| `08_model_comparison.ipynb` | comparison of all 8 models, graphs, best model, trade-offs | laptop or Colab |
| `09_bonus_onnx_quantization.ipynb` | ONNX export + INT8 quantisation: size / speed / accuracy | laptop CPU |

## The six model notebooks: moved to the team packages

Since 2026-12-12 the **official** model notebooks are
`Team_Model_Packages/<Member_Model>/MODEL_TRAINING_NOTEBOOK.ipynb` (one per member, `docs/DECISIONS.md`
D22–D23):

| Model | Official notebook |
|---|---|
| ResNet50 | `Team_Model_Packages/Ali_ResNet50/MODEL_TRAINING_NOTEBOOK.ipynb` |
| DenseNet121 | `Team_Model_Packages/Nour_DenseNet121/MODEL_TRAINING_NOTEBOOK.ipynb` |
| ConvNeXt-Tiny | `Team_Model_Packages/Yehia_ConvNeXt_Tiny/MODEL_TRAINING_NOTEBOOK.ipynb` |
| EfficientNetB0 | `Team_Model_Packages/Youssef_Farag_EfficientNetB0/MODEL_TRAINING_NOTEBOOK.ipynb` |
| VGG16 | `Team_Model_Packages/Youssef_Amr_VGG16/MODEL_TRAINING_NOTEBOOK.ipynb` |
| MobileNetV2 | `Team_Model_Packages/Areej_MobileNetV2/MODEL_TRAINING_NOTEBOOK.ipynb` |

Run order and details: `docs/COLAB_RUNBOOK.md`.
