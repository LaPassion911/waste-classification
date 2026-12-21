# Saved models

Weight files are **not** committed (size; `.gitignore`). The brief allows "saved model(s) or a download link".

**Download: [GitHub Release `v1.0-weights`](https://github.com/LaPassion911/waste-classification/releases/tag/v1.0-weights)** (10 files, 923 MB in total). Download the files you
need and put them in this `models/` folder.

Expected files (written by the notebooks to `AI_Project_outputs/checkpoints/` on Colab and copied here by
`scripts/collect_results.py`):

| File | Produced by | Content |
|---|---|---|
| `resnet50_final.pt`, `densenet121_final.pt`, `mobilenetv2_final.pt`, `efficientnetb0_final.pt`, `convnext_tiny_final.pt`, `vgg16_final.pt` | the package notebooks `Team_Model_Packages/*/MODEL_TRAINING_NOTEBOOK.ipynb` | fp32 `state_dict` of the final stage (chosen on validation) |
| `mlp_final.pt`, `custom_cnn_final.pt` | notebook 01 | fp32 `state_dict` |
| `<best>_fp32.onnx`, `<best>_int8.onnx` | notebook 09 | ONNX export and static INT8 quantisation of the deployment model |

Loading a model in Python (architecture from `configs/config.yaml`):

```python
from waste_cls.config import load_config
from waste_cls.models import build_pretrained, load_weights
cfg = load_config()
model = load_weights(build_pretrained(cfg, "resnet50", pretrained=False), "models/resnet50_final.pt").eval()
```

The API, the Gradio app and the webcam client use every file found here automatically.
