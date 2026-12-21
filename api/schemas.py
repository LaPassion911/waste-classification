"""Response models of the API (they also document the responses in Swagger /docs)."""
from pydantic import BaseModel, Field


class ClassScore(BaseModel):
    label: str = Field(..., description="waste class", examples=["plastic"])
    confidence: float = Field(..., ge=0, le=1, description="softmax probability", examples=[0.91])


class Prediction(BaseModel):
    model: str = Field(..., description="model key that produced the prediction", examples=["convnext_tiny"])
    display: str = Field(..., examples=["ConvNeXt-Tiny"])
    top3: list[ClassScore]
    inference_ms: float = Field(..., description="preprocessing + forward pass on this server, in ms")
    filename: str | None = None


class ModelInfo(BaseModel):
    key: str
    display: str
    kind: str = Field(..., description="pretrained | baseline | onnx-int8")
    input_size: int
    weights_file: str
    test_macro_f1: float | None = Field(None, description="from results/metrics/<model>.json, if present")
    default: bool = False


class Health(BaseModel):
    status: str
    models_loaded: int
    default_model: str | None
    clahe: bool
