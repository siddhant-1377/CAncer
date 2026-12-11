"""Pydantic models: the contract between the API and anything that calls it."""
from pydantic import BaseModel, Field

DISCLAIMER = (
    "Educational project only. Not a medical device and not a substitute for professional diagnosis."
)


class TabularRequest(BaseModel):
    features: dict[str, float] = Field(
        ..., description="Map of feature name -> value. All 30 Wisconsin features are required."
    )


class Contribution(BaseModel):
    feature: str
    contribution: float  # coefficient * scaled value; positive pushes toward "Malignant"


class TabularResponse(BaseModel):
    prediction: str
    probability_malignant: float
    probability_benign: float
    threshold: float
    top_contributors: list[Contribution]
    disclaimer: str = DISCLAIMER


class ImageResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    uncertain: bool  # True when confidence is below IMAGE_CONFIDENCE_FLOOR
    heatmap_png_base64: str | None = None  # Grad-CAM overlay
    disclaimer: str = DISCLAIMER


class HistoryItem(BaseModel):
    id: int
    created_at: str
    kind: str  # "tabular" | "image"
    prediction: str
    score: float
    details: dict


class FeatureInfo(BaseModel):
    names: list[str]
    stats: dict[str, dict[str, float]]


class HealthResponse(BaseModel):
    status: str
    tabular_loaded: bool
    image_loaded: bool
    image_message: str | None = None
