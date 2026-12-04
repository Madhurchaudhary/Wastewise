"""Pydantic response/request models for predictions, history and feedback."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["organic", "paper_cardboard", "plastic", "metal", "glass", "e_waste", "hazardous"]


class Bilingual(BaseModel):
    en: str
    hi: str


class BilingualList(BaseModel):
    en: list[str] = Field(default_factory=list)
    hi: list[str] = Field(default_factory=list)


class CategoryProbability(BaseModel):
    category: Category
    probability: float


class ItemProbability(BaseModel):
    item: str
    probability: float


class Notice(BaseModel):
    """Machine-readable notice that the UI renders (e.g. the hazardous-scope limitation)."""
    code: str
    severity: Literal["info", "warning", "danger"]
    message: Bilingual


class QualityWarning(BaseModel):
    code: Literal["blurry", "too_dark", "too_bright", "low_resolution"]
    message: Bilingual


class Guidance(BaseModel):
    name: Bilingual
    short: Bilingual
    bin: str
    bin_label: Bilingual
    recyclable: str                    # yes | conditional | compostable | authorized | special
    recyclable_label: Bilingual
    color: str
    icon: str
    segregation: BilingualList
    disposal: BilingualList
    recycling: BilingualList
    safety: BilingualList
    common_mistakes: BilingualList
    environment: BilingualList


class DetectedObject(BaseModel):
    """One waste object found in the photo (multi-object detection)."""
    index: int = Field(..., description="1-based number shown on the overlay")
    box: list[float] = Field(..., min_length=4, max_length=4,
                             description="x0, y0, x1, y1 normalised to [0, 1] (origin top-left)")
    category: Category
    confidence: float = Field(..., description="Fused detector + classifier probability of `category`")
    is_confident: bool
    top_predictions: list[CategoryProbability]
    item: str | None
    item_label: Bilingual | None
    item_confidence: float | None
    detection_score: float = Field(..., description="Open-vocabulary detector score of the box")
    matched_query: str
    source_agreement: bool = Field(..., description="Detector and classifier agree on the category")
    guidance: Guidance


class DetectionSummary(BaseModel):
    available: bool = Field(..., description="False when the detector could not be loaded")
    model_name: str | None = None
    model_version: str | None = None
    object_count: int = 0
    inference_time_ms: float | None = None


class PredictionResult(BaseModel):
    id: str
    created_at: datetime
    predicted_category: Category
    confidence: float
    is_confident: bool
    uncertainty_reasons: list[str]
    top_predictions: list[CategoryProbability]
    predicted_item: str | None
    predicted_item_label: Bilingual | None
    item_confidence: float | None
    item_candidates: list[ItemProbability]
    guidance: Guidance
    notices: list[Notice]
    quality_warnings: list[QualityWarning]
    image_url: str | None = Field(None, description="Short-lived signed URL of the stored image")
    image_saved: bool
    gradcam_image: str | None = Field(None, description="data: URL of the Grad-CAM overlay (not stored)")
    model_name: str
    model_version: str
    inference_time_ms: float
    objects: list[DetectedObject] = Field(default_factory=list,
                                          description="Every waste object found in the photo (may be empty)")
    detection: DetectionSummary = Field(default_factory=lambda: DetectionSummary(available=False))


class HistoryItem(BaseModel):
    id: str
    created_at: datetime
    predicted_category: Category
    predicted_item: str | None
    confidence: float
    is_confident: bool
    recyclable: bool | None
    image_url: str | None
    model_version: str
    object_count: int = 0


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    page: int
    page_size: int
    total: int


class HistoryDetail(HistoryItem):
    top_predictions: list[CategoryProbability]
    disposal_instructions: BilingualList
    safety_precautions: BilingualList
    quality_warnings: list[QualityWarning]
    guidance: Guidance
    notices: list[Notice]
    model_name: str
    inference_time_ms: float | None
    objects: list[DetectedObject] = Field(default_factory=list)
    detection: DetectionSummary = Field(default_factory=lambda: DetectionSummary(available=False))
    feedback: "FeedbackOut | None" = None


class FeedbackIn(BaseModel):
    user_correctness_feedback: bool
    corrected_category: Literal["organic", "paper_cardboard", "plastic", "metal", "glass", "e_waste",
                                "hazardous", "other"] | None = None
    comments: str | None = Field(None, max_length=1000)


class FeedbackOut(FeedbackIn):
    id: str
    prediction_id: str
    created_at: datetime


HistoryDetail.model_rebuild()
