"""
Pydantic schemas for request/response validation.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DiseaseType = Literal["heart", "diabetes", "cancer"]


class PredictRequest(BaseModel):
    """Patient features as key-value pairs matching the selected disease dataset."""

    disease_type: DiseaseType = Field(..., description="heart | diabetes | cancer")
    features: dict[str, float] = Field(
        ...,
        description="Feature name -> numeric value",
        min_length=1,
    )

    @field_validator("features")
    @classmethod
    def features_not_empty(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("features must contain at least one value")
        return v


class PredictResponse(BaseModel):
    disease_type: str
    disease_name: str
    prediction: str  # Positive | Negative
    probability: float
    model_used: str


class ModelMetrics(BaseModel):
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]


class DiseaseModelInfo(BaseModel):
    disease_key: str
    disease_name: str
    best_model: str
    best_f1_score: float
    feature_names: list[str]
    model_comparison: list[ModelMetrics]
    trained_at: str | None = None


class ModelsResponse(BaseModel):
    models: list[DiseaseModelInfo]


class HealthResponse(BaseModel):
    status: str
    message: str
    models_loaded: list[str]


class ErrorResponse(BaseModel):
    detail: str


class SampleInputResponse(BaseModel):
    disease_type: str
    sample_features: dict[str, Any]
