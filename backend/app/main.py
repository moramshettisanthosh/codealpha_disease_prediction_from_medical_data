"""
FastAPI REST API for Disease Prediction from Medical Data.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app import predictor
from backend.app.schemas import (
    DiseaseModelInfo,
    HealthResponse,
    ModelMetrics,
    ModelsResponse,
    PredictRequest,
    PredictResponse,
    SampleInputResponse,
)

# Sample inputs for API testing (representative values per dataset)
SAMPLE_INPUTS = {
    "heart": {
        "age": 63,
        "sex": 1,
        "cp": 3,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 0,
        "ca": 0,
        "thal": 6,
    },
    "diabetes": {
        "pregnancies": 6,
        "glucose": 148,
        "blood_pressure": 72,
        "skin_thickness": 35,
        "insulin": 0,
        "bmi": 33.6,
        "diabetes_pedigree": 0.627,
        "age": 50,
    },
    "cancer": {},  # Filled at runtime from metadata if available
}


def _fill_cancer_sample() -> None:
    meta_path = Path(__file__).resolve().parents[2] / "models" / "cancer_metadata.json"
    if meta_path.exists():
        import json

        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        # Use mean-like defaults from Wisconsin dataset typical ranges
        names = meta.get("feature_names", [])
        defaults = {
            "mean radius": 14.1,
            "mean texture": 19.3,
            "mean perimeter": 91.9,
            "mean area": 654.9,
            "mean smoothness": 0.096,
            "mean compactness": 0.104,
            "mean concavity": 0.089,
            "mean concave points": 0.048,
            "mean symmetry": 0.181,
            "mean fractal dimension": 0.063,
        }
        SAMPLE_INPUTS["cancer"] = {n: defaults.get(n, 0.1) for n in names[:10]}
        for n in names[10:]:
            SAMPLE_INPUTS["cancer"][n] = 0.1


@asynccontextmanager
async def lifespan(app: FastAPI):
    _fill_cancer_sample()
    yield
    predictor.clear_cache()


app = FastAPI(
    title="Disease Prediction API",
    description="Predict heart disease, diabetes, and breast cancer from patient data.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API status and which models are available."""
    loaded = predictor.list_loaded_models()
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        message="API is running" if loaded else "Train models first: python -m backend.ml.train",
        models_loaded=loaded,
    )


@app.get("/models", response_model=ModelsResponse)
async def get_models():
    """Return model performance metrics and comparison tables."""
    try:
        all_meta = predictor.get_all_metadata()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    if not all_meta:
        raise HTTPException(
            status_code=503,
            detail="No trained models found. Run: python -m backend.ml.train",
        )

    models = []
    for m in all_meta:
        comparison = [ModelMetrics(**row) for row in m["model_comparison"]]
        models.append(
            DiseaseModelInfo(
                disease_key=m["disease_key"],
                disease_name=m["disease_name"],
                best_model=m["best_model"],
                best_f1_score=m["best_f1_score"],
                feature_names=m["feature_names"],
                model_comparison=comparison,
                trained_at=m.get("trained_at"),
            )
        )
    return ModelsResponse(models=models)


@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(body: PredictRequest):
    """Predict disease likelihood from patient features."""
    try:
        result = predictor.predict(body.disease_type, body.features)
        return PredictResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}") from e


@app.get("/samples/{disease_type}", response_model=SampleInputResponse)
async def get_sample(disease_type: str):
    """Return sample feature values for testing the predict endpoint."""
    if disease_type not in SAMPLE_INPUTS:
        raise HTTPException(status_code=404, detail=f"Unknown disease type: {disease_type}")
    sample = SAMPLE_INPUTS[disease_type]
    if not sample and disease_type == "cancer":
        _fill_cancer_sample()
        sample = SAMPLE_INPUTS["cancer"]
    if not sample:
        raise HTTPException(status_code=404, detail="Sample not available; train models first.")
    return SampleInputResponse(disease_type=disease_type, sample_features=sample)


@app.get("/features/{disease_type}")
async def get_features(disease_type: str):
    """List required feature names for a disease type."""
    try:
        metadata = predictor.get_metadata(disease_type)
        return {"disease_type": disease_type, "feature_names": metadata["feature_names"]}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
