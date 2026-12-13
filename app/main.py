"""
FastAPI app that serves the 3 trained models.

Run locally:   uvicorn app.main:app --reload
Docs (Swagger): http://localhost:8000/docs
"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query

from app.model_service import ModelService
from app.schemas import PredictionResponse, TripRequest

service: ModelService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = ModelService()  # load models once at startup
    yield


app = FastAPI(
    title="AI Travel Planner - Destination Type API",
    description="Predicts the best destination type for a traveler using 3 ML models.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"message": "AI Travel Planner API is running. Open /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(service.models) if service else []}


@app.get("/models")
def models_info():
    """Metrics of the 3 models and which one is the best."""
    return service.metrics


@app.post("/predict", response_model=PredictionResponse)
def predict(
    trip: TripRequest,
    model: Literal["logistic_regression", "random_forest", "gradient_boosting"] | None = Query(
        None, description="Leave empty to use the best model"
    ),
):
    try:
        return service.predict(trip.model_dump(), model)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict/compare")
def predict_compare(trip: TripRequest):
    """Run the same input through all 3 models side by side."""
    return {name: service.predict(trip.model_dump(), name) for name in service.models}
