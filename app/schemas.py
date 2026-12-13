from typing import Literal

from pydantic import BaseModel, Field


class TripRequest(BaseModel):
    age: int = Field(..., ge=10, le=100, examples=[28])
    budget_usd: float = Field(..., gt=0, examples=[1800])
    duration_days: int = Field(..., ge=1, le=60, examples=[7])
    num_activities: int = Field(..., ge=0, le=30, examples=[5])
    season: Literal["winter", "spring", "summer", "autumn"] = Field(..., examples=["summer"])
    traveler_type: Literal["solo", "couple", "family", "friends"] = Field(..., examples=["couple"])
    interest: Literal["beach", "history", "nature", "shopping", "adventure", "food"] = Field(
        ..., examples=["beach"]
    )
    climate_pref: Literal["warm", "mild", "cold"] = Field(..., examples=["warm"])


class PredictionResponse(BaseModel):
    model: str
    destination_type: str
    confidence: float
    probabilities: dict[str, float]
