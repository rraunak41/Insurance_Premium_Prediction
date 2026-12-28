from typing import Annotated

from pydantic import BaseModel, Field

Probability = Annotated[float, Field(ge=0, le=1)]


class Features(BaseModel):
    bmi: float
    age_group: str
    lifestyle_risk: str
    city_tier: int
    income_lpa: float
    occupation: str


class PredictionResponse(BaseModel):
    predicted_category: str
    confidence: Probability
    class_probabilities: dict[str, Probability]


class PredictionResult(BaseModel):
    response: PredictionResponse
    features: Features
