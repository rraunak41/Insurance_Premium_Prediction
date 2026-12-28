import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from predict import COLUMNS, MODEL_VERSION, load_model, predict_output
from schema.prediction_response import Features, PredictionResult
from schema.user_input import UserInput


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    yield
    app.state.model = None


app = FastAPI(title="Insurance Premium Prediction", lifespan=lifespan)


@app.get("/")
def home():
    return {"message": "Insurance Premium Prediction API"}


@app.get("/health")
def health_check(request: Request):
    loaded = request.app.state.model is not None
    return {"status": "OK" if loaded else "preview_only",
            "version": MODEL_VERSION, "model_loaded": loaded}


@app.get("/ready")
def ready(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "Model unavailable. Feature preview is available.")
    return {"ready": True}


@app.post("/preview")
def preview(data: UserInput) -> Features:
    """Inspect exactly the values passed to the classifier without running inference."""
    return Features(**{key: getattr(data, key) for key in COLUMNS})


@app.post("/predict", responses={503: {"description": "Model unavailable"}})
def predict_premium(data: UserInput, request: Request) -> PredictionResult:
    ready(request)
    features = preview(data)
    try:
        output = predict_output(request.app.state.model, features.model_dump())
        return PredictionResult(response=output, features=features)
    except Exception:
        logging.getLogger(__name__).error("Classifier failed during inference")
        raise HTTPException(500, "Prediction failed. Check the model configuration.") from None
