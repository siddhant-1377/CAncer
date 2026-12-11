"""FastAPI entry point. Run:  uvicorn backend.main:app --reload   (docs at /docs)"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import UnidentifiedImageError

from backend.config import ALLOWED_IMAGE_TYPES, DB_PATH, MAX_UPLOAD_MB, MODEL_DIR
from backend.database import PredictionStore
from backend.schemas import (
    FeatureInfo, HealthResponse, HistoryItem, ImageResponse, TabularRequest, TabularResponse,
)
from backend.services.image import ImageModelUnavailable, ImageService
from backend.services.tabular import TabularService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load heavy objects ONCE at startup, never per request.
    app.state.store = PredictionStore(DB_PATH)
    app.state.store.init()
    app.state.tabular = TabularService(MODEL_DIR)
    app.state.image = ImageService(MODEL_DIR)
    yield


app = FastAPI(title="Cancer Detection API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    image = app.state.image
    return HealthResponse(
        status="ok", tabular_loaded=True, image_loaded=image.available, image_message=image.load_error
    )


@app.get("/features", response_model=FeatureInfo)
def features():
    t = app.state.tabular
    return FeatureInfo(names=t.feature_names, stats=t.feature_stats)


@app.post("/predict/tabular", response_model=TabularResponse)
def predict_tabular(req: TabularRequest):
    try:
        result = app.state.tabular.predict(req.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    app.state.store.add("tabular", result["prediction"], result["probability_malignant"], {"top": result["top_contributors"]})
    return result


@app.post("/predict/image", response_model=ImageResponse)
async def predict_image(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail=f"Only {sorted(ALLOWED_IMAGE_TYPES)} are accepted.")

    data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)  # read one byte past the cap to detect oversize
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_MB} MB.")

    try:
        # Inference is CPU-bound and blocking; run it off the event loop.
        result = await run_in_threadpool(app.state.image.predict, data)
    except ImageModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not decode the uploaded file as an image.")

    app.state.store.add(
        "image", result["prediction"], result["confidence"],
        {"filename": file.filename, "uncertain": result["uncertain"]},
    )
    return result


@app.get("/history", response_model=list[HistoryItem])
def history(limit: int = 50):
    return app.state.store.recent(max(1, min(limit, 200)))
