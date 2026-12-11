# Execution Flow

How a request travels through the program: which file, which function, in what order.
GitHub renders the Mermaid diagrams below automatically.

## 1. Big picture

```mermaid
flowchart LR
    U["User in browser"] --> FE["frontend/app.py<br/>Streamlit UI"]
    FE -- "HTTP JSON / multipart" --> API["backend/main.py<br/>FastAPI routes"]
    API --> TS["services/tabular.py<br/>TabularService"]
    API --> IS["services/image.py<br/>ImageService"]
    API --> DB["database.py<br/>PredictionStore"]
    TS --> M1[("model/model.pkl<br/>scaler.pkl<br/>features.json")]
    IS --> M2[("model/image_model.pt<br/>image_classes.json")]
    DB --> S[("data/predictions.db")]
    CFG["config.py"] -.-> API
    CFG -.-> TS
    CFG -.-> IS
    SCH["schemas.py"] -.-> API
```

Training scripts in `ml/` run **offline** and only write the files in `model/`. The API reads those files at startup.

## 2. Startup: what happens when you run `uvicorn backend.main:app`

```mermaid
sequenceDiagram
    participant UV as uvicorn
    participant M as main.py lifespan()
    participant ST as PredictionStore
    participant TS as TabularService
    participant IS as ImageService
    UV->>M: start app
    M->>ST: PredictionStore(DB_PATH).init()
    Note right of ST: creates data/predictions.db and the predictions table if missing
    M->>TS: TabularService(MODEL_DIR)
    Note right of TS: joblib loads model.pkl and scaler.pkl, reads features.json
    M->>IS: ImageService(MODEL_DIR)
    Note right of IS: _try_load(): if image_model.pt or torch is missing, sets load_error and stays unavailable
    M-->>UV: app.state.store / .tabular / .image ready, begin serving
```

## 3. Flow A: clinical (tabular) prediction

```mermaid
sequenceDiagram
    participant UI as frontend/app.py
    participant R as main.py
    participant T as TabularService
    participant D as PredictionStore
    UI->>R: GET /health
    R-->>UI: image_loaded, image_message
    UI->>R: GET /features (cached 60s by fetch_features)
    R->>T: feature_names, feature_stats
    R-->>UI: names + min/max/mean, used to build the 30 sliders
    Note over UI: user moves sliders, clicks Predict
    UI->>R: POST /predict/tabular {features: {...30 values}}
    Note over R: Pydantic validates against TabularRequest
    R->>T: predict(features)
    T->>T: _validate(): missing / unknown / negative / NaN raises ValueError
    T->>T: build DataFrame in fixed column order
    T->>T: scaler.transform, model.predict_proba, coef x scaled = contributions
    T-->>R: prediction, probabilities, top 5 contributors
    R->>D: store.add("tabular", label, p_malignant, details)
    R-->>UI: TabularResponse (+ disclaimer)
    Note over UI: shows label, probability bar, contributors table, radar_chart()
```

**If validation fails:** `ValueError` becomes `HTTPException(422)` in `predict_tabular`; the UI shows the `detail` message.

## 4. Flow B: image prediction with Grad-CAM

```mermaid
sequenceDiagram
    participant UI as frontend/app.py
    participant R as main.py predict_image()
    participant I as ImageService
    participant D as PredictionStore
    UI->>R: POST /predict/image (multipart file)
    R->>R: content_type in ALLOWED_IMAGE_TYPES? else 415
    R->>R: await file.read(cap + 1 byte); too big? else 413
    R->>I: run_in_threadpool(image.predict, bytes)
    Note over I: runs in a worker thread so the server stays responsive
    I->>I: available? else raise ImageModelUnavailable (becomes 503)
    I->>I: Image.open, load, convert RGB (corrupt file becomes 400)
    I->>I: _preprocess(): resize 224, tensor, ImageNet normalise
    I->>I: register hook on layer4, forward pass, softmax, top class
    I->>I: backward() from the top-class logit, gradients captured
    I->>I: _gradcam_overlay(): weight maps, ReLU, normalise, colour ramp, blend, base64 PNG
    I-->>R: prediction, confidence, probabilities, uncertain, heatmap
    R->>D: store.add("image", label, confidence, {filename, uncertain})
    R-->>UI: ImageResponse
    Note over UI: shows original + heatmap side by side, probability bars, warning if uncertain
```

## 5. Flow C: history

`frontend/app.py` (History tab) calls `GET /history` which runs `history()` which calls `PredictionStore.recent(limit)`. The limit is clamped to 1-200 and rows come back newest first.

## 6. Offline flows (training)

```mermaid
flowchart TD
    subgraph Tabular
    A1["python -m ml.train_tabular"] --> A2["load_breast_cancer, flip labels so 1 = malignant"]
    A2 --> A3["stratified split, fit scaler on train only, fit LogisticRegression"]
    A3 --> A4["write model.pkl, scaler.pkl, features.json, metrics_tabular.json"]
    end
    subgraph Image
    B1["python -m ml.prepare_busi --src ... --dst data/images"] --> B2["drop *_mask.png, seeded 70/15/15 split into train/val/test folders"]
    B2 --> B3["python -m ml.train_image"]
    B3 --> B4["make_loaders(): ImageFolder + augmentation"]
    B4 --> B5["run_phase() head only, then run_phase() layer4 + head<br/>evaluate() each epoch, keep best macro recall"]
    B5 --> B6["test-set report, write image_model.pt, image_classes.json, metrics_image.json"]
    end
    A4 --> API["API reads these at startup"]
    B6 --> API
```

## 7. Error paths at a glance

| Situation | Where detected | HTTP status |
|---|---|---|
| Missing/unknown/negative/NaN feature | `TabularService._validate` | 422 |
| Wrong JSON shape | Pydantic (`TabularRequest`) | 422 |
| Upload is not PNG/JPEG | `predict_image` | 415 |
| Upload larger than `MAX_UPLOAD_MB` | `predict_image` | 413 |
| File is not a decodable image | `ImageService.predict` | 400 |
| No image model / no PyTorch | `ImageService.predict` | 503 |
| API not running | `frontend/app.py` (startup health check) | UI shows an error and stops |

## 8. File responsibility map

| File | Responsibility | Calls into |
|---|---|---|
| `backend/config.py` | All tunable constants and paths | none |
| `backend/schemas.py` | Request/response shapes and the disclaimer | none |
| `backend/main.py` | Routes, validation of uploads, error mapping | services, database, schemas |
| `backend/services/tabular.py` | Validate, scale, predict, explain | config |
| `backend/services/image.py` | Load ResNet, predict, Grad-CAM | config |
| `backend/database.py` | SQLite history | none |
| `frontend/app.py` | UI only; HTTP calls to the API | API via `requests` |
| `ml/train_tabular.py` | Train and save tabular artifacts | config |
| `ml/prepare_busi.py` | Reshape BUSI into train/val/test folders | none |
| `ml/train_image.py` | Fine-tune ResNet18, save weights | config |
| `tests/` | Service and API tests | services, main |
