# Breast Cancer Detection

Two-part ML app with a real backend:

- **Clinical features** (Wisconsin dataset): Logistic Regression predicts benign vs malignant, with a per-feature explanation.
- **Image analysis** (ultrasound, BUSI): fine-tuned ResNet18 with Grad-CAM heatmaps.

> **Educational project only. Not a medical device and not a substitute for professional diagnosis.**

```
Streamlit UI  --HTTP-->  FastAPI backend  -->  tabular model / image model / SQLite history
```

See [`flow.md`](flow.md) for how a request moves through the code and [`decision.md`](decision.md) for why things are built this way.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ml.train_tabular                           # creates model/*.pkl in seconds

uvicorn backend.main:app --reload                    # terminal 1  (API docs: http://localhost:8000/docs)
streamlit run frontend/app.py                        # terminal 2  (UI:       http://localhost:8501)
```

The clinical tab works immediately. The image tab shows "model not available" until you train one (below).

## Adding the image model

1. Download **BUSI** ("Breast Ultrasound Images Dataset") from Kaggle and unzip it.
2. `pip install -r requirements-image.txt`
3. `python -m ml.prepare_busi --src path/to/Dataset_BUSI_with_GT --dst data/images`
4. `python -m ml.train_image --data-dir data/images --epochs 15` (use a GPU on Colab/Kaggle if possible, then copy `model/image_model.pt` and `model/image_classes.json` back here)
5. Restart the API. The image tab is now live.

## Docker

```bash
docker compose up --build        # API on :8000, UI on :8501
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Project layout

```
backend/     FastAPI app (main.py, config.py, schemas.py, database.py, services/)
frontend/    Streamlit UI (app.py)
ml/          Training and data-prep scripts
model/       Generated model files (git-ignored)
data/        Datasets and the history DB (git-ignored)
tests/       Service and API tests
decision.md  Log of every design decision and its reason
flow.md      Execution flow between files and functions
```

## Limitations

- The tabular model learned from 569 samples; the image model from a small public dataset. Neither is clinically validated.
- BUSI has no patient IDs, so the image test split may be optimistic (see D-020).
- Low-confidence flagging is a weak safeguard against images outside the training distribution (see D-015).
