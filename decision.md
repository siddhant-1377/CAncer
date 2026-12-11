# Decision Log

Every meaningful decision made while building this project, with the reason behind it.
**Newest entries go at the bottom.** Never delete an entry; if a decision is reversed, add a new entry that supersedes it.

### Template for new entries
```
## D-0XX: <short title>
- **Date:** YYYY-MM-DD
- **Status:** Accepted | Superseded by D-0YY | Known limitation
- **Context:** What problem or situation forced a choice?
- **Decision:** What did we do?
- **Reason:** Why this and not the alternatives?
- **Alternatives considered:** ...
- **Consequences / trade-offs:** What does this cost us or commit us to?
- **Files:** where it lives in the code
```

---

## D-001: Rebuild as a self-contained project instead of patching the existing files
- **Date:** 2026-10-29
- **Status:** Accepted
- **Context:** The original repo (Streamlit + Logistic Regression) had `app/`, `assets/`, `data/`, `model/`. Only its README could be read while planning, and that README's "Project Structure" did not match the real folders. The contents of `app.py`, `model.pkl` and `scaler.pkl` were not visible.
- **Decision:** Write a new layout (`backend/`, `frontend/`, `ml/`, `model/`, `tests/`) that does not depend on the old files, and keep the same artifact names (`model.pkl`, `scaler.pkl`) so the idea of the old structure carries over.
- **Reason:** Editing code that cannot be read risks breaking it silently. A clean structure is also what the backend/frontend split needs anyway.
- **Alternatives considered:** Guess at the old code and patch it (rejected: guesswork); ask the user to paste every file first (rejected: slows progress).
- **Consequences:** Old `app/` code should be compared against `frontend/app.py` and then removed. Any custom features in the old app (extra charts, styling in `assets/`) must be re-added by hand.
- **Files:** whole repo

## D-002: Train from scikit-learn's built-in Wisconsin dataset, not a CSV in `data/`
- **Date:** 2026-10-29
- **Status:** Accepted
- **Context:** The training data must be reproducible on any machine, including offline and CI.
- **Decision:** `ml/train_tabular.py` uses `sklearn.datasets.load_breast_cancer`, the same 569-sample Wisconsin Diagnostic data.
- **Reason:** No download step, no path problems, identical results for everyone.
- **Alternatives considered:** Kaggle `data.csv` (needs a manual download and has an extra empty column that must be cleaned).
- **Consequences:** Feature names are sklearn's (`mean radius`, `radius error`, `worst radius`), which differ from the Kaggle names (`radius_mean` etc.). Anything keyed to Kaggle names needs mapping.
- **Files:** `ml/train_tabular.py`

## D-003: Flip the label so 1 means Malignant
- **Date:** 2026-10-29
- **Status:** Accepted
- **Context:** sklearn's dataset encodes `0 = malignant, 1 = benign`, the opposite of intuition. Left alone, "precision", "recall" and `predict_proba[:, 1]` would all describe *benign*, and recall would measure the wrong thing.
- **Decision:** `y = 1 - data.target` at training time. The service finds the malignant column with `list(model.classes_).index(1)` instead of hard-coding column 1.
- **Reason:** "Positive class = cancer" makes every metric mean what a reader expects, and removes a classic silent bug.
- **Consequences:** Anyone loading `model.pkl` elsewhere must know that class 1 is malignant.
- **Files:** `ml/train_tabular.py`, `backend/services/tabular.py`

## D-004: Evaluation hygiene for the tabular model
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** Stratified 80/20 split; `StandardScaler` fitted on the training split only; `class_weight="balanced"`; fixed `random_state=42`; headline metric is **malignant recall**, plus precision, F1, ROC-AUC and the confusion matrix, saved to `model/metrics_tabular.json`.
- **Reason:** Fitting the scaler on all data leaks test information. In cancer screening a missed cancer (false negative) is worse than a false alarm, so recall is the number to watch, not accuracy.
- **Result:** accuracy 0.974, malignant recall 0.952, ROC-AUC 0.995 (test n=114: 2 false negatives, 1 false positive).
- **Consequences:** 114 test samples is small, so these numbers have wide error bars. Cross-validation would be a sensible next step.
- **Files:** `ml/train_tabular.py`, `tests/test_tabular_service.py` (asserts recall >= 0.90)

## D-005: Keep Logistic Regression for the tabular model
- **Date:** 2026-10-29
- **Status:** Accepted
- **Reason:** It already scores ~97% on this dataset, it is fast, and its coefficients are directly explainable. The API returns the top 5 `coefficient x scaled value` contributions so users can see *why* a prediction came out as it did.
- **Alternatives considered:** Random forest / gradient boosting (little accuracy gain on this small, clean dataset, harder to explain).
- **Files:** `ml/train_tabular.py`, `backend/services/tabular.py` (`top_contributors`)

## D-006: FastAPI backend; Streamlit becomes a thin client
- **Date:** 2026-10-29
- **Status:** Accepted
- **Context:** The goal was "add a backend". Previously Streamlit loaded the model itself.
- **Decision:** All model code lives behind a FastAPI app. `frontend/app.py` contains no model code and only makes HTTP calls (`API_URL` from the environment).
- **Reason:** One place owns the models; the UI can be swapped (React, mobile) without touching them; FastAPI gives typed validation (Pydantic) and automatic docs at `/docs`.
- **Alternatives considered:** Flask (no built-in validation or docs), Django (too heavy), keeping everything inside Streamlit (no real backend).
- **Consequences:** Two processes to run instead of one, which Docker Compose smooths over.
- **Files:** `backend/main.py`, `frontend/app.py`

## D-007: Load models once at startup, not per request
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** A FastAPI `lifespan` function builds `TabularService`, `ImageService` and `PredictionStore` once and stores them on `app.state`.
- **Reason:** Loading a pickle or a ResNet on every request would add hundreds of milliseconds each time.
- **Files:** `backend/main.py` (`lifespan`)

## D-008: Tabular input is a named dict, validated strictly (HTTP 422 on bad input)
- **Date:** 2026-10-29
- **Status:** Accepted
- **Context:** 30 anonymous numbers in a list will silently produce wrong predictions if two are swapped.
- **Decision:** The API takes `{"features": {"mean radius": 14.1, ...}}`. The service rejects missing keys, unknown keys, negative values, and NaN/inf. The row is built as a `DataFrame` with explicit column order.
- **Reason:** A loud error is far better than a confident wrong answer in a medical-style tool. These measurements are physical sizes and cannot be negative.
- **Files:** `backend/services/tabular.py` (`_validate`, `predict`), `backend/schemas.py`

## D-009: Malignant threshold is configurable (default 0.5)
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** `MALIGNANT_THRESHOLD` in `backend/config.py`, overridable by environment variable.
- **Reason:** For screening you may want a lower threshold to catch more cancers at the cost of more false alarms. This makes that a one-line change, but the default stays neutral until it can be tuned on proper validation data.
- **Files:** `backend/config.py`, `backend/services/tabular.py`

## D-010: Image model = ResNet18 transfer learning on BUSI first
- **Date:** 2026-10-29
- **Status:** Accepted
- **Context:** The Wisconsin dataset has no images, so image detection needs a separate model and dataset.
- **Decision:** Fine-tune ImageNet-pretrained ResNet18 in two phases (head only, then `layer4` + head at a lower learning rate). Start with the BUSI ultrasound dataset. Class-weighted loss for imbalance; light augmentation; keep the checkpoint with the best **macro recall** on validation; report per-class metrics on a held-out test split.
- **Reason:** Pretrained features make a few hundred images workable. ResNet18 is small enough for CPU inference. Macro recall protects the rare classes (malignant, normal) that accuracy would hide.
- **Alternatives considered:** ResNet50 / EfficientNet (more accurate, slower, more memory); training from scratch (needs far more data); BreakHis first (needs patient-level splitting, see D-020).
- **Consequences:** Ultrasound only. A histology image would produce meaningless output (see D-015). Mixed datasets need separate models.
- **Files:** `ml/train_image.py`, `ml/prepare_busi.py`

## D-011: The API must start without PyTorch or an image model
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** `torch` is imported lazily inside `ImageService`. If weights or PyTorch are missing, `load_error` explains why, `/health` reports it, and `/predict/image` returns **503** with a clear message. The tabular endpoints are unaffected.
- **Reason:** Lets the project be built and demoed in stages, and keeps CI and lightweight deploys cheap.
- **Files:** `backend/services/image.py`, `backend/main.py`

## D-012: Grad-CAM written by hand, no matplotlib/OpenCV
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** Hook `layer4`, capture activations and gradients (using a tensor hook rather than a module backward hook), weight feature maps by pooled gradients, ReLU, normalise, upscale, and blend a blue-to-red ramp over the image. Returned as base64 PNG.
- **Reason:** Explainability is what turns "a number" into something a person can sanity-check (is the model looking at the lesion or at an image border?). Tensor hooks avoid known problems of `register_full_backward_hook` with in-place ops. Doing the colour ramp in numpy avoids two heavy dependencies.
- **Consequences:** Heatmaps show where the model looked, not proof of correctness. They can look plausible for wrong predictions.
- **Files:** `backend/services/image.py` (`predict`, `_gradcam_overlay`)

## D-013: Upload guard rails and non-blocking inference
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** Reject non-PNG/JPEG with 415; reject files over `MAX_UPLOAD_MB` (default 10) with 413, detected by reading one byte past the cap; map undecodable files to 400; run inference through `run_in_threadpool`.
- **Reason:** Uploads are untrusted input. Inference is CPU-bound, and running it directly in an `async` handler would freeze the whole server for other users.
- **Files:** `backend/main.py` (`predict_image`), `backend/config.py`

## D-014: SQLite via the standard library for history; never store images
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** `PredictionStore` uses `sqlite3` (no ORM). It stores timestamp, kind, label, score and small metadata (such as the filename), **not** the uploaded image or the 30 raw inputs.
- **Reason:** Zero extra dependencies for a single-table need. Medical images are sensitive; not keeping them removes a privacy risk.
- **Alternatives considered:** SQLAlchemy + Postgres (worth it once there are multiple users or tables).
- **Files:** `backend/database.py`

## D-015: Flag low-confidence image results as "uncertain"
- **Date:** 2026-10-29
- **Status:** Accepted
- **Context:** A softmax always sums to 1, so a model will confidently label a photo of a cat.
- **Decision:** If top-class confidence is below `IMAGE_CONFIDENCE_FLOOR` (0.60) the response sets `uncertain: true` and the UI shows a warning.
- **Consequences:** This is a weak safeguard. It does not catch confident out-of-distribution inputs. A proper out-of-distribution detector is future work.
- **Files:** `backend/services/image.py`, `backend/config.py`, `frontend/app.py`

## D-016: Split dependencies into three requirements files
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** `requirements.txt` (API, UI, tabular), `requirements-image.txt` (torch, torchvision), `requirements-dev.txt` (pytest, httpx).
- **Reason:** PyTorch is by far the heaviest dependency and is only needed for the image feature, so everything else installs fast. Docker installs the CPU-only wheels to keep the image small.

## D-017: Do not commit generated artifacts; regenerate them
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** `.gitignore` excludes `model/*.pkl`, `model/*.json`, `model/*.pt`, `data/images/` and the SQLite file. The Dockerfile runs `python -m ml.train_tabular` at build time.
- **Reason:** Pickles are tied to the scikit-learn version that created them, and loading one from a different version can fail or misbehave. Training takes seconds, so regenerating is safer than committing.
- **Bug found and fixed during build:** the first `docker-compose.yml` mounted host `./model` over `/app/model`, hiding the model trained inside the image, so a fresh clone would crash. The backend command now trains the tabular model first if `model/model.pkl` is missing.
- **Consequences:** After cloning, run `python -m ml.train_tabular` once (Docker does it automatically).
- **Files:** `.gitignore`, `Dockerfile`, `docker-compose.yml`

## D-018: Two layers of tests
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** `tests/test_tabular_service.py` tests the prediction logic directly (no server). `tests/test_api.py` tests the HTTP layer with FastAPI's `TestClient` and uses a temp database per test; it skips itself if FastAPI is not installed.
- **Reason:** Service tests are fast and isolate model logic; API tests catch wiring errors (status codes, validation, history).

## D-019: Medical disclaimer everywhere
- **Date:** 2026-10-29
- **Status:** Accepted
- **Decision:** A `disclaimer` field is in every prediction response, and a warning banner sits at the top of the UI.
- **Reason:** This is an educational model trained on small public datasets, not a validated diagnostic tool. The wording should never be separated from the output.
- **Files:** `backend/schemas.py`, `frontend/app.py`

## D-020: BUSI is split randomly per image: a known limitation
- **Date:** 2026-10-29
- **Status:** Known limitation
- **Context:** BUSI does not publish patient IDs, so a patient-level split is impossible. Several images can come from the same patient and may land in both train and test, which can inflate test scores.
- **Decision:** Use a seeded random 70/15/15 split per class and document the caveat.
- **Consequences:** Treat BUSI test numbers as optimistic. If BreakHis is added later, it **must** be split by patient (the dataset provides patient IDs in filenames).
- **Files:** `ml/prepare_busi.py`

---

## Verification status (what has and has not been run)

| Component | Status |
|---|---|
| `ml/train_tabular.py` | Run. Produces artifacts and metrics (see D-004) |
| `TabularService` + 4 service tests | Run and passing |
| `PredictionStore` (SQLite) | Run and working |
| `ImageService` fallback without a model | Run and working (clean error, no crash) |
| All Python files | Compile cleanly |
| FastAPI app (`backend/main.py`), `tests/test_api.py` | **Not run.** FastAPI could not be installed offline. Run `pytest -q` after `pip install -r requirements-dev.txt` |
| Streamlit UI | **Not run.** Same reason |
| `ml/train_image.py`, Grad-CAM, `ImageService.predict` | **Not run.** Needs PyTorch and the BUSI dataset |
| Docker build / compose | **Not run** |
