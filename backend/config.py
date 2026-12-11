"""Central configuration. Every tunable value lives here so no file has magic numbers."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "model"))
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "data" / "predictions.db"))

# Tabular model: probability above which we call the tumour "Malignant".
MALIGNANT_THRESHOLD = float(os.getenv("MALIGNANT_THRESHOLD", "0.5"))

# Image model: below this top-class confidence we flag the result as "uncertain".
IMAGE_CONFIDENCE_FLOOR = float(os.getenv("IMAGE_CONFIDENCE_FLOOR", "0.60"))

# Upload guard rails.
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg"}
