"""End-to-end API tests. Skipped automatically if FastAPI isn't installed."""
import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend.main import app  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.main.DB_PATH", tmp_path / "test.db")  # isolated DB per test
    with TestClient(app) as c:  # context manager triggers the lifespan (model loading)
        yield c


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "gray").save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["tabular_loaded"] is True


def test_tabular_roundtrip_and_history(client):
    feats = client.get("/features").json()
    row = {n: feats["stats"][n]["mean"] for n in feats["names"]}
    r = client.post("/predict/tabular", json={"features": row})
    assert r.status_code == 200 and r.json()["prediction"] in {"Malignant", "Benign"}
    hist = client.get("/history").json()
    assert len(hist) == 1 and hist[0]["kind"] == "tabular"


def test_tabular_bad_input_is_422(client):
    assert client.post("/predict/tabular", json={"features": {"mean radius": 1.0}}).status_code == 422


def test_image_rejects_wrong_type(client):
    r = client.post("/predict/image", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_image_without_model_is_503_or_valid(client):
    r = client.post("/predict/image", files={"file": ("x.png", _png_bytes(), "image/png")})
    assert r.status_code in (200, 503)  # 503 until an image model has been trained
