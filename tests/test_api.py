import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def png_bytes():
    img = np.zeros((60, 80, 3), np.uint8)
    img[20:40, 20:60] = 255
    return cv2.imencode(".png", img)[1].tobytes()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("method", ["canny", "sobel"])
def test_detect_returns_png_of_same_size(method):
    r = client.post(f"/detect?method={method}", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    out = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert out.shape == (60, 80)
    assert float(r.headers["x-inference-ms"]) >= 0


def test_rejects_non_images_and_unknown_methods():
    assert client.post("/detect?method=canny", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 400
    assert client.post("/detect?method=magic", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 422
