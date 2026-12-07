"""A small web API: upload an image, get its edge map back as a PNG.

Run locally:   uvicorn api.main:app --reload        (docs at http://localhost:8000/docs)
Try it:        curl -F "file=@photo.jpg" "localhost:8000/detect?method=unet" -o edges.png
"""
import os
import time

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from edgebench import methods

WEIGHTS = os.getenv("WEIGHTS", "weights/unet_bsds.pt")
MAX_SIDE = 1024          # larger images are scaled down so one request can't hog the server
MAX_UPLOAD = 10 * 1024 * 1024

app = FastAPI(title="GPU Edge Detection", version="1.0.0")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = methods.load_unet(WEIGHTS, device) if os.path.exists(WEIGHTS) else None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": device, "unet_loaded": model is not None}


@app.get("/methods")
def list_methods() -> list[str]:
    return ["canny", "sobel"] + (["unet"] if model is not None else [])


@app.post("/detect")
async def detect(file: UploadFile = File(...), method: str = Query("unet", pattern="^(canny|sobel|unet)$")):
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Image is larger than 10 MB.")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read that file as an image.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    start = time.perf_counter()
    if method == "canny":
        edges = methods.canny_single(img)
    elif method == "sobel":
        edges = methods.sobel(img)
    else:
        if model is None:
            raise HTTPException(503, f"No trained U-Net found at {WEIGHTS}. Train one with the notebook first.")
        edges = methods.unet(img, model, device)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Dark lines on white, like a drawing.
    png = cv2.imencode(".png", (255 - np.clip(edges, 0, 1) * 255).astype(np.uint8))[1].tobytes()
    return Response(png, media_type="image/png",
                    headers={"X-Inference-Ms": f"{elapsed_ms:.1f}", "X-Device": device})
