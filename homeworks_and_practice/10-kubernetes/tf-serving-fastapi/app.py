from io import BytesIO
import os
from typing import Dict, List

from fastapi import FastAPI, HTTPException
import numpy as np
import onnxruntime as ort
from PIL import Image
from pydantic import BaseModel, Field
import requests

MODEL_PATH = os.getenv("MODEL_PATH", "clothing_model.onnx")
IMG_SIZE = int(os.getenv("IMG_SIZE", "384"))

CLASSES: List[str] = [
    "dress",
    "hat",
    "longsleeve",
    "outwear",
    "pants",
    "shirt",
    "shoes",
    "shorts",
    "skirt",
    "t-shirt",
]

app = FastAPI(title="Clothing Classifier ONNX")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"],
)
input_meta = session.get_inputs()[0]
output_meta = session.get_outputs()[0]
INPUT_NAME = input_meta.name
OUTPUT_NAME = output_meta.name


class PredictRequest(BaseModel):
    url: str = Field(
        ...,
        examples=[
            "http://bit.ly/mlbookcamp-pants",
        ],
    )


class PredictResponse(BaseModel):
    predictions: Dict[str, float]
    top_class: str
    top_probability: float


def preprocess_image(image_bytes: bytes, target_size: int = IMG_SIZE) -> np.ndarray:
    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        img = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)

    return np.expand_dims(arr, axis=0)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        resp = requests.get(req.url, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Failed to download image: {exc}") from exc

    try:
        x = preprocess_image(resp.content)
        raw_out = session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    scores = np.squeeze(raw_out, axis=0).astype(np.float64)

    if np.any(scores < 0.0) or np.any(scores > 1.0) or not np.isclose(np.sum(scores), 1.0, atol=1e-2):
        probs = softmax(scores)
    else:
        probs = scores

    if len(CLASSES) != len(probs):
        raise HTTPException(
            status_code=500,
            detail=f"CLASSES count ({len(CLASSES)}) does not match model output ({len(probs)})",
        )

    predictions = {cls_name: float(prob) for cls_name, prob in zip(CLASSES, probs)}
    top_class = max(predictions, key=predictions.get)
    top_probability = predictions[top_class]

    return PredictResponse(
        predictions=predictions,
        top_class=top_class,
        top_probability=top_probability,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)