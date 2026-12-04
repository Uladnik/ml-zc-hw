import urllib.request
from io import BytesIO

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASSES = [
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

session = ort.InferenceSession("clothing_model.onnx", providers=["CPUExecutionProvider"])
input_meta = session.get_inputs()[0]
input_name = input_meta.name
_, height, width, _ = input_meta.shape


def download_image(url):
    with urllib.request.urlopen(url) as resp:
        buffer = resp.read()
    img = Image.open(BytesIO(buffer))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def preprocess(img):
    img = img.resize((width, height), Image.NEAREST)
    x = np.array(img, dtype=np.float32)
    x = np.expand_dims(x, axis=0)
    return x


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def predict(url):
    img = download_image(url)
    x = preprocess(img)
    preds = session.run(None, {input_name: x})[0][0]
    probs = softmax(preds)

    sorted_preds = sorted(zip(CLASSES, probs), key=lambda item: item[1], reverse=True)
    return {cls: f"{float(p) * 100:.2f}%" for cls, p in sorted_preds}


def lambda_handler(event, context):
    url = event["url"]
    return predict(url)