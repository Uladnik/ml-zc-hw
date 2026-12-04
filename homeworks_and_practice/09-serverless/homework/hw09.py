# %%
from io import BytesIO
from urllib import request
import numpy as np
import onnxruntime as ort
from PIL import Image

# %%
session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)

inputs = session.get_inputs()
outputs = session.get_outputs()

print("Inputs:", [(i.name, i.shape, i.type) for i in inputs])
print("Outputs:", [(o.name, o.shape, o.type) for o in outputs])
# Q1: output
# %%
def download_image(url):
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]
# Q1: 200x200
# %%
img = Image.open("sample.jpeg").convert("RGB")
tensor = prepare_image(img)

print("Q3:", round(float(tensor[0, 0, 0, 0]), 3))
# Q3: -1.056
# %%
output = session.run(["output"], {"input": tensor})[0]
print("Q4:", round(float(output[0][0]), 3))
# Q4: 0.728
# Q5: aws - 3.13
# Q6: 0.728