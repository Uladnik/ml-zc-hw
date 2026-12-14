from io import BytesIO
from flask import Flask, jsonify, request
import grpc
import numpy as np
from PIL import Image
import requests
from tensorflow.core.framework import tensor_pb2, tensor_shape_pb2, types_pb2
from tensorflow_serving.apis import predict_pb2, prediction_service_pb2_grpc
import os

host = os.getenv("TF_SERVING_HOST", "127.0.0.1:8500")
options = [
    ("grpc.max_send_message_length", 64 * 1024 * 1024),
    ("grpc.max_receive_message_length", 64 * 1024 * 1024),
]
channel = grpc.insecure_channel(host, options=options)
stub = prediction_service_pb2_grpc.PredictionServiceStub(channel)

classes = [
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


def preprocess(url):
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    img = Image.open(BytesIO(resp.content)).convert("RGB").resize((384, 384))
    X = np.asarray(img, dtype=np.float32)
    if X.ndim == 3:
        X = np.expand_dims(X, axis=0)
    return X


def np_to_tensor_proto(arr: np.ndarray) -> tensor_pb2.TensorProto:
    arr = np.asarray(arr, dtype=np.float32)
    return tensor_pb2.TensorProto(
        dtype=types_pb2.DT_FLOAT,
        tensor_shape=tensor_shape_pb2.TensorShapeProto(
            dim=[tensor_shape_pb2.TensorShapeProto.Dim(size=dim) for dim in arr.shape]
        ),
        float_val=arr.reshape(-1).tolist(),
    )


def prepare_request(X):
    pb_request = predict_pb2.PredictRequest()
    pb_request.model_spec.name = "clothing-model"
    pb_request.model_spec.signature_name = "serving_default"
    pb_request.inputs["input_layer_4"].CopyFrom(np_to_tensor_proto(X))
    return pb_request


def prepare_response(pb_response):
    preds = list(pb_response.outputs["output_0"].float_val)
    return sorted(zip(classes, preds), key=lambda item: item[1], reverse=True)


def predict(url):
    X = preprocess(url)
    pb_request = prepare_request(X)
    try:
        pb_response = stub.Predict(pb_request, timeout=20.0)
    except grpc.RpcError as exc:
        print("gRPC code:", exc.code())
        print("gRPC details:", exc.details())
        raise
    return prepare_response(pb_response)


app = Flask("gateway")


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    data = request.get_json(force=True) or {}
    url = data["url"]
    result = predict(url)
    return jsonify(result)


if __name__ == "__main__":
    # url = "https://cdn1.ozone.ru/s3/multimedia-a/6680261638.jpg"
    # print(predict_endpoint(url))
    # print(predict(url))
    app.run(host="0.0.0.0", port=9696, debug=True)