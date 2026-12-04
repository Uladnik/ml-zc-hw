import numpy as np
import onnxruntime as ort
import tensorflow as tf

model = tf.keras.models.load_model("efficientnetv2m_v1_07_0.9238.keras")
input_shape = (1, *model.input_shape[1:])
x = np.random.rand(*input_shape).astype(np.float32)

with tf.device("/CPU:0"):
    keras_pred = model.predict(x, verbose=0)

session = ort.InferenceSession("clothing_model.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
onnx_pred = session.run(None, {input_name: x})[0]

max_diff = np.max(np.abs(keras_pred - onnx_pred))
print(f"Max difference: {max_diff:.8f}")
print("Keras argmax:", np.argmax(keras_pred), "ONNX argmax:", np.argmax(onnx_pred))
assert np.allclose(keras_pred, onnx_pred, atol=1e-4), "Predictions do not match!"
print("Everything matches!")