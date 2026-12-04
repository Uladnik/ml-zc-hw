import tensorflow as tf
import tf2onnx

model = tf.keras.models.load_model("efficientnetv2m_v1_07_0.9238.keras")

print("Input shape:", model.input_shape)

spec = (tf.TensorSpec(model.input_shape, tf.float32, name="input"),)
tf2onnx.convert.from_keras(
    model, 
    input_signature=spec, 
    output_path="clothing_model.onnx"
)