from pathlib import Path
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
model_path = BASE_DIR / "clothing-model.keras"
export_dir = BASE_DIR / "clothing-model"

model = keras.models.load_model(model_path)
model.export(export_dir)

# signatures: input_layer_4, output_0