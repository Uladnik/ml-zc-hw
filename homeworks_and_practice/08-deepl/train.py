# %%
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["CUDA_CACHE_MAXSIZE"] = "2147483648"

import gc
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2M

keras.mixed_precision.set_global_policy("mixed_float16")
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
# %%
def make_model(lr=0.002, dense=10, shape=(384, 384, 3), 
               size=None, dr=0.0):
    if size is None:
        size = 2**(int(dense-dense**0.5))

    base_model = EfficientNetV2M(
        weights='imagenet',
        include_top=False,
        input_shape=shape
    )
    base_model.trainable = False

    inputs = keras.Input(shape=shape)
    base = base_model(inputs, training=False)
    vectors = keras.layers.GlobalAveragePooling2D()(base)
    inner = keras.layers.Dense(size, activation='relu')(vectors)
    drop = keras.layers.Dropout(dr)(inner) if dr > 0 else inner
    outputs = keras.layers.Dense(dense, dtype='float32')(drop)
    model = keras.Model(inputs, outputs)
    
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    loss = keras.losses.CategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    return model
# %%
def tune(*args, v=1, lr=0.002, size=None, dr=0.0, e=15):
    scores = {}
    for i in args:
        if v == 1:
            model = make_model(lr=i)
        elif v == 2:
            model = make_model(lr=lr, size=i)
        elif v == 3:
            model = make_model(lr=lr, size=size, dr=i)
        history = model.fit(train_ds, epochs=e, validation_data=val_ds)
        scores[i] = history.history
        print(i, '\n')
        del model
        gc.collect()
    return scores
# %%
def show_scores(scores, trains=False, e=15):
    for n, history in scores.items():
        if trains:
            plt.plot(history['accuracy'], label=f'train={n}')
        plt.plot(history['val_accuracy'], label=f'val={n}')
    plt.xticks(np.arange(e))
    plt.legend()
# %%
def save(e=15, v=1, lr=0.002, size=None, dr=0.0):
    model = make_model(lr=lr, size=size, dr=dr)
    model.save_weights(f'model_v{v}.weights.h5')
    checkpoint = keras.callbacks.ModelCheckpoint(
        f'efficientnetv2m_v{v}_{{epoch:02d}}_{{val_accuracy:.4f}}.keras',
        save_best_only=True, monitor='val_accuracy', mode='max')
    history = model.fit(train_ds, epochs=e,
        validation_data=val_ds, callbacks=[checkpoint])
    plt.plot(history.history['accuracy'], label=f'train')
    plt.plot(history.history['val_accuracy'], label=f'val')
    plt.xticks(np.arange(e))
    plt.legend()
    return model
# %%
augment = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomBrightness(0.2),
    keras.layers.RandomContrast(0.2),
], name="augment",)

train_ds = (
    keras.utils.image_dataset_from_directory(
        "./clothing-dataset-small/train",
        image_size=(384, 384),
        batch_size=32,
        label_mode="categorical",
    )
    .map(
        lambda x, y: (augment(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    .prefetch(1)
)
val_ds = keras.utils.image_dataset_from_directory(
    './clothing-dataset-small/validation',
    image_size=(384, 384),
    batch_size=32,
    shuffle=False,
    label_mode = 'categorical',
).cache().prefetch(1)
# %%
scores = tune(0.0001, 0.001, 0.01)
show_scores(scores)
# %%
del scores[0.0001]
del scores[0.01]
# %%
scores.update(tune(0.003, 0.005))
show_scores(scores)
# %%
for k, v in scores.items():
    accs = v['val_accuracy']
    print(k, sum(accs) / len(accs))
# %%
scores.update(tune(0.002, 0.004))
show_scores(scores)
# %%
del scores[0.005]
del scores[0.004]
show_scores(scores)
# %%
del scores[0.003]
show_scores(scores, trains=True)
# %%
save()
# %%
scores = tune(32, 128, v=2)
show_scores(scores, trains=True)
# %%
scores = tune(0.1, 0.2, 0.3, 0.4, v=3)
show_scores(scores)
# %%
save(v=3, dr=0.3)
# %%
test_ds = keras.utils.image_dataset_from_directory(
    './clothing-dataset-small/test',
    image_size=(384, 384),
    batch_size=32,
    shuffle=False,
    label_mode = 'categorical',
).cache().prefetch(1)
# %%
model = keras.models.load_model('efficientnetv2m_v1_07_0.9238.keras')
# %%
model.evaluate(test_ds)
# %%
model = keras.models.load_model('efficientnetv2m_v3_08_0.9150.keras')
model.evaluate(test_ds)