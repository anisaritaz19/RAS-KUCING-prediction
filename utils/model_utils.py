"""
model_utils.py
Fungsi bersama untuk membangun arsitektur transfer learning, melatih model
dengan strategi two-phase (freeze -> fine-tune), serta mengevaluasi hasilnya
dengan metrik lengkap (Accuracy, Precision, Recall, F1, Confusion Matrix,
Classification Report, Training Time, Inference Time).
"""

import time
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from config import Config


def build_model(base_arch: str, num_classes: int) -> tf.keras.Model:
    """
    Membangun model transfer learning berdasarkan arsitektur yang dipilih:
    'mobilenetv2' atau 'efficientnetb0'.
    """
    img_size = Config.IMG_SIZE
    input_shape = (img_size[0], img_size[1], 3)

    inputs = tf.keras.Input(shape=input_shape)

    if base_arch == "mobilenetv2":
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
    elif base_arch == "efficientnetb0":
        # EfficientNet punya normalisasi bawaan, preprocess_input cukup identity
        preprocess = tf.keras.applications.efficientnet.preprocess_input
        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
    else:
        raise ValueError(f"Arsitektur tidak dikenal: {base_arch}")

    base_model.trainable = False  # Fase 1: freeze base model

    x = preprocess(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name=f"{base_arch}_cat_breed")
    return model, base_model


def compile_model(model: tf.keras.Model, learning_rate: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def train_two_phase(model, base_model, train_ds, val_ds, fine_tune_at: int, model_name: str):
    """
    Strategi training dua fase:
    Fase 1 - Head training: base model dibekukan, hanya classifier head dilatih.
    Fase 2 - Fine-tuning: sejumlah layer teratas base model dibuka dan
             dilatih ulang dengan learning rate kecil.
    Mengembalikan history gabungan dan total training time (detik).
    """
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
        ),
    ]

    start_time = time.time()

    # ---- Fase 1: Head training ----
    compile_model(model, Config.LEARNING_RATE_HEAD)
    print(f"[{model_name}] Fase 1: melatih classifier head (base model frozen)...")
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=Config.EPOCHS_HEAD,
        callbacks=callbacks,
        verbose=2,
    )

    # ---- Fase 2: Fine-tuning ----
    base_model.trainable = True
    for layer in base_model.layers[:-fine_tune_at]:
        layer.trainable = False

    compile_model(model, Config.LEARNING_RATE_FINE_TUNE)
    print(f"[{model_name}] Fase 2: fine-tuning {fine_tune_at} layer teratas base model...")
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=Config.EPOCHS_FINE_TUNE,
        callbacks=callbacks,
        verbose=2,
    )

    training_time = time.time() - start_time

    # Gabungkan history dua fase menjadi satu dict
    combined_history = {}
    for key in history_head.history:
        combined_history[key] = history_head.history[key] + history_fine.history.get(key, [])

    return combined_history, training_time


def evaluate_model(model: tf.keras.Model, test_ds, class_names, model_name: str) -> dict:
    """
    Mengevaluasi model pada test_ds dan mengembalikan dict metrik lengkap:
    accuracy, precision, recall, f1, confusion matrix, classification report,
    dan inference time rata-rata per gambar (ms).
    """
    y_true = []
    y_pred = []

    # Ukur inference time murni (tanpa augmentasi/loading) memakai batch test
    inference_start = time.time()
    total_images = 0

    for batch_x, batch_y in test_ds:
        preds = model.predict(batch_x, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(batch_y.numpy(), axis=1))
        total_images += batch_x.shape[0]

    inference_time = time.time() - inference_start
    avg_inference_ms = (inference_time / max(total_images, 1)) * 1000

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True
    )

    results = {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "avg_inference_time_ms": avg_inference_ms,
        "total_test_images": total_images,
        "class_names": class_names,
    }
    return results


def save_json(data: dict, path: str):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"[model_utils] Hasil disimpan ke: {path}")
