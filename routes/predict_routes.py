"""
predict_routes.py
Blueprint untuk halaman Predict: upload gambar kucing, preview, dan
menampilkan hasil prediksi ras + confidence score dari model terbaik
(atau model pilihan pengguna: MobileNetV2 / EfficientNetB0).
"""

import os
import json

import numpy as np
from flask import Blueprint, render_template, request, current_app, url_for

from config import Config
from utils.image_utils import save_uploaded_file, preprocess_image_for_model, validate_upload

predict_bp = Blueprint("predict", __name__)

# Cache model & class_names di memori proses agar tidak reload setiap request
_MODEL_CACHE = {}
_CLASS_NAMES = None


def _load_class_names():
    global _CLASS_NAMES
    if _CLASS_NAMES is None:
        if os.path.exists(Config.CLASS_NAMES_PATH):
            with open(Config.CLASS_NAMES_PATH) as f:
                _CLASS_NAMES = json.load(f)
        else:
            _CLASS_NAMES = []
    return _CLASS_NAMES


def _get_model(which: str):
    """
    which: 'best' | 'mobilenetv2' | 'efficientnetb0'
    Model di-load lazy (saat pertama dibutuhkan) dan disimpan di cache.
    """
    import tensorflow as tf

    path_map = {
        "best": Config.BEST_MODEL_PATH,
        "mobilenetv2": Config.MOBILENET_MODEL_PATH,
        "efficientnetb0": Config.EFFICIENTNET_MODEL_PATH,
    }
    path = path_map.get(which)

    if which not in _MODEL_CACHE:
        if not path or not os.path.exists(path):
            _MODEL_CACHE[which] = None
        else:
            _MODEL_CACHE[which] = tf.keras.models.load_model(path)

    return _MODEL_CACHE[which]


@predict_bp.route("/predict", methods=["GET", "POST"])
def predict():
    class_names = _load_class_names()
    models_ready = os.path.exists(Config.BEST_MODEL_PATH)

    if request.method == "GET":
        return render_template(
            "predict.html", models_ready=models_ready, result=None, class_names=class_names
        )

    # ---- POST: proses upload & prediksi ----
    file = request.files.get("cat_image")
    is_valid, error_msg = validate_upload(file)

    if not is_valid:
        return render_template(
            "predict.html",
            models_ready=models_ready,
            result=None,
            error=error_msg,
            class_names=class_names,
        )

    if not models_ready:
        return render_template(
            "predict.html",
            models_ready=models_ready,
            result=None,
            error="Model belum tersedia. Jalankan `python train.py` terlebih dahulu untuk melatih model.",
            class_names=class_names,
        )

    selected_model = request.form.get("model_choice", "best")

    save_path, unique_name = save_uploaded_file(file)
    image_array = preprocess_image_for_model(save_path)

    model = _get_model(selected_model)
    if model is None:
        model = _get_model("best")
        selected_model = "best"

    predictions = model.predict(image_array, verbose=0)[0]
    top_index = int(np.argmax(predictions))
    confidence = float(predictions[top_index]) * 100

    # Top-3 prediksi untuk ditampilkan sebagai konteks tambahan
    top3_idx = np.argsort(predictions)[::-1][:3]
    top3 = [
        {"breed": class_names[i] if i < len(class_names) else f"Kelas {i}",
         "confidence": float(predictions[i]) * 100}
        for i in top3_idx
    ]

    result = {
        "predicted_breed": class_names[top_index] if top_index < len(class_names) else f"Kelas {top_index}",
        "confidence": round(confidence, 2),
        "top3": top3,
        "image_url": url_for("static", filename=f"uploads/{unique_name}"),
        "model_used": selected_model,
    }

    return render_template(
        "predict.html",
        models_ready=models_ready,
        result=result,
        class_names=class_names,
    )
