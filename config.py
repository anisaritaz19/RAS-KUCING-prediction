"""
config.py
Konfigurasi terpusat untuk aplikasi CatBreedAI.
Semua path, hyperparameter, dan pengaturan Flask didefinisikan di sini
agar mudah diubah tanpa menyentuh kode inti.
"""

import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    # ---------- Flask ----------
    SECRET_KEY = os.environ.get("SECRET_KEY", "catbreedai-dev-secret-change-in-production")
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # maksimal upload 8 MB

    # ---------- Path ----------
    DATASET_DIR = os.path.join(BASE_DIR, "dataset")
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    RESULTS_DIR = os.path.join(BASE_DIR, "results")
    UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")

    MOBILENET_MODEL_PATH = os.path.join(MODEL_DIR, "mobilenetv2_cat_breed.keras")
    EFFICIENTNET_MODEL_PATH = os.path.join(MODEL_DIR, "efficientnetb0_cat_breed.keras")
    BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")
    CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

    MOBILENET_HISTORY_PATH = os.path.join(RESULTS_DIR, "mobilenetv2_history.json")
    EFFICIENTNET_HISTORY_PATH = os.path.join(RESULTS_DIR, "efficientnetb0_history.json")
    COMPARISON_RESULTS_PATH = os.path.join(RESULTS_DIR, "comparison_results.json")

    # ---------- Dataset (Kaggle) ----------
    KAGGLE_DATASET_SLUG = "shawngano/gano-cat-breed-image-collection"

    # ---------- Training Hyperparameters ----------
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS_HEAD = 10        # epoch untuk melatih classifier head (base frozen)
    EPOCHS_FINE_TUNE = 10   # epoch untuk fine-tuning layer atas base model
    LEARNING_RATE_HEAD = 1e-3
    LEARNING_RATE_FINE_TUNE = 1e-5
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.1
    RANDOM_SEED = 42

    # Jumlah layer teratas dari base model yang dibuka untuk fine-tuning
    FINE_TUNE_AT_MOBILENET = 100
    FINE_TUNE_AT_EFFICIENTNET = 200

    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS
    )
