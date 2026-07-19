"""
image_utils.py
Fungsi bantu untuk memproses gambar yang diunggah pengguna sebelum
dimasukkan ke model untuk prediksi, serta utilitas penyimpanan file aman.
"""

import os
import uuid

import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename

from config import Config, allowed_file


def save_uploaded_file(file_storage) -> str:
    """
    Menyimpan file upload dengan nama unik (UUID) untuk menghindari
    tabrakan nama file, mengembalikan path lengkap ke file tersimpan.
    """
    os.makedirs(Config.UPLOAD_DIR, exist_ok=True)

    original_name = secure_filename(file_storage.filename)
    ext = original_name.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(Config.UPLOAD_DIR, unique_name)

    file_storage.save(save_path)
    return save_path, unique_name


def preprocess_image_for_model(image_path: str) -> np.ndarray:
    """
    Membuka gambar, resize sesuai IMG_SIZE, dan mengubah ke array batch
    (1, H, W, 3) siap dimasukkan ke model.predict().
    Catatan: normalisasi/preprocess_input spesifik arsitektur sudah
    dimasukkan sebagai layer di dalam model itu sendiri (lihat model_utils.py),
    jadi di sini cukup dikembalikan sebagai array float RGB mentah 0-255.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize(Config.IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


def validate_upload(file_storage) -> tuple[bool, str]:
    """Validasi dasar file upload: ada file, ekstensi diizinkan."""
    if file_storage is None or file_storage.filename == "":
        return False, "Tidak ada file yang dipilih."
    if not allowed_file(file_storage.filename):
        allowed = ", ".join(sorted(Config.ALLOWED_EXTENSIONS))
        return False, f"Format file tidak didukung. Gunakan: {allowed}."
    return True, ""
