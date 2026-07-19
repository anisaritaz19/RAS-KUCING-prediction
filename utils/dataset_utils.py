"""
dataset_utils.py
Berisi fungsi untuk:
1. Mengunduh dataset "Gano Cat Breed Image Collection" secara otomatis via kagglehub.
2. Menemukan folder gambar hasil unduhan (struktur kagglehub bisa bervariasi).
3. Membangun tf.data.Dataset untuk train/validation/test lengkap dengan augmentasi.
"""

import os
import json
import shutil

import tensorflow as tf

from config import Config


def download_dataset() -> str:
    """
    Mengunduh dataset dari Kaggle menggunakan kagglehub.
    Kagglehub akan menyimpan dataset di cache lokal (~/.cache/kagglehub/...)
    dan mengembalikan path ke folder tersebut.

    Catatan: pastikan kredensial Kaggle (kaggle.json atau env var
    KAGGLE_USERNAME & KAGGLE_KEY) sudah tersedia di environment sebelum
    menjalankan fungsi ini.
    """
    import kagglehub

    print(f"[dataset_utils] Mengunduh dataset: {Config.KAGGLE_DATASET_SLUG} ...")
    path = kagglehub.dataset_download(Config.KAGGLE_DATASET_SLUG)
    print(f"[dataset_utils] Dataset tersimpan di: {path}")
    return path


def locate_image_root(dataset_path: str) -> str:
    """
    kagglehub dapat mengembalikan folder yang berisi sub-folder tambahan
    sebelum folder kelas gambar yang sebenarnya. Fungsi ini mencari folder
    yang benar-benar berisi sub-folder kelas (setiap sub-folder = 1 ras kucing).
    """
    candidates = [dataset_path]

    for root, dirs, files in os.walk(dataset_path):
        # Sebuah folder dianggap "root gambar" jika memiliki >= 2 subfolder
        # dan subfolder tersebut berisi file gambar.
        if len(dirs) >= 2:
            sample_dir = os.path.join(root, dirs[0])
            sample_files = os.listdir(sample_dir) if os.path.isdir(sample_dir) else []
            image_exts = (".jpg", ".jpeg", ".png", ".webp")
            if any(f.lower().endswith(image_exts) for f in sample_files):
                candidates.append(root)

    # Ambil kandidat "terdalam" (path terpanjang) sebagai root paling spesifik
    best = max(candidates, key=lambda p: p.count(os.sep))
    print(f"[dataset_utils] Root folder gambar terdeteksi: {best}")
    return best


def sync_to_local_dataset_dir(image_root: str) -> str:
    """
    Menyalin (symlink jika memungkinkan, fallback copy) folder dataset dari
    cache kagglehub ke direktori dataset/ lokal proyek, agar path konsisten
    dan mudah dibersihkan.
    """
    target = os.path.join(Config.DATASET_DIR, "gano_cat_breed")
    os.makedirs(Config.DATASET_DIR, exist_ok=True)

    if os.path.exists(target):
        print(f"[dataset_utils] Dataset lokal sudah ada di: {target}")
        return target

    try:
        os.symlink(image_root, target, target_is_directory=True)
        print(f"[dataset_utils] Symlink dibuat: {target} -> {image_root}")
    except (OSError, NotImplementedError):
        print("[dataset_utils] Symlink tidak didukung, melakukan copy penuh (bisa memakan waktu)...")
        shutil.copytree(image_root, target)

    return target


def get_dataset_dir() -> str:
    """
    Fungsi utama yang dipanggil train.py: memastikan dataset tersedia lokal
    dan mengembalikan path folder yang siap dipakai ImageDataGenerator/tf.data.
    """
    raw_path = download_dataset()
    image_root = locate_image_root(raw_path)
    local_dir = sync_to_local_dataset_dir(image_root)
    return local_dir


def build_datasets(dataset_dir: str):
    """
    Membangun train_ds, val_ds, dan class_names dari folder dataset
    menggunakan image_dataset_from_directory (otomatis split train/val).
    Augmentasi (flip, rotasi, zoom, contrast) diterapkan sebagai layer
    Keras terpisah agar bisa dipakai ulang untuk kedua arsitektur model.
    """
    img_size = Config.IMG_SIZE
    batch_size = Config.BATCH_SIZE
    seed = Config.RANDOM_SEED

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=Config.VALIDATION_SPLIT,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=Config.VALIDATION_SPLIT,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    print(f"[dataset_utils] Ditemukan {len(class_names)} kelas ras kucing: {class_names}")

    # Simpan urutan kelas agar konsisten dipakai saat prediksi
    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    with open(Config.CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f, indent=2)

    # Pisahkan sebagian val_ds menjadi test_ds (evaluasi akhir yang benar-benar unseen)
    val_batches = tf.data.experimental.cardinality(val_ds)
    test_ds = val_ds.take(val_batches // 2)
    val_ds = val_ds.skip(val_batches // 2)

    # Augmentasi hanya diterapkan pada data training
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    autotune = tf.data.AUTOTUNE

    def prepare_train(ds):
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=autotune)
        return ds.prefetch(buffer_size=autotune)

    def prepare_eval(ds):
        return ds.prefetch(buffer_size=autotune)

    train_ds = prepare_train(train_ds)
    val_ds = prepare_eval(val_ds)
    test_ds = prepare_eval(test_ds)

    return train_ds, val_ds, test_ds, class_names
