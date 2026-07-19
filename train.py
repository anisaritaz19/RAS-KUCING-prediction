"""
train.py
Script utama untuk:
1. Mengunduh dataset otomatis (kagglehub).
2. Membangun dataset train/val/test dengan augmentasi.
3. Melatih MobileNetV2 dan EfficientNetB0 (two-phase: head -> fine-tune).
4. Mengevaluasi kedua model (accuracy, precision, recall, f1, confusion matrix,
   classification report, training time, inference time).
5. Menyimpan kedua model .keras + memilih model terbaik berdasarkan F1-Score.

Jalankan dengan:
    python train.py
"""

import os
import json

from config import Config
from utils.dataset_utils import get_dataset_dir, build_datasets
from utils.model_utils import (
    build_model,
    train_two_phase,
    evaluate_model,
    save_json,
)


def train_one_architecture(arch_name, fine_tune_at, model_path, history_path,
                            train_ds, val_ds, test_ds, class_names):
    print("\n" + "=" * 70)
    print(f"MELATIH ARSITEKTUR: {arch_name.upper()}")
    print("=" * 70)

    model, base_model = build_model(arch_name, num_classes=len(class_names))
    history, training_time = train_two_phase(
        model, base_model, train_ds, val_ds, fine_tune_at, arch_name
    )

    os.makedirs(Config.MODEL_DIR, exist_ok=True)
    model.save(model_path)
    print(f"[{arch_name}] Model disimpan ke: {model_path}")

    save_json({"history": history, "training_time_seconds": training_time}, history_path)

    print(f"[{arch_name}] Mengevaluasi model pada test set...")
    eval_results = evaluate_model(model, test_ds, class_names, arch_name)
    eval_results["training_time_seconds"] = training_time

    return eval_results


def main():
    print("=" * 70)
    print("CATBREEDAI - PIPELINE TRAINING & EVALUASI")
    print("Transfer Learning: MobileNetV2 vs EfficientNetB0")
    print("=" * 70)

    # 1. Download & siapkan dataset
    dataset_dir = get_dataset_dir()

    # 2. Bangun dataset train/val/test + augmentasi
    train_ds, val_ds, test_ds, class_names = build_datasets(dataset_dir)

    # 3. Latih MobileNetV2
    mobilenet_results = train_one_architecture(
        "mobilenetv2",
        Config.FINE_TUNE_AT_MOBILENET,
        Config.MOBILENET_MODEL_PATH,
        Config.MOBILENET_HISTORY_PATH,
        train_ds, val_ds, test_ds, class_names,
    )

    # 4. Latih EfficientNetB0
    efficientnet_results = train_one_architecture(
        "efficientnetb0",
        Config.FINE_TUNE_AT_EFFICIENTNET,
        Config.EFFICIENTNET_MODEL_PATH,
        Config.EFFICIENTNET_HISTORY_PATH,
        train_ds, val_ds, test_ds, class_names,
    )

    # 5. Bandingkan & pilih model terbaik berdasarkan F1-Score (weighted)
    print("\n" + "=" * 70)
    print("RINGKASAN PERBANDINGAN")
    print("=" * 70)
    print(f"MobileNetV2   -> Acc: {mobilenet_results['accuracy']:.4f} | "
          f"F1: {mobilenet_results['f1_score']:.4f} | "
          f"Training: {mobilenet_results['training_time_seconds']:.1f}s | "
          f"Inference: {mobilenet_results['avg_inference_time_ms']:.2f}ms/img")
    print(f"EfficientNetB0-> Acc: {efficientnet_results['accuracy']:.4f} | "
          f"F1: {efficientnet_results['f1_score']:.4f} | "
          f"Training: {efficientnet_results['training_time_seconds']:.1f}s | "
          f"Inference: {efficientnet_results['avg_inference_time_ms']:.2f}ms/img")

    if mobilenet_results["f1_score"] >= efficientnet_results["f1_score"]:
        best_name = "mobilenetv2"
        best_path = Config.MOBILENET_MODEL_PATH
    else:
        best_name = "efficientnetb0"
        best_path = Config.EFFICIENTNET_MODEL_PATH

    print(f"\n>>> MODEL TERBAIK: {best_name} (disalin ke {Config.BEST_MODEL_PATH})")

    import shutil
    shutil.copy(best_path, Config.BEST_MODEL_PATH)

    with open(Config.MODEL_DIR + "/best_model_info.json", "w") as f:
        json.dump({"best_model": best_name}, f, indent=2)

    # 6. Simpan hasil perbandingan lengkap untuk dashboard Flask
    comparison_data = {
        "mobilenetv2": mobilenet_results,
        "efficientnetb0": efficientnet_results,
        "best_model": best_name,
    }
    save_json(comparison_data, Config.COMPARISON_RESULTS_PATH)

    print("\nSelesai! Jalankan `python app.py` untuk mencoba aplikasi web.")


if __name__ == "__main__":
    main()
