"""
compare.py
Script standalone untuk menghasilkan visualisasi perbandingan MobileNetV2
vs EfficientNetB0 dari file hasil evaluasi (results/comparison_results.json)
yang sudah dibuat oleh train.py.

Berguna jika Anda ingin membuat ulang grafik (mis. untuk laporan/jurnal)
tanpa perlu melatih ulang model dari awal.

Jalankan dengan:
    python compare.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")  # backend non-interaktif, aman untuk server/headless
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from config import Config


def load_comparison_data() -> dict:
    if not os.path.exists(Config.COMPARISON_RESULTS_PATH):
        raise FileNotFoundError(
            "File comparison_results.json belum ada. Jalankan `python train.py` terlebih dahulu."
        )
    with open(Config.COMPARISON_RESULTS_PATH) as f:
        return json.load(f)


def plot_metric_comparison(data: dict, out_path: str):
    """Bar chart perbandingan Accuracy, Precision, Recall, F1-Score."""
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    mobilenet_vals = [data["mobilenetv2"][m] for m in metrics]
    efficientnet_vals = [data["efficientnetb0"][m] for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - width / 2, mobilenet_vals, width, label="MobileNetV2", color="#E07A3F")
    ax.bar(x + width / 2, efficientnet_vals, width, label="EfficientNetB0", color="#C98A3D")

    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Metrik Evaluasi Model")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[compare.py] Grafik metrik disimpan: {out_path}")


def plot_confusion_matrix(cm, class_names, model_label, out_path):
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Oranges",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {model_label}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[compare.py] Confusion matrix disimpan: {out_path}")


def plot_training_inference_time(data: dict, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    models = ["MobileNetV2", "EfficientNetB0"]
    train_times = [
        data["mobilenetv2"]["training_time_seconds"],
        data["efficientnetb0"]["training_time_seconds"],
    ]
    infer_times = [
        data["mobilenetv2"]["avg_inference_time_ms"],
        data["efficientnetb0"]["avg_inference_time_ms"],
    ]

    axes[0].bar(models, train_times, color=["#E07A3F", "#C98A3D"])
    axes[0].set_title("Waktu Training (detik)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(models, infer_times, color=["#E07A3F", "#C98A3D"])
    axes[1].set_title("Waktu Inference Rata-rata (ms/gambar)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[compare.py] Grafik waktu disimpan: {out_path}")


def main():
    data = load_comparison_data()
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)

    plot_metric_comparison(data, os.path.join(Config.RESULTS_DIR, "metric_comparison.png"))

    plot_confusion_matrix(
        np.array(data["mobilenetv2"]["confusion_matrix"]),
        data["mobilenetv2"]["class_names"],
        "MobileNetV2",
        os.path.join(Config.RESULTS_DIR, "confusion_matrix_mobilenetv2.png"),
    )
    plot_confusion_matrix(
        np.array(data["efficientnetb0"]["confusion_matrix"]),
        data["efficientnetb0"]["class_names"],
        "EfficientNetB0",
        os.path.join(Config.RESULTS_DIR, "confusion_matrix_efficientnetb0.png"),
    )

    plot_training_inference_time(data, os.path.join(Config.RESULTS_DIR, "time_comparison.png"))

    print(f"\nModel terbaik menurut F1-Score: {data['best_model']}")
    print("Semua grafik tersimpan di folder results/.")


if __name__ == "__main__":
    main()
