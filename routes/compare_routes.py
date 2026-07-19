"""
compare_routes.py
Blueprint untuk halaman Comparison: menampilkan dashboard hasil evaluasi
MobileNetV2 vs EfficientNetB0 (accuracy, precision, recall, f1, confusion
matrix, training/inference time) dalam bentuk grafik interaktif (Chart.js).
"""

import json
import os

from flask import Blueprint, render_template

from config import Config

compare_bp = Blueprint("compare", __name__)


@compare_bp.route("/comparison")
def comparison():
    data_available = os.path.exists(Config.COMPARISON_RESULTS_PATH)
    data = None

    if data_available:
        with open(Config.COMPARISON_RESULTS_PATH) as f:
            data = json.load(f)

    return render_template(
        "comparison.html",
        data_available=data_available,
        data=data,
    )
