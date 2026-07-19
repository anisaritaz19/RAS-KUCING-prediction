// comparison.js - membangun grafik Chart.js dari data hasil evaluasi model

document.addEventListener("DOMContentLoaded", () => {
  const dataEl = document.getElementById("comparisonData");
  if (!dataEl) return;

  const data = JSON.parse(dataEl.textContent);

  const ORANGE = "#E8752C";
  const GOLD = "#B8752E";
  const BROWN = "#4A2E1F";

  Chart.defaults.font.family = "Work Sans, sans-serif";
  Chart.defaults.color = BROWN;

  // ---------- 1. Metric Comparison (Bar) ----------
  const metricCtx = document.getElementById("metricChart");
  if (metricCtx) {
    new Chart(metricCtx, {
      type: "bar",
      data: {
        labels: ["Accuracy", "Precision", "Recall", "F1-Score"],
        datasets: [
          {
            label: "MobileNetV2",
            backgroundColor: ORANGE,
            data: [
              data.mobilenetv2.accuracy * 100,
              data.mobilenetv2.precision * 100,
              data.mobilenetv2.recall * 100,
              data.mobilenetv2.f1_score * 100,
            ],
            borderRadius: 6,
          },
          {
            label: "EfficientNetB0",
            backgroundColor: GOLD,
            data: [
              data.efficientnetb0.accuracy * 100,
              data.efficientnetb0.precision * 100,
              data.efficientnetb0.recall * 100,
              data.efficientnetb0.f1_score * 100,
            ],
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        scales: { y: { beginAtZero: true, max: 100, ticks: { callback: (v) => v + "%" } } },
        plugins: { legend: { position: "bottom" } },
      },
    });
  }

  // ---------- 2. Training vs Inference Time ----------
  const timeCtx = document.getElementById("timeChart");
  if (timeCtx) {
    new Chart(timeCtx, {
      type: "bar",
      data: {
        labels: ["Training Time (s)", "Inference Time (ms/img)"],
        datasets: [
          {
            label: "MobileNetV2",
            backgroundColor: ORANGE,
            data: [data.mobilenetv2.training_time_seconds, data.mobilenetv2.avg_inference_time_ms],
            borderRadius: 6,
          },
          {
            label: "EfficientNetB0",
            backgroundColor: GOLD,
            data: [data.efficientnetb0.training_time_seconds, data.efficientnetb0.avg_inference_time_ms],
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { position: "bottom" } },
      },
    });
  }

  // ---------- 3. Confusion Matrix Heatmaps (rendered as stacked bar proxy) ----------
  function renderConfusionMatrix(canvasId, cm, classNames) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const datasets = cm.map((row, i) => ({
      label: classNames[i],
      data: row,
      backgroundColor: `rgba(232, 117, 44, ${0.25 + (i / cm.length) * 0.6})`,
    }));

    new Chart(ctx, {
      type: "bar",
      data: { labels: classNames, datasets },
      options: {
        responsive: true,
        scales: {
          x: { stacked: true, title: { display: true, text: "Prediksi" } },
          y: { stacked: true, title: { display: true, text: "Jumlah Sampel" } },
        },
        plugins: {
          legend: { display: true, position: "bottom", labels: { boxWidth: 10, font: { size: 10 } } },
          title: { display: false },
        },
      },
    });
  }

  renderConfusionMatrix(
    "cmChartMobilenet",
    data.mobilenetv2.confusion_matrix,
    data.mobilenetv2.class_names
  );
  renderConfusionMatrix(
    "cmChartEfficientnet",
    data.efficientnetb0.confusion_matrix,
    data.efficientnetb0.class_names
  );
});
