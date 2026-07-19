// main.js - perilaku umum di seluruh halaman CatBreedAI

document.addEventListener("DOMContentLoaded", () => {
  // Auto-dismiss alert flash message setelah beberapa detik
  const alerts = document.querySelectorAll(".cat-alert");
  alerts.forEach((alertEl) => {
    setTimeout(() => {
      const bsAlert = bootstrap.Alert.getOrCreateInstance(alertEl);
      if (bsAlert) bsAlert.close();
    }, 6000);
  });
});
