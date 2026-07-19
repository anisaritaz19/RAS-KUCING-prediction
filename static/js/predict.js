// predict.js - preview gambar yang dipilih sebelum dikirim ke server

document.addEventListener("DOMContentLoaded", () => {
  const input = document.getElementById("cat_image");
  const preview = document.getElementById("imagePreview");

  if (!input || !preview) return;

  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (!file) {
      preview.classList.add("d-none");
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      preview.src = e.target.result;
      preview.classList.remove("d-none");
    };
    reader.readAsDataURL(file);
  });

  const form = document.getElementById("predictForm");
  const submitBtn = form ? form.querySelector('button[type="submit"]') : null;

  if (form && submitBtn) {
    form.addEventListener("submit", () => {
      submitBtn.disabled = true;
      submitBtn.textContent = "Memproses...";
    });
  }
});
