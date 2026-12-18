document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("deteksiForm");
  if (!form) return;

  const btnDeteksi = document.getElementById("btnDeteksi");
  const alertBox = document.getElementById("deteksiAlert");
  const resultCard = document.getElementById("resultCard");
  const resultIconBox = document.getElementById("resultIconBox");
  const resultPercent = document.getElementById("resultPercent");
  const resultBar = document.getElementById("resultBar");
  const resultTextScore = document.getElementById("resultTextScore");
  const resultStatusBadge = document.getElementById("resultStatusBadge");
  const resultTimestamp = document.getElementById("resultTimestamp");

  const ALLOWED_TYPES = ["image/jpeg", "image/png"];
  const MAX_BYTES = 5 * 1024 * 1024;

  function showAlert(message, type = "danger") {
    alertBox.className = `nb-alert nb-alert-${type}`;
    alertBox.innerHTML = `<span>${message}</span>`;
    alertBox.style.display = "flex";
  }

  function hideAlert() {
    alertBox.style.display = "none";
    alertBox.innerHTML = "";
  }

  function setupDropzone(zoneId, inputId, previewImgId, nameId, sizeId, clearBtnId) {
    const zone = document.getElementById(zoneId);
    const input = document.getElementById(inputId);
    const previewImg = document.getElementById(previewImgId);
    const nameEl = document.getElementById(nameId);
    const sizeEl = document.getElementById(sizeId);
    const clearBtn = document.getElementById(clearBtnId);

    function handleFile(file) {
      hideAlert();
      if (!file) return;

      const ext = file.name.split(".").pop().toLowerCase();
      if (!ALLOWED_TYPES.includes(file.type) && !["jpg", "jpeg", "png"].includes(ext)) {
        showAlert("Format file tidak didukung. Gunakan format JPG, JPEG, atau PNG.", "danger");
        input.value = "";
        return;
      }

      if (file.size > MAX_BYTES) {
        showAlert("Ukuran file melebihi batas maksimal 5 MB.", "danger");
        input.value = "";
        return;
      }

      const reader = new FileReader();
      reader.onload = (e) => {
        previewImg.src = e.target.result;
        const kb = (file.size / 1024).toFixed(1);
        nameEl.textContent = file.name;
        nameEl.title = file.name;
        sizeEl.textContent = `(${kb} KB)`;
        zone.classList.add("has-file");
      };
      reader.readAsDataURL(file);
    }

    zone.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      input.click();
    });

    input.addEventListener("change", () => {
      if (input.files && input.files[0]) {
        handleFile(input.files[0]);
      }
    });

    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("dragover");
    });

    zone.addEventListener("dragleave", () => {
      zone.classList.remove("dragover");
    });

    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        const dt = new DataTransfer();
        dt.items.add(e.dataTransfer.files[0]);
        input.files = dt.files;
        handleFile(e.dataTransfer.files[0]);
      }
    });

    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      input.value = "";
      input.click();
    });
  }

  setupDropzone("dropzoneUji", "inputCitraUji", "previewUji", "metaUjiName", "metaUjiSize", "clearUji");
  setupDropzone("dropzoneRef", "inputCitraRef", "previewRef", "metaRefName", "metaRefSize", "clearRef");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideAlert();

    const fileUji = document.getElementById("inputCitraUji").files[0];
    const fileRef = document.getElementById("inputCitraRef").files[0];

    if (!fileUji || !fileRef) {
      showAlert("Mohon unggah kedua gambar (Citra Uji dan Citra Referensi) terlebih dahulu.", "warning");
      return;
    }

    const originalHTML = btnDeteksi.innerHTML;
    btnDeteksi.disabled = true;
    btnDeteksi.textContent = "Memproses Ekstraksi SCNN...";

    const formData = new FormData();
    formData.append("citra_uji", fileUji);
    formData.append("citra_referensi", fileRef);

    try {
      const response = await fetch("/deteksi", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();
      if (!response.ok || !payload.success) {
        showAlert(payload.message || "Gagal memproses deteksi kemiripan.", "danger");
        resultCard.classList.remove("visible");
        return;
      }

      const data = payload.data;
      resultPercent.textContent = data.skor_formatted;
      resultTextScore.textContent = `Skor Cosine Similarity: ${data.skor_formatted}`;
      resultTimestamp.textContent = `Waktu Pengujian: ${data.waktu_pengujian}`;

      resultBar.classList.remove("bar-safe", "bar-high");
      resultBar.classList.add(data.is_mirip ? "bar-high" : "bar-safe");
      resultBar.style.width = "0%";

      // Ikon besar ekspresif di kotak hasil
      const bigIconMirip = `
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#1A1A1A" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" fill="#FED41A"></path>
          <line x1="12" y1="9" x2="12" y2="13"></line>
          <line x1="12" y1="17" x2="12.01" y2="17"></line>
        </svg>`;
      const bigIconAman = `
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
          <polyline points="9 12 11.2 14.2 15.5 9.8"></polyline>
        </svg>`;

      resultIconBox.classList.remove("is-safe", "is-high");
      resultIconBox.classList.add(data.is_mirip ? "is-high" : "is-safe");
      resultIconBox.innerHTML = data.is_mirip ? bigIconMirip : bigIconAman;

      // Ikon kecil di samping label status
      const smallIconMirip = `
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#1A1A1A" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
          <line x1="12" y1="9" x2="12" y2="13"></line>
          <line x1="12" y1="17" x2="12.01" y2="17"></line>
        </svg>`;
      const smallIconAman = `
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <circle cx="12" cy="12" r="9"></circle>
          <polyline points="8.5 12.5 11 15 15.5 9.5"></polyline>
        </svg>`;

      resultStatusBadge.className = "nb-badge " + (data.is_mirip ? "nb-badge-orange" : "nb-badge-green");
      resultStatusBadge.innerHTML = `${data.is_mirip ? smallIconMirip : smallIconAman}<span>${data.status_kemiripan}</span>`;

      resultCard.classList.add("visible");
      requestAnimationFrame(() => {
        resultBar.style.width = `${Math.max(4, Math.min(100, data.skor_kemiripan))}%`;
        const rect = resultCard.getBoundingClientRect();
        if (rect.bottom > window.innerHeight || rect.top < 0) {
          resultCard.scrollIntoView({ behavior: "smooth", block: "end" });
        }
      });
    } catch (err) {
      showAlert("Terjadi gangguan koneksi ke server saat memproses citra. Silakan coba ulang.", "danger");
    } finally {
      btnDeteksi.disabled = false;
      btnDeteksi.innerHTML = originalHTML;
    }
  });
});
