document.addEventListener("DOMContentLoaded", () => {
  const modalTambah = document.getElementById("modalTambah");
  const modalEdit = document.getElementById("modalEdit");
  const modalHapus = document.getElementById("modalHapus");

  function openModal(modal) {
    if (modal) modal.classList.add("open");
  }

  function closeModal(modal) {
    if (modal) modal.classList.remove("open");
  }

  const btnOpenTambah = document.getElementById("btnOpenTambah");
  if (btnOpenTambah) {
    btnOpenTambah.addEventListener("click", () => openModal(modalTambah));
  }

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-close-modal");
      closeModal(document.getElementById(targetId));
    });
  });

  document.querySelectorAll(".nb-modal-backdrop").forEach((backdrop) => {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeModal(backdrop);
    });
  });

  // Tombol Edit Dataset
  document.querySelectorAll(".btn-edit-dataset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-id");
      const judul = btn.getAttribute("data-judul");
      const kategori = btn.getAttribute("data-kategori");

      const formEdit = document.getElementById("formEditDataset");
      formEdit.action = `/admin/dataset/${id}/edit`;
      document.getElementById("editJudul").value = judul;
      document.getElementById("editKategori").value = kategori;
      document.getElementById("editGambar").value = "";

      openModal(modalEdit);
    });
  });

  // Tombol Hapus Dataset
  document.querySelectorAll(".btn-hapus-dataset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-id");
      const judul = btn.getAttribute("data-judul");

      const formHapus = document.getElementById("formHapusDataset");
      formHapus.action = `/admin/dataset/${id}/hapus`;
      document.getElementById("hapusJudulText").textContent = judul;

      openModal(modalHapus);
    });
  });
});
