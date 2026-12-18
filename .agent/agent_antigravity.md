# AGENTS.md — Sistem Deteksi Kemiripan Desain Grafis 2D (SCNN)

Instruksi ini digunakan oleh AI Agent di **Antigravity** sebagai panduan konteks proyek, arsitektur, database, hak akses, dan gaya visual agar seluruh kode yang dihasilkan konsisten dengan laporan penelitian.

## 1. Ringkasan Proyek
* **Nama Sistem:** Aplikasi Web Deteksi Kemiripan Desain Grafis 2D berbasis *Siamese Convolutional Neural Network* (SCNN) dan *Cosine Similarity*.
* **Arsitektur:** *3-Tier Architecture* (`Presentation Layer` → `Application & AI Layer` → `Data Layer`).
* **Stack Utama:**
  * **Backend & AI:** Python (Flask / FastAPI), OpenCV / Pillow untuk *preprocessing*, PyTorch / TensorFlow untuk model SCNN, dan NumPy/SciPy untuk *Cosine Similarity*.
  * **Frontend:** HTML, CSS, JavaScript (dengan gaya **Neo-Brutalism**).
  * **Database:** MySQL / MariaDB (atau SQLite untuk pengujian lokal cepat).

## 2. Aturan Aktor & Hak Akses (*Role Rules*)
* **Pengguna (*Guest Access* — Tanpa Login):**
  * **DILARANG** memaksa Pengguna melakukan registrasi atau login.
  * Dapat mengakses: Halaman Utama/Deteksi, Halaman Informasi Sistem, unggah Citra Uji & Citra Referensi, dan melihat hasil persentase kemiripan (0%–100%) serta status kemiripan.
  * **Tanpa *threshold* dinamis** di antarmuka pengguna (jangan tambahkan *slider threshold* di halaman utama).
* **Admin (Wajib Login):**
  * Harus login terlebih dahulu melalui halaman Portal Admin.
  * Dapat mengakses: Kelola Konten Data (CRUD dataset referensi: `logo`, `poster`, `ilustrasi` + ekstraksi *feature embedding*), Laporan Statistik (KPI & tabel log pengujian), serta *logout*.
  * Prasyarat sistem: Admin menyiapkan dataset referensi terlebih dahulu sebelum sistem digunakan berbasis dataset.

## 3. Skema Database Inti (Wajib 3 Tabel)
Jangan membuat tabel tambahan yang tidak diperlukan (*over-engineering*):
1. **`admin`**: `id_admin` (PK), `username` (UNIQUE), `password` (hash), `nama_lengkap`, `created_at`.
2. **`dataset_referensi`**: `id_referensi` (PK), `id_admin` (FK → `admin.id_admin`), `judul_desain`, `kategori` (`ENUM('logo','poster','ilustrasi')`), `path_gambar`, `feature_embedding` (TEXT/JSON), `tanggal_upload`.
3. **`riwayat_pengujian`**: `id_pengujian` (PK), `id_referensi` (FK nullable → `dataset_referensi.id_referensi`), `path_citra_uji`, `path_citra_referensi`, `skor_kemiripan` (DECIMAL 5,2), `status_kemiripan`, `waktu_pengujian`.

## 4. Sistem Desain UI (Neo-Brutalism)
Setiap komponen antarmuka yang dibuat **wajib** mengikuti gaya **Neo-Brutalism**:
* **Palet Warna:**
  * Latar Utama (`Warm Cream`): `#F8EFE3`
  * Aksi Utama (`Vibrant Orange`): `#FE8504`
  * Aksen Sekunder / Aktif (`Bright Yellow`): `#FED41A`
  * Status Sukses / Tambah Data (`Fresh Green`): `#39AC00`
  * Teks, Border, Shadow (`Deep Black`): `#1A1A1A`
  * Permukaan Kartu (`Pure White`): `#FFFFFF`
* **Ciri Komponen:**
  * Border tegas: `border: 2px`–`3px solid #1A1A1A`.
  * Hard shadow tanpa blur: `box-shadow: 4px 4px 0px #1A1A1A` (tombol) atau `6px 6px 0px #1A1A1A` (kartu).
  * Efek tekan (*hover/active*): `transform: translate(2px, 2px)` dengan bayangan mengecil.
  * Tipografi: `Plus Jakarta Sans` atau `Space Grotesk` (tebal untuk heading/tombol).

## 5. Daftar Halaman yang Dibangun
1. **`/` (Beranda / Deteksi Kemiripan)** — Navbar (`Beranda`, `Informasi`, `Portal Admin`), 2 kotak *drag-and-drop* (Citra Uji & Citra Referensi), tombol `Deteksi Kemiripan`, kartu hasil dengan *progress bar* & status.
2. **`/informasi`** — Panduan penggunaan (4 langkah), ketentuan format gambar (`JPG/JPEG/PNG`), penjelasan SCNN & *Cosine Similarity*.
3. **`/admin/login`** — Form *login* terpusat (`username`, `password`, tombol `Masuk`).
4. **`/admin/dashboard`** — Sidebar kiri, manajemen CRUD dataset referensi + filter kategori (`Semua`, `Logo`, `Poster`, `Ilustrasi`).
5. **`/admin/laporan`** — 3 KPI Cards (Total Dataset, Total Pengujian, Rata-rata Kemiripan) + tabel rekap log `riwayat_pengujian`.

## 6. Standar Penulisan Kode oleh Agent
* Gunakan struktur folder yang rapi dan modular (`app.py`, `templates/`, `static/`, `uploads/`, `models/`).
* Berikan validasi format file gambar (`JPG`, `JPEG`, `PNG`) dan pesan error yang ramah di UI.
* Simpan *password* admin menggunakan *hash* (misalnya `werkzeug.security`).
* Setiap selesai membuat fitur baru, pastikan tetap sinkron dengan file `use_case.md`, `role.md`, dan `design_reference.md`.