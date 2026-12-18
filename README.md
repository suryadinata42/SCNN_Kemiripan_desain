# Sistem Deteksi Kemiripan Desain Grafis 2D (Siamese CNN & Cosine Similarity)

Aplikasi web untuk mendeteksi tingkat kemiripan visual desain grafis 2D (**Logo**, **Poster**, dan **Ilustrasi**) menggunakan arsitektur **Siamese Convolutional Neural Network (SCNN)** kustom (256 dimensi, tanpa *pretrained*) dan metrik **Cosine Similarity**.

---

## Fitur Utama

* **Pengguna (*Guest* — Tanpa Login):**
  * Mengunggah **Citra Uji** dan **Citra Referensi** (`JPG`, `JPEG`, `PNG`, maks. `5 MB`).
  * Melihat skor kemiripan (`0%–100%`) beserta status (**`Mirip / Terindikasi Plagiarisme`** jika `>= 75%`, **`Tidak Mirip`** jika `< 75%`).
  * Membaca panduan penggunaan dan penjelasan metode pada halaman **Informasi**.
* **Admin (Wajib Login):**
  * Mengelola dataset citra referensi (**CRUD** kategori `logo`, `poster`, `ilustrasi`) dengan ekstraksi *feature embedding* SCNN otomatis.
  * Memantau **Laporan Statistik** (Total Dataset, Total Pengujian, Rata-rata Kemiripan, dan rekap riwayat pengujian).

---

## Teknologi

* **Backend & AI:** Python, Flask, Flask-SQLAlchemy, PyTorch, OpenCV, Pillow, NumPy, scikit-learn
* **Database:** SQLite (default lokal) atau MySQL/MariaDB via `DATABASE_URL` di `.env` (3 tabel inti: `admin`, `dataset_referensi`, `riwayat_pengujian`)
* **Frontend:** HTML, CSS (Neo-Brutalism), JavaScript

---

## Cara Menjalankan di Lokal (Windows PowerShell)

1. **Clone repositori:**
   ```powershell
   git clone https://github.com/suryadinata42/SCNN_Kemiripan_desain.git
   cd SCNN_Kemiripan_desain
   ```

2. **Buat dan aktifkan *virtual environment*:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install pustaka yang dibutuhkan:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **(Opsional) Konfigurasi Database MySQL/Laragon:**
   * Secara default aplikasi langsung menggunakan **SQLite** (`instance/tatatulis.db`) tanpa konfigurasi tambahan.
   * Jika ingin menggunakan MySQL/Laragon, salin `.env.example` menjadi `.env` lalu aktifkan baris `DATABASE_URL`.

5. **Seed dataset referensi awal (opsional, disarankan):**
   ```powershell
   python seed_dataset.py
   ```
   *(Skrip ini membaca gambar dari `dataset/Logo`, `dataset/Poster`, dan `dataset/Ilustrasi`, lalu mengekstrak *feature embedding* SCNN ke database.)*

6. **Jalankan server aplikasi:**
   ```powershell
   python app.py
   ```

---

## Akses Aplikasi

* **Beranda (Pengguna / *Guest*):** `http://127.0.0.1:5000/`
* **Informasi Sistem:** `http://127.0.0.1:5000/informasi`
* **Portal Admin:** `http://127.0.0.1:5000/admin/login`
  * **Username default:** `admin`
  * **Password default:** `admin123`

> **Catatan:** Sesuai alur sistem, pastikan minimal 1 data referensi sudah tersedia di database (melalui `seed_dataset.py` atau unggah manual dari Dashboard Admin) agar fitur deteksi di halaman Beranda aktif.

---

## Pengujian & Evaluasi

* **Whitebox & Blackbox Testing Otomatis (`unittest`):**
  ```powershell
  python test_pengujian_sistem.py
  ```
* **Evaluasi Metrik Model SCNN (Accuracy, Precision, Recall, F1-Score):**
  ```powershell
  python evaluate_scnn.py
  ```

---

## Struktur Folder Ringkas

```text
├── app.py                   # Entry point aplikasi Flask
├── config.py                # Konfigurasi app, DB, upload, dan threshold
├── models/
│   ├── database.py          # Skema 3 tabel inti (admin, dataset_referensi, riwayat_pengujian)
│   └── scnn.py              # Arsitektur Siamese CNN kustom (256-dim) & Cosine Similarity
├── routes/                  # Blueprint publik & admin
├── utils/                   # Autentikasi admin & validasi file gambar
├── templates/ & static/     # Antarmuka web Neo-Brutalism (5 halaman)
├── dataset/                 # Dataset citra referensi (Logo, Poster, Ilustrasi)
├── seed_dataset.py          # Skrip seeding dataset otomatis
├── evaluate_scnn.py         # Skrip evaluasi akurasi model
├── test_pengujian_sistem.py # Suite pengujian otomatis Whitebox & Blackbox
└── doc/                     # Dokumentasi sistem, wireframe, dan hasil pengujian
```
