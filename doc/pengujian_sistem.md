# Dokumentasi Pengujian Sistem (Whitebox & Blackbox Testing)

Dokumen ini menyajikan hasil pengujian perangkat lunak secara menyeluruh menggunakan metode **Whitebox Testing (*Basis Path Testing*)** dan **Blackbox Testing (*Functional Testing*)** terhadap **Sistem Deteksi Kemiripan Desain Grafis 2D berbasis *Siamese Convolutional Neural Network* (SCNN) dan *Cosine Similarity***. Seluruh hasil aktual pada dokumen ini diverifikasi melalui eksekusi skrip pengujian otomatis `test_pengujian_sistem.py` (`unittest`) dan evaluasi model `evaluate_scnn.py`.

---

## 1. Lingkungan & Cakupan Pengujian

* **Bahasa & Framework:** Python `3.15.0`, Flask `3.1.3`, Flask-SQLAlchemy `3.1.1`, PyTorch `2.15.0`, OpenCV `5.1.0`, Pillow `13.0.0`.
* **Arsitektur AI:** *Siamese Convolutional Neural Network* (SCNN) kustom tanpa *pretrained* (*weight sharing*, 3 blok `Conv2d` + `InstanceNorm2d` + `Tanh` + `AvgPool2d` + *spatial pooling*, keluaran `256`-dim *L2-normalized embedding*) dan metrik *Cosine Similarity*.
* **Ambang Batas Tetap (*Backend Threshold*):** `>= 75.00%` → **`Mirip / Terindikasi Plagiarisme`**, `< 75.00%` → **`Tidak Mirip`**.
* **Skrip Pengujian Otomatis:** `test_pengujian_sistem.py` (13 unit & integration test — seluruhnya lulus `OK`).

---

## 2. Whitebox Testing (*Basis Path Testing*)

Pengujian *whitebox* dilakukan pada dua alur logika inti di *backend* berdasarkan kode sumber asli:
1. **Modul A:** Endpoint Deteksi Kemiripan `deteksi_kemiripan()` pada `routes/public_routes.py` beserta validasi file `validate_and_save_image()` pada `utils/file_handler.py`.
2. **Modul B:** Inferensi SCNN, perhitungan *Cosine Similarity*, dan klasifikasi status pada `compare_images()` serta `cosine_similarity_percent()` di `models/scnn.py`.

---

### 2.1 Modul A — Alur Endpoint Deteksi & Validasi Citra (`routes/public_routes.py`)

#### A. Flow Graph Modul A

```mermaid
flowchart TD
    N1["N1: Mulai POST /deteksi"] --> N2{"N2: DatasetReferensi kosong?"}
    N2 -->|Ya| N3["N3: Return HTTP 400 - Dataset belum tersedia"]
    N3 --> N12["N12: Selesai"]
    N2 -->|Tidak| N4{"N4: File citra_uji ada?"}
    N4 -->|Tidak| N5["N5: Return HTTP 400 - Citra Uji belum diunggah"]
    N5 --> N12
    N4 -->|Ya| N6{"N6: File citra_referensi ada?"}
    N6 -->|Tidak| N7["N7: Return HTTP 400 - Citra Referensi belum diunggah"]
    N7 --> N12
    N6 -->|Ya| N8{"N8: Validasi JPG/PNG, <= 5 MB, & Pillow valid?"}
    N8 -->|Tidak| N9["N9: Hapus file sementara & Return HTTP 400"]
    N9 --> N12
    N8 -->|Ya| N10{"N10: Inferensi SCNN & simpan DB berhasil?"}
    N10 -->|Gagal / Exception| N11["N11: Rollback DB, hapus file, & Return HTTP 500"]
    N11 --> N12
    N10 -->|Berhasil| N13["N13: Commit DB & Return HTTP 200 JSON"]
    N13 --> N12
```

#### B. Perhitungan *Cyclomatic Complexity* Modul A
* Jumlah *Node* ($N$) = **13** (`N1` s.d. `N13`)
* Jumlah *Edge* ($E$) = **17**
* Jumlah *Predicate Node* ($P$) = **5** (`N2`, `N4`, `N6`, `N8`, `N10`)

$$V(G) = E - N + 2 = 17 - 13 + 2 = 6$$

$$V(G) = P + 1 = 5 + 1 = 6$$

Berdasarkan perhitungan tersebut, terdapat **6 *Independent Path*** yang wajib diuji agar tercapai *100% Basis Path Coverage*.

#### C. Tabel *Independent Path* & *Test Case* Modul A

| ID Test | Jalur Independen (*Independent Path*) | Skenario & Input Uji | Hasil yang Diharapkan | Hasil Aktual (`unittest`) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **WB-A1** | `N1 → N2 → N3 → N12` | Database `dataset_referensi` masih kosong (`0` data), unggah 2 gambar PNG valid. | HTTP `400`, `success: false`, pesan `"Dataset referensi belum tersedia..."`. | HTTP `400`, JSON mengembalikan pesan prasyarat dataset kosong (`test_wb_a1_path_dataset_kosong`). | **Valid** |
| **WB-A2** | `N1 → N2 → N4 → N5 → N12` | Dataset tersedia (`>= 1`), hanya mengunggah `citra_referensi` tanpa `citra_uji`. | HTTP `400`, pesan `"Citra Uji belum diunggah..."`. | HTTP `400`, pesan kesalahan Citra Uji belum diunggah tampil tepat (`test_wb_a2_path_citra_uji_kosong`). | **Valid** |
| **WB-A3** | `N1 → N2 → N4 → N6 → N7 → N12` | Dataset tersedia, hanya mengunggah `citra_uji` tanpa `citra_referensi`. | HTTP `400`, pesan `"Citra Referensi belum diunggah..."`. | HTTP `400`, pesan kesalahan Citra Referensi belum diunggah tampil tepat (`test_wb_a3_path_citra_referensi_kosong`). | **Valid** |
| **WB-A4** | `N1 → N2 → N4 → N6 → N8 → N9 → N12` | Mengunggah `dokumen.txt` (non-gambar) sebagai Citra Uji dan PNG valid sebagai Referensi. | HTTP `400`, pesan `"Format file tidak didukung..."`, file sementara dibersihkan. | HTTP `400`, validasi menolak file non-JPG/PNG (`test_wb_a4_path_validasi_file_gagal`). | **Valid** |
| **WB-A5** | `N1 → N2 → N4 → N6 → N8 → N10 → N11 → N12` | Simulasi *exception* (`RuntimeError`) pada `SCNNService.compare_images()`. | HTTP `500`, `db.session.rollback()`, file upload dihapus, tidak ada baris tersimpan di `riwayat_pengujian`. | HTTP `500`, `RiwayatPengujian.query.count() == 0` (`test_wb_a5_path_exception_scnn`). | **Valid** |
| **WB-A6** | `N1 → N2 → N4 → N6 → N8 → N10 → N13 → N12` | Dataset tersedia, unggah 2 citra PNG valid identik. | HTTP `200`, skor `>= 99.9%`, status `"Mirip / Terindikasi Plagiarisme"`, log tersimpan di `riwayat_pengujian`. | HTTP `200`, skor `100.00%`, 1 baris log tercatat di DB (`test_wb_a6_path_deteksi_sukses`). | **Valid** |

---

### 2.2 Modul B — Inferensi SCNN, *Cosine Similarity*, & Klasifikasi Status (`models/scnn.py`)

#### A. Flow Graph Modul B

```mermaid
flowchart TD
    M1["M1: Mulai compare_images(path_uji, path_referensi, threshold=75.0)"] --> M2["M2: Preprocessing 224x224 RGB [-1..1] & Forward Pass SiameseCNN Kustom (Weight Sharing)"]
    M2 --> M3{"M3: norm_a == 0 atau norm_b == 0?"}
    M3 -->|Ya| M4["M4: skor = 0.0"]
    M4 --> M6{"M6: skor >= 75.0?"}
    M3 -->|Tidak| M5["M5: Hitung dot/(norm_a*norm_b), clamp 0..1, konversi persen 0..100"]
    M5 --> M6
    M6 -->|Ya| M7["M7: status = Mirip / Terindikasi Plagiarisme, is_mirip = True"]
    M7 --> M9["M9: Return dict hasil"]
    M6 -->|Tidak| M8["M8: status = Tidak Mirip, is_mirip = False"]
    M8 --> M9
```

#### B. Perhitungan *Cyclomatic Complexity* Modul B
* Jumlah *Node* ($N$) = **9** (`M1` s.d. `M9`)
* Jumlah *Edge* ($E$) = **10**
* Jumlah *Predicate Node* ($P$) = **2** (`M3`, `M6`)

$$V(G) = E - N + 2 = 10 - 9 + 2 = 3$$

$$V(G) = P + 1 = 2 + 1 = 3$$

Terdapat **3 *Independent Path*** yang wajib dieksekusi.

#### C. Tabel *Independent Path* & *Test Case* Modul B

| ID Test | Jalur Independen (*Independent Path*) | Skenario & Input Uji | Hasil yang Diharapkan | Hasil Aktual (`unittest`) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **WB-B1** | `M1 → M2 → M3 → M4 → M6 → M8 → M9` | Memanggil `cosine_similarity_percent([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])` (vektor nol). | Tidak terjadi *ZeroDivisionError*, mengembalikan `0.0`. | Mengembalikan `0.0` dengan aman (`test_wb_b1_path_norm_nol`). | **Valid** |
| **WB-B2** | `M1 → M2 → M3 → M5 → M6 → M7 → M9` | Membandingkan citra logo dengan versi modifikasi ringannya (`logo` vs `logo_mod`). | Skor `>= 75.0%`, `is_mirip = True`, status `"Mirip / Terindikasi Plagiarisme"`. | Skor `>= 75.0%`, `is_mirip = True`, status `"Mirip / Terindikasi Plagiarisme"` (`test_wb_b2_path_skor_mirip_diatas_threshold`). | **Valid** |
| **WB-B3** | `M1 → M2 → M3 → M5 → M6 → M8 → M9` | Membandingkan dua desain grafis berbeda (`logo.png` vs `poster.jpg`). | Skor `< 75.0%`, `is_mirip = False`, status `"Tidak Mirip"`. | Skor `< 75.0%`, `is_mirip = False`, status `"Tidak Mirip"` (`test_wb_b3_path_skor_tidak_mirip_dibawah_threshold`). | **Valid** |

#### D. Kesimpulan Whitebox Testing
Seluruh **9 jalur independen** (6 jalur pada Modul A dan 3 jalur pada Modul B) telah dieksekusi secara otomatis dan seluruhnya menghasilkan status **Valid** tanpa error (*100% Basis Path Coverage*). Tidak ditemukan *dead code*, kegagalan penanganan pembagian nol, maupun kebocoran transaksi database saat terjadi *exception*.

---

## 3. Blackbox Testing (*Functional Testing*)

Pengujian *blackbox* menguji seluruh fitur fungsional dari perspektif antarmuka dan respons sistem sesuai peran aktor pada `doc/role.md` dan `doc/use_case_sistem.md`.

### 3.1 Pengujian Fitur Pengguna (*Guest Access* — Tanpa Login)

| No | Fitur/Skenario | Input | Hasil yang Diharapkan | Hasil Aktual | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | Akses Halaman Beranda tanpa login (saat dataset kosong) | Request `GET /` tanpa sesi login | Halaman Beranda tampil (`HTTP 200`), muncul peringatan `"Dataset Referensi Belum Tersedia"`, tanpa form login dan tanpa *slider threshold*. | Halaman Beranda tampil (`HTTP 200`) beserta banner peringatan prasyarat dataset kosong (`BB-01`). | **Valid** |
| 2 | Akses Halaman Informasi Sistem | Request `GET /informasi` tanpa sesi login | Halaman menampilkan 4 langkah penggunaan, ketentuan format citra, serta penjelasan metode **Siamese CNN (SCNN)** & **Cosine Similarity**. | Halaman Informasi tampil lengkap (`HTTP 200`) dengan seluruh bagian panduan & metode (`BB-02`). | **Valid** |
| 3 | Deteksi Kemiripan dengan format file tidak didukung | Unggah `dokumen.txt` pada Citra Uji dan PNG valid pada Citra Referensi | Sistem menolak permintaan (`HTTP 400`) dan menampilkan pesan peringatan format hanya `JPG, JPEG, PNG`. | Sistem mengembalikan `HTTP 400` dengan pesan `"Format file tidak didukung..."` (`WB-A4`). | **Valid** |
| 4 | Deteksi Kemiripan dengan hanya 1 gambar | Unggah Citra Uji saja tanpa Citra Referensi | Sistem menolak permintaan (`HTTP 400`) dan meminta pengguna mengunggah kedua citra. | Sistem mengembalikan `HTTP 400` dengan pesan `"Citra Referensi belum diunggah..."` (`WB-A3`). | **Valid** |
| 5 | Deteksi Kemiripan — Pasangan Mirip / Modifikasi Ringan (`>= 75%`) | Unggah citra logo & versi modifikasi ringannya (`POST /deteksi`) | Sistem memproses SCNN, menampilkan skor `>= 75%`, status **`Mirip / Terindikasi Plagiarisme`**, dan mencatat log ke `riwayat_pengujian`. | `HTTP 200`, skor `>= 75%`, status **`Mirip / Terindikasi Plagiarisme`**, dan log tercatat (`BB-12`). | **Valid** |
| 6 | Deteksi Kemiripan — Pasangan Tidak Mirip (`< 75%`) | Unggah citra logo & citra poster berbeda (`POST /deteksi`) | Sistem memproses SCNN, menampilkan skor `< 75%`, status **`Tidak Mirip`**, dan mencatat log ke `riwayat_pengujian`. | `HTTP 200`, skor `< 75%`, status **`Tidak Mirip`**, dan log tercatat (`BB-13`). | **Valid** |

---

### 3.2 Pengujian Fitur Admin (Terautentikasi — Wajib Login)

| No | Fitur/Skenario | Input | Hasil yang Diharapkan | Hasil Aktual | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 7 | Proteksi akses halaman Admin tanpa login | Request `GET /admin/dashboard` tanpa sesi login | Sistem menolak akses langsung dan mengalihkan (*redirect* `HTTP 302`) ke `/admin/login`. | Redirect `HTTP 302` ke `/admin/login` berhasil diterapkan oleh `@admin_required` (`BB-03`). | **Valid** |
| 8 | Login Admin dengan kredensial salah | `POST /admin/login` (`username: admin`, `password: salah`) | Login ditolak, tetap di halaman login dengan pesan kesalahan `"Username atau password tidak sesuai"`. | Login ditolak dan pesan error ramah tampil pada halaman login (`BB-04`). | **Valid** |
| 9 | Login Admin dengan kredensial benar | `POST /admin/login` (`username: admin`, `password: admin123`) | Autentikasi berhasil, sesi Admin terbentuk, diarahkan ke `/admin/dashboard`. | Redirect berhasil ke halaman **Kelola Dataset Referensi** (`HTTP 200`) (`BB-05`). | **Valid** |
| 10 | Tambah Dataset Referensi (`Logo`, `Poster`, `Ilustrasi`) | `POST /admin/dataset/tambah` dengan judul, kategori (`logo`/`poster`/`ilustrasi`), & file JPG/PNG valid | Data tersimpan di `dataset_referensi`, file tersimpan di `uploads/referensi/`, dan `feature_embedding` SCNN (256-dim JSON) terekstrak otomatis. | Ketiga kategori berhasil tersimpan beserta *feature embedding* 256 dimensi dan tampil di tabel (`BB-07`). | **Valid** |
| 11 | Tambah Dataset Referensi dengan file tidak valid | `POST /admin/dataset/tambah` dengan file `test.pdf` | Unggahan ditolak dan muncul pesan `"Format file tidak didukung"`. | File PDF ditolak dan pesan peringatan tampil (`BB-08`). | **Valid** |
| 12 | Filter Kategori Dataset Referensi | `GET /admin/dashboard?kategori=poster` | Tabel hanya menampilkan citra referensi berkategori `poster`. | Hanya data `"Poster Seminar"` yang tampil; kategori lain tersaring (`BB-09`). | **Valid** |
| 13 | Edit Dataset Referensi | `POST /admin/dataset/<id>/edit` mengubah judul menjadi `"Logo Nusantara Updated"` | Perubahan metadata tersimpan di database dan tampil pada tabel dashboard. | Judul terbarui menjadi `"Logo Nusantara Updated"` pada tabel (`BB-10`). | **Valid** |
| 14 | Hapus Dataset Referensi | `POST /admin/dataset/<id>/hapus` pada item `"Poster Seminar"` | Data terhapus dari tabel `dataset_referensi` dan file gambar dihapus dari penyimpanan. | Data `"Poster Seminar"` berhasil dihapus dari tabel & disk (`BB-11`). | **Valid** |
| 15 | Halaman Laporan Statistik & 3 KPI Cards | `GET /admin/laporan` setelah 2 pengujian Pengguna | Menampilkan 3 KPI (**Total Dataset Referensi**, **Total Pengujian Pengguna**, **Rata-rata Kemiripan**) dan tabel log `riwayat_pengujian`. | `HTTP 200`, tampil `1 Citra`, `2 Pengecekan`, serta kedua baris status (`Mirip` & `Tidak Mirip`) (`BB-14`, `BB-15`). | **Valid** |
| 16 | Logout Admin | `POST /admin/logout` lalu mencoba `GET /admin/dashboard` | Sesi Admin dihapus, diarahkan ke `/admin/login`, dan akses kembali ke dashboard terkunci (`HTTP 302`). | Logout berhasil dan akses ulang ke `/admin/dashboard` dikembalikan ke `/admin/login` (`BB-06`). | **Valid** |

---

## 4. Ringkasan Eksekusi Pengujian Otomatis & Evaluasi Model

### 4.1 Hasil Eksekusi `test_pengujian_sistem.py`
Perintah eksekusi:
```powershell
.\venv\Scripts\python.exe test_pengujian_sistem.py
```
Ringkasan hasil:
* **Total Test Case Otomatis:** `13` (`9` Whitebox Basis Path + `4` suite gabungan 16 skenario Blackbox)
* **Hasil:** **`Ran 13 tests — OK`** (`100%` lulus, `0` failure, `0` error).

### 4.2 Hasil Evaluasi Akurasi Model SCNN Kustom Tanpa *Pretrained* (`evaluate_scnn.py`)
Pengujian pada **72 pasangan citra asli** dari `dataset/` (`36` pasangan positif dengan variasi *resize*, rotasi ringan, perubahan *hue*/warna, dan inversi latar; `36` pasangan negatif berbeda) dengan *threshold* `75.0%`:

| Metrik Evaluasi | Hasil |
| :--- | :---: |
| **Accuracy** | **75.00%** |
| **Precision** | **90.91%** |
| **Recall** | **55.56%** |
| **F1-Score** | **68.97%** |
| **Rata-rata Skor Pasangan Positif (Semua)** | **63.08%** *(`resize_compress` 99.97%, `rotate_light` 96.12%, `color_shift` 56.21%, `invert_bg` 0.00%)* |
| **Rata-rata Skor Pasangan Negatif (Berbeda)** | **24.96%** |
