# Perhitungan Manual Pengujian Sistem

Dokumen ini memuat penelusuran ulang dan perhitungan manual untuk keperluan **Tata Tulis Ilmiah / Laporan Skripsi** yang disusun langsung berdasarkan kode sumber aktif pada proyek **Sistem Deteksi Kemiripan Desain Grafis 2D berbasis *Siamese Convolutional Neural Network* (SCNN) dan *Cosine Similarity***:

* `routes/public_routes.py` — fungsi `deteksi_kemiripan()` (baris 40–141)
* `utils/file_handler.py` — fungsi `validate_and_save_image()` (baris 18–59)
* `models/scnn.py` — fungsi `compare_images()` (baris 144–167) dan `cosine_similarity_percent()` (baris 128–142)
* `evaluate_scnn.py` + `dataset/` — evaluasi pada 72 pasangan citra uji (36 positif, 36 negatif, *threshold* `75.0%`)

---

## 1. Basis Path Testing - Modul A

Modul A menelusuri alur kontrol pada *endpoint* **`deteksi_kemiripan()`** (`routes/public_routes.py`) beserta fungsi validasi unggahan **`validate_and_save_image()`** (`utils/file_handler.py`).

### 1.1 Perbandingan dengan Dokumentasi Lama (Catatan Perubahan)

> **Catatan Perbedaan dengan Dokumen Lama (`N=13, E=17, P=5, V(G)=6`):**
> Berdasarkan penelusuran langsung pada kode sumber asli `routes/public_routes.py`, hasil *Cyclomatic Complexity* pada `deteksi_kemiripan()` berubah menjadi **$N = 15, E = 20, P = 6, V(G) = 7$**.
>
> **Penyebab perubahan:** Pada dokumen lama, pengecekan hasil validasi Citra Uji (`if err_uji:`, baris 88) dan Citra Referensi (`if err_ref:`, baris 94) digabung menjadi 1 node keputusan. Padahal pada kode sumber aktual, keduanya adalah **dua percabangan terpisah** yang memiliki perlakuan berbeda—khususnya pada cabang `if err_ref:` (baris 94–96) yang wajib memanggil `delete_uploaded_file(upload_root, rel_uji)` untuk menghapus file Citra Uji yang sudah terlanjur tersimpan sebelum mengembalikan HTTP `400`.
>
> Selain itu, fungsi pembantu `validate_and_save_image()` di `utils/file_handler.py` juga memiliki **5 percabangan internal tersendiri** ($N = 13, E = 17, P = 5, V(G) = 6$) yang dijabarkan secara terpisah pada Sub-Bagian **1.3** agar seluruh alur logika terdokumentasi secara utuh dan dapat diverifikasi baris demi baris.

---

### 1.2 Alur Kontrol Utama: `deteksi_kemiripan()` (`routes/public_routes.py`)

#### A. Pemetaan Node ke Baris Kode Sumber
* **N1** (baris 40): Mulai eksekusi `POST /deteksi` (`deteksi_kemiripan()`).
* **N2** (baris 42): *Predicate* — `if DatasetReferensi.query.count() == 0:`
* **N3** (baris 43–54): Return JSON HTTP `400` (`"Dataset referensi belum tersedia..."`).
* **N4** (baris 56–59): Ambil `citra_uji` & `citra_referensi`, lalu *Predicate* — `if not citra_uji or not citra_uji.filename:`
* **N5** (baris 60–68): Return JSON HTTP `400` (`"Citra Uji belum diunggah..."`).
* **N6** (baris 70): *Predicate* — `if not citra_referensi or not citra_referensi.filename:`
* **N7** (baris 71–79): Return JSON HTTP `400` (`"Citra Referensi belum diunggah..."`).
* **N8** (baris 85–88): Panggil `validate_and_save_image(citra_uji, ...)`, lalu *Predicate* — `if err_uji:`
* **N9** (baris 89): Return JSON HTTP `400` (`"Citra Uji: {err_uji}"`).
* **N10** (baris 91–94): Panggil `validate_and_save_image(citra_referensi, ...)`, lalu *Predicate* — `if err_ref:`
* **N11** (baris 95–96): Hapus file `rel_uji` (`delete_uploaded_file`) dan Return JSON HTTP `400` (`"Citra Referensi: {err_ref}"`).
* **N12** (baris 98–112): *Predicate* (`try ... except Exception`) — Jalankan `scnn.compare_images(abs_uji, abs_ref, threshold)` dan simpan `RiwayatPengujian` ke database.
* **N13** (baris 129–141): Blok `except Exception:` — `db.session.rollback()`, hapus `rel_uji` & `rel_ref`, lalu Return JSON HTTP `500`.
* **N14** (baris 112–128): `db.session.commit()` berhasil dan Return JSON HTTP `200` (skor, status, URL pratinjau, waktu pengujian).
* **N15**: Selesai (akhir fungsi `deteksi_kemiripan()`).

#### B. Flow Graph Mermaid — `deteksi_kemiripan()`

```mermaid
flowchart TD
    N1["N1: Mulai POST /deteksi"] --> N2{"N2: DatasetReferensi kosong? (baris 42)"}
    N2 -->|Ya| N3["N3: Return HTTP 400 - Dataset belum tersedia"]
    N3 --> N15["N15: Selesai"]
    N2 -->|Tidak| N4{"N4: citra_uji kosong? (baris 59)"}
    N4 -->|Ya| N5["N5: Return HTTP 400 - Citra Uji belum diunggah"]
    N5 --> N15
    N4 -->|Tidak| N6{"N6: citra_referensi kosong? (baris 70)"}
    N6 -->|Ya| N7["N7: Return HTTP 400 - Citra Referensi belum diunggah"]
    N7 --> N15
    N6 -->|Tidak| N8{"N8: Validasi citra_uji err_uji ada? (baris 88)"}
    N8 -->|Ya| N9["N9: Return HTTP 400 - Error Citra Uji"]
    N9 --> N15
    N8 -->|Tidak| N10{"N10: Validasi citra_referensi err_ref ada? (baris 94)"}
    N10 -->|Ya| N11["N11: Hapus rel_uji & Return HTTP 400 - Error Citra Referensi"]
    N11 --> N15
    N10 -->|Tidak| N12{"N12: try Inferensi SCNN & simpan DB berhasil? (baris 98)"}
    N12 -->|Gagal / Exception| N13["N13: Rollback DB, hapus file, & Return HTTP 500"]
    N13 --> N15
    N12 -->|Berhasil| N14["N14: Commit DB & Return HTTP 200 JSON"]
    N14 --> N15
```

#### C. Perhitungan Manual *Cyclomatic Complexity* — `deteksi_kemiripan()`

1. **Jumlah Node ($N$):**
   `N1, N2, N3, N4, N5, N6, N7, N8, N9, N10, N11, N12, N13, N14, N15`
   $$N = 15$$

2. **Jumlah Edge ($E$):**
   Daftar seluruh *edge* (panah transisi):
   1. `N1 → N2`
   2. `N2 → N3`
   3. `N3 → N15`
   4. `N2 → N4`
   5. `N4 → N5`
   6. `N5 → N15`
   7. `N4 → N6`
   8. `N6 → N7`
   9. `N7 → N15`
   10. `N6 → N8`
   11. `N8 → N9`
   12. `N9 → N15`
   13. `N8 → N10`
   14. `N10 → N11`
   15. `N11 → N15`
   16. `N10 → N12`
   17. `N12 → N13`
   18. `N13 → N15`
   19. `N12 → N14`
   20. `N14 → N15`
   $$E = 20$$

3. **Jumlah Predicate Node ($P$):**
   Node yang memiliki cabang keputusan (*out-degree* = 2): **`N2`, `N4`, `N6`, `N8`, `N10`, `N12`**.
   $$P = 6$$

4. **Perhitungan Rumus 1 ($V(G) = E - N + 2$):**
   $$V(G) = E - N + 2 = 20 - 15 + 2 = 7$$

5. **Perhitungan Rumus 2 ($V(G) = P + 1$) sebagai *Cross-Check*:**
   $$V(G) = P + 1 = 6 + 1 = 7$$

   Kedua rumus menghasilkan nilai identik **$V(G) = 7$**, sehingga terdapat **7 *Independent Path***.

#### D. Daftar *Independent Path* — `deteksi_kemiripan()` ($V(G) = 7$)

1. **Path 1:** `N1 → N2 → N3 → N15` *(Dataset referensi masih kosong → HTTP 400)*
2. **Path 2:** `N1 → N2 → N4 → N5 → N15` *(Citra Uji tidak diunggah → HTTP 400)*
3. **Path 3:** `N1 → N2 → N4 → N6 → N7 → N15` *(Citra Referensi tidak diunggah → HTTP 400)*
4. **Path 4:** `N1 → N2 → N4 → N6 → N8 → N9 → N15` *(Validasi Citra Uji gagal → HTTP 400)*
5. **Path 5:** `N1 → N2 → N4 → N6 → N8 → N10 → N11 → N15` *(Validasi Citra Referensi gagal → hapus `rel_uji` + HTTP 400)*
6. **Path 6:** `N1 → N2 → N4 → N6 → N8 → N10 → N12 → N13 → N15` *(Terjadi exception saat inferensi SCNN / DB → rollback + hapus kedua file + HTTP 500)*
7. **Path 7:** `N1 → N2 → N4 → N6 → N8 → N10 → N12 → N14 → N15` *(Semua validasi & inferensi SCNN sukses → commit DB + HTTP 200)*

---

### 1.3 Sub-Modul Validasi File: `validate_and_save_image()` (`utils/file_handler.py`)

Fungsi `validate_and_save_image()` (baris 18–59) dipanggil pada `N8` dan `N10` untuk memastikan keabsahan file citra.

#### A. Flow Graph Mermaid — `validate_and_save_image()`

```mermaid
flowchart TD
    V1["V1: Mulai validate_and_save_image()"] --> V2{"V2: file_storage atau filename kosong? (baris 24)"}
    V2 -->|Ya| V3["V3: Return error - File gambar belum dipilih"]
    V3 --> V13["V13: Selesai"]
    V2 -->|Tidak| V4{"V4: Ekstensi bukan JPG/JPEG/PNG? (baris 28)"}
    V4 -->|Ya| V5["V5: Return error - Format file tidak didukung"]
    V5 --> V13
    V4 -->|Tidak| V6{"V6: file_size == 0? (baris 37)"}
    V6 -->|Ya| V7["V7: Return error - File gambar kosong atau rusak"]
    V7 --> V13
    V6 -->|Tidak| V8{"V8: file_size > max_bytes 5 MB? (baris 39)"}
    V8 -->|Ya| V9["V9: Return error - Ukuran melebihi batas maksimal"]
    V9 --> V13
    V8 -->|Tidak| V10{"V10: try Image.open & img.verify valid? (baris 43)"}
    V10 -->|Gagal / Exception| V11["V11: Return error - File bukan gambar valid/rusak"]
    V11 --> V13
    V10 -->|Valid| V12["V12: Buat nama UUID, simpan file, & Return path"]
    V12 --> V13
```

#### B. Perhitungan Manual *Cyclomatic Complexity* — `validate_and_save_image()`

1. **Jumlah Node ($N$):** `V1` s.d. `V13` → **$N = 13$**
2. **Jumlah Edge ($E$):**
   `V1→V2, V2→V3, V3→V13, V2→V4, V4→V5, V5→V13, V4→V6, V6→V7, V7→V13, V6→V8, V8→V9, V9→V13, V8→V10, V10→V11, V11→V13, V10→V12, V12→V13` → **$E = 17$**
3. **Jumlah Predicate Node ($P$):** **`V2`, `V4`, `V6`, `V8`, `V10`** → **$P = 5$**
4. **Rumus 1:** $V(G) = E - N + 2 = 17 - 13 + 2 = 6$
5. **Rumus 2 (*Cross-Check*):** $V(G) = P + 1 = 5 + 1 = 6$

#### C. Daftar *Independent Path* — `validate_and_save_image()` ($V(G) = 6$)

1. **Path V1:** `V1 → V2 → V3 → V13` *(File belum dipilih)*
2. **Path V2:** `V1 → V2 → V4 → V5 → V13` *(Ekstensi file bukan `jpg`/`jpeg`/`png`)*
3. **Path V3:** `V1 → V2 → V4 → V6 → V7 → V13` *(Ukuran file `0` byte)*
4. **Path V4:** `V1 → V2 → V4 → V6 → V8 → V9 → V13` *(Ukuran file melebihi `5 MB`)*
5. **Path V5:** `V1 → V2 → V4 → V6 → V8 → V10 → V11 → V13` *(Isi file bukan gambar valid / korup saat diverifikasi Pillow)*
6. **Path V6:** `V1 → V2 → V4 → V6 → V8 → V10 → V12 → V13` *(File lolos seluruh validasi dan tersimpan ke direktori upload)*

---

## 2. Basis Path Testing - Modul B

Modul B menelusuri alur kontrol pada fungsi **`compare_images()`** (baris 144–167) dan **`cosine_similarity_percent()`** (baris 128–142) di `models/scnn.py`.

### 2.1 Perbandingan dengan Dokumentasi Lama

> **Status Kesesuaian dengan Dokumen Lama (`N=9, E=10, P=2, V(G)=3`):**
> **SAMA PERSIS** ($N = 9, E = 10, P = 2, V(G) = 3$). Tidak ada percabangan tambahan pada fungsi `compare_images()` maupun `cosine_similarity_percent()`.
> *(Catatan tambahan: fungsi pembantu `preprocess_image()` pada baris 103 memiliki 1 percabangan internal konversi transparansi `RGBA`/`LA`/`P` → `RGB` berlatar putih sebelum operasi `cv2.resize`.)*

### 2.2 Pemetaan Node ke Baris Kode Sumber (`models/scnn.py`)

* **M1** (baris 144): Mulai `compare_images(path_uji, path_referensi, threshold=75.0)`.
* **M2** (baris 148–157, 133–136): Jalankan `preprocess_image()` untuk kedua citra (`224×224` RGB `[-1, 1]`), *forward pass* `self.model(t1, t2)` (*weight sharing* SCNN 256-dim), lalu hitung `norm_a` dan `norm_b` di `cosine_similarity_percent()`.
* **M3** (baris 137): *Predicate* — `if norm_a == 0.0 or norm_b == 0.0:`
* **M4** (baris 138): Return `0.0` (`skor = 0.0`).
* **M5** (baris 140–142): Hitung `cos_sim = float(np.dot(a, b) / (norm_a * norm_b))`, `clamped = max(0.0, min(1.0, cos_sim))`, dan `skor = round(clamped * 100.0, 2)`.
* **M6** (baris 158–159): *Predicate* — `is_mirip = skor >= threshold` (`>= 75.0`).
* **M7** (baris 159): Cabang `True` — `status = "Mirip / Terindikasi Plagiarisme"`, `is_mirip = True`.
* **M8** (baris 159): Cabang `False` — `status = "Tidak Mirip"`, `is_mirip = False`.
* **M9** (baris 161–167): Selesai (Return dictionary berisi `skor_kemiripan`, `status_kemiripan`, `is_mirip`, `embedding_uji`, `embedding_referensi`).

### 2.3 Flow Graph Mermaid — Modul B

```mermaid
flowchart TD
    M1["M1: Mulai compare_images(path_uji, path_referensi, threshold=75.0)"] --> M2["M2: Preprocessing 224x224, Forward Pass SCNN, & hitung norm_a, norm_b"]
    M2 --> M3{"M3: norm_a == 0.0 atau norm_b == 0.0? (baris 137)"}
    M3 -->|Ya| M4["M4: skor = 0.0 (baris 138)"]
    M4 --> M6{"M6: skor >= threshold 75.0? (baris 158)"}
    M3 -->|Tidak| M5["M5: Hitung Cosine Similarity, clamp 0..1, konversi persen (baris 140-142)"]
    M5 --> M6
    M6 -->|Ya| M7["M7: status = Mirip / Terindikasi Plagiarisme, is_mirip = True"]
    M7 --> M9["M9: Return dict hasil (Selesai)"]
    M6 -->|Tidak| M8["M8: status = Tidak Mirip, is_mirip = False"]
    M8 --> M9
```

### 2.4 Perhitungan Manual *Cyclomatic Complexity* — Modul B

1. **Jumlah Node ($N$):**
   `M1, M2, M3, M4, M5, M6, M7, M8, M9`
   $$N = 9$$

2. **Jumlah Edge ($E$):**
   Daftar seluruh *edge*:
   1. `M1 → M2`
   2. `M2 → M3`
   3. `M3 → M4`
   4. `M4 → M6`
   5. `M3 → M5`
   6. `M5 → M6`
   7. `M6 → M7`
   8. `M7 → M9`
   9. `M6 → M8`
   10. `M8 → M9`
   $$E = 10$$

3. **Jumlah Predicate Node ($P$):**
   Node keputusan (*out-degree* = 2): **`M3`, `M6`**.
   $$P = 2$$

4. **Perhitungan Rumus 1 ($V(G) = E - N + 2$):**
   $$V(G) = E - N + 2 = 10 - 9 + 2 = 3$$

5. **Perhitungan Rumus 2 ($V(G) = P + 1$) sebagai *Cross-Check*:**
   $$V(G) = P + 1 = 2 + 1 = 3$$

   Kedua rumus menghasilkan nilai identik **$V(G) = 3$**, sehingga terdapat **3 *Independent Path***.

### 2.5 Daftar *Independent Path* — Modul B ($V(G) = 3$)

1. **Path 1:** `M1 → M2 → M3 → M4 → M6 → M8 → M9` *(Salah satu vektor bernorma `0.0` → `skor = 0.0%` → status `"Tidak Mirip"`)*
2. **Path 2:** `M1 → M2 → M3 → M5 → M6 → M7 → M9` *(Norma non-nol, `skor >= 75.0%` → status `"Mirip / Terindikasi Plagiarisme"`)*
3. **Path 3:** `M1 → M2 → M3 → M5 → M6 → M8 → M9` *(Norma non-nol, `skor < 75.0%` → status `"Tidak Mirip"`)*

---

## 3. Perhitungan Manual Metrik Evaluasi

Pengujian evaluasi model dijalankan menggunakan `evaluate_scnn.py` terhadap model aktif **Siamese CNN (SCNN) kustom tanpa *pretrained*** pada **72 pasangan citra asli** dari folder `dataset/` (`12` citra per kategori × `3` kategori = `36` citra sampel):

* **36 Pasangan Positif (*Actual Positive* / Mirip):** 9 pasangan `resize_compress`, 9 pasangan `rotate_light` (±4°), 9 pasangan `color_shift` (pergeseran *hue* +60), dan 9 pasangan `invert_bg` (inversi warna latar/objek).
* **36 Pasangan Negatif (*Actual Negative* / Tidak Mirip):** 36 pasangan dua desain grafis berbeda (campuran sesama kategori dan lintas kategori).
* **Ambang Batas Klasifikasi (*Threshold*):** **`75.0%`** (`skor >= 75.0%` diprediksi **Positif / Mirip**; `skor < 75.0%` diprediksi **Negatif / Tidak Mirip**).

### 3.1 Rincian Hasil Prediksi Mentah

| Kelompok Pasangan Uji | Jumlah Pasangan | Diprediksi Positif (`>= 75%`) | Diprediksi Negatif (`< 75%`) | Rata-rata Skor | Rentang Skor (Min – Max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Positif — `resize_compress`** | 9 | 9 (**TP**) | 0 (**FN**) | 99.97% | 99.85% – 100.00% |
| **Positif — `rotate_light`** | 9 | 9 (**TP**) | 0 (**FN**) | 96.12% | 95.40% – 97.38% |
| **Positif — `color_shift`** | 9 | 2 (**TP**) | 7 (**FN**) | 56.21% | 0.00% – 95.00% |
| **Positif — `invert_bg`** | 9 | 0 (**TP**) | 9 (**FN**) | 0.00% | 0.00% – 0.00% |
| **Subtotal Actual Positive** | **36** | **20 (TP)** | **16 (FN)** | **63.08%** | **0.00% – 100.00%** |
| **Actual Negative (Berbeda)** | **36** | **2 (FP)** | **34 (TN)** | **24.96%** | **0.00% – 89.35%** |
| **Total Keseluruhan** | **72** | **22** | **50** | — | — |

### 3.2 Tabel *Confusion Matrix* (2×2)

| | **Predicted Positive (Mirip, $\ge 75\%$)** | **Predicted Negative (Tidak Mirip, $< 75\%$)** | **Total Aktual** |
| :--- | :---: | :---: | :---: |
| **Actual Positive (Mirip)** | **TP = 20** | **FN = 16** | **36** |
| **Actual Negative (Tidak Mirip)** | **FP = 2** | **TN = 34** | **36** |
| **Total Prediksi** | **22** | **50** | **72** |

Diperoleh nilai mentah:
* **True Positive ($TP$)** = `20`
* **False Positive ($FP$)** = `2`
* **True Negative ($TN$)** = `34`
* **False Negative ($FN$)** = `16`
* **Total Data Uji ($TP + TN + FP + FN$)** = `20 + 34 + 2 + 16 = 72`

---

### 3.3 Perhitungan Manual Metrik Evaluasi

#### 1. Accuracy
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{Accuracy} = \frac{20 + 34}{20 + 34 + 2 + 16} = \frac{54}{72} = 0.75 = \mathbf{75.00\%}$$

#### 2. Precision
$$\text{Precision} = \frac{TP}{TP + FP}$$

$$\text{Precision} = \frac{20}{20 + 2} = \frac{20}{22} = \frac{10}{11} \approx 0.909091 = \mathbf{90.91\%}$$

#### 3. Recall (Sensitivity)
$$\text{Recall} = \frac{TP}{TP + FN}$$

$$\text{Recall} = \frac{20}{20 + 16} = \frac{20}{36} = \frac{5}{9} \approx 0.555556 = \mathbf{55.56\%}$$

#### 4. F1-Score
$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Substitusi menggunakan bentuk pecahan eksak ($\text{Precision} = \frac{10}{11}$ dan $\text{Recall} = \frac{5}{9}$):

$$\text{F1-Score} = 2 \times \frac{\frac{10}{11} \times \frac{5}{9}}{\frac{10}{11} + \frac{5}{9}} = 2 \times \frac{\frac{50}{99}}{\frac{90 + 55}{99}} = 2 \times \frac{50}{145} = \frac{100}{145} = \frac{20}{29} \approx 0.689655 = \mathbf{68.97\%}$$

Cross-check menggunakan bentuk desimal:

$$\text{F1-Score} = 2 \times \frac{0.909091 \times 0.555556}{0.909091 + 0.555556} = 2 \times \frac{0.505051}{1.464646} = \frac{1.010101}{1.464646} \approx 0.689655 = \mathbf{68.97\%}$$

### 3.4 Ringkasan Akhir Metrik Evaluasi

| Metrik | Rumus | Substitusi Angka | Hasil Akhir |
| :--- | :--- | :--- | :---: |
| **Accuracy** | $(TP + TN) / (TP + TN + FP + FN)$ | $(20 + 34) / 72 = 54 / 72$ | **75.00%** |
| **Precision** | $TP / (TP + FP)$ | $20 / (20 + 2) = 20 / 22$ | **90.91%** |
| **Recall** | $TP / (TP + FN)$ | $20 / (20 + 16) = 20 / 36$ | **55.56%** |
| **F1-Score** | $2 \times (\text{Precision} \times \text{Recall}) / (\text{Precision} + \text{Recall})$ | $2 \times (0.909091 \times 0.555556) / (0.909091 + 0.555556)$ | **68.97%** |
