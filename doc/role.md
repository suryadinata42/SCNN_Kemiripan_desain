# Dokumentasi Peran (*Role*) dan Hak Akses Sistem

Dokumen ini menjelaskan definisi peran (*role*), hak akses, batasan, serta alur interaksi pengguna pada **Sistem Deteksi Kemiripan Desain Grafis 2D berbasis *Siamese Convolutional Neural Network* (SCNN) dan *Cosine Similarity***.

---

## 1. Daftar Peran (*Roles*)

Sistem ini menerapkan dua peran utama dengan skema akses yang berbeda:

### A. Admin (Pengelola Sistem)
* **Jenis Akses:** Terautentikasi (Wajib *Login*).
* **Deskripsi:** Pihak pengelola sistem yang memiliki wewenang penuh untuk menyiapkan dataset citra referensi terlebih dahulu sebelum layanan dapat digunakan oleh pengguna umum, serta memantau kinerja sistem melalui log dan laporan statistik.
* **Tanggung Jawab Utama:**
  * Melakukan autentikasi (*login* dan *logout*) menggunakan *username* dan *password*.
  * Mengelola dataset citra referensi (tambah, ubah, hapus) untuk kategori **Logo**, **Poster**, dan **Ilustrasi**.
  * Memastikan proses ekstraksi *feature embedding* melalui model SCNN berjalan untuk setiap citra referensi.
  * Mengatur konfigurasi dasar layanan (jika diperlukan).
  * Memantau rekapitulasi log pengujian dan laporan statistik evaluasi sistem.

### B. Pengguna (Pengguna Umum / Desainer)
* **Jenis Akses:** Publik / Tamu (*Guest Access* — Tanpa *Login*).
* **Deskripsi:** Pihak umum, mahasiswa, atau desainer grafis yang menggunakan antarmuka web secara langsung tanpa perlu melakukan registrasi atau *login* untuk menguji tingkat kemiripan desain grafis 2D.
* **Tanggung Jawab Utama:**
  * Membaca panduan penggunaan dan penjelasan metode SCNN serta *Cosine Similarity* pada halaman **Informasi**.
  * Mengunggah pasangan citra desain (**Citra Uji** dan **Citra Referensi**) dengan format yang didukung (`JPG`, `JPEG`, `PNG`).
  * Melihat hasil perhitungan persentase kemiripan (*Cosine Similarity* 0%–100%) beserta status kemiripannya.

---

## 2. Matriks Hak Akses (*Access Control Matrix*)

| Fitur / Halaman | Admin | Pengguna (*Guest*) | Keterangan |
| :--- | :---: | :---: | :--- |
| Mengakses Halaman Beranda / Deteksi | ✅ | ✅ | Terbuka untuk publik |
| Melihat Halaman Informasi Sistem | ✅ | ✅ | Panduan & penjelasan metode |
| Menginput Citra Desain (Uji & Referensi) | ✅ | ✅ | Prasyarat: dataset referensi sudah dikelola Admin |
| Melihat Hasil Deteksi Kemiripan | ✅ | ✅ | Persentase *Cosine Similarity* & status |
| Login ke Portal Admin | ✅ | ❌ | Hanya untuk akun terdaftar di tabel `admin` |
| Mengelola Dataset Referensi (CRUD) | ✅ | ❌ | Membutuhkan sesi *login* Admin |
| Melihat Rekap Log & Laporan Statistik | ✅ | ❌ | Membutuhkan sesi *login* Admin |
| Logout dari Dashboard Admin | ✅ | ❌ | Mengakhiri sesi autentikasi Admin |

---

## 3. Alur Ketergantungan Antar-Role

1. **Inisialisasi oleh Admin:** Sebelum sistem siap melayani deteksi berbasis dataset, **Admin** wajib melakukan *login* dan mengunggah serta mengelola dataset citra referensi pada tabel `dataset_referensi`.
2. **Penggunaan oleh Pengguna:** Setelah dataset tersedia, **Pengguna** dapat langsung mengakses halaman utama tanpa *login*, mengunggah citra uji dan citra referensi, lalu memproses deteksi kemiripan.
3. **Pencatatan Otomatis:** Setiap pengujian yang dilakukan oleh Pengguna akan otomatis tercatat di tabel `riwayat_pengujian` dan menjadi bahan evaluasi pada halaman **Laporan Statistik** milik Admin.

---

## 4. Keterkaitan dengan Tabel Database

* **`admin`** $\rightarrow$ Menyimpan kredensial autentikasi untuk *role* **Admin**.
* **`dataset_referensi`** $\rightarrow$ Dikelola secara eksklusif oleh **Admin** (relasi `1 : N` dari `admin`).
* **`riwayat_pengujian`** $\rightarrow$ Dihasilkan dari aktivitas pengujian **Pengguna** dan dipantau oleh **Admin** (relasi `1 : N` dari `dataset_referensi`).