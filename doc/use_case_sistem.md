# Dokumentasi Use Case — Sistem Deteksi Kemiripan Desain Grafis 2D (SCNN)

Dokumen ini merangkum aktor, daftar *use case*, relasi antar-*use case*, serta skenario/deskripsi lengkap untuk **Sistem Deteksi Kemiripan Desain Grafis 2D berbasis *Siamese Convolutional Neural Network* (SCNN) dan *Cosine Similarity***.

---

## 1. Narasi Singkat Use Case

*Use Case Diagram* pada sistem deteksi kemiripan desain grafis 2D ini menggambarkan interaksi fungsional antara dua aktor, yaitu **Admin** dan **Pengguna**. Alur penggunaan sistem diawali oleh **Admin** yang wajib melakukan proses *Login* untuk dapat mengakses fitur **Mengelola Konten Data** (mengunggah dan menyiapkan dataset referensi) serta **Melihat Laporan Statistik** (memantau rekap log dan evaluasi pengujian). Setelah dataset referensi tersedia di dalam sistem, **Pengguna** dapat mengakses sistem tanpa perlu *login* (*guest access*) untuk **Melihat Informasi Sistem**, **Menginput Citra Desain** (citra uji dan citra referensi), serta **Melihat Hasil Deteksi Kemiripan** berupa persentase *Cosine Similarity* dan status kemiripannya.

---

## 2. Tabel Definisi Aktor

| No | Aktor | Deskripsi |
| :--- | :--- | :--- |
| 1 | **Admin** | Pihak pengelola sistem yang memiliki hak akses penuh setelah melakukan autentikasi (*login*). Admin bertugas menginputkan dan mengelola dataset citra referensi terlebih dahulu sebelum sistem digunakan oleh pengguna, serta memantau laporan statistik evaluasi pengujian. |
| 2 | **Pengguna** | Pihak umum atau desainer yang mengakses sistem tanpa perlu melakukan *login* (*guest access*) untuk melihat informasi sistem, menginputkan citra desain (uji dan referensi), serta melihat hasil persentase kemiripan (*Cosine Similarity*). |

---

## 3. Tabel Daftar Use Case

| No | Nama Use Case | Aktor | Relasi / Prasyarat | Deskripsi |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Login** | Admin | — | Proses autentikasi Admin menggunakan *username* dan *password* untuk masuk ke halaman pengelolaan sistem. |
| 2 | **Mengelola Konten Data** | Admin | `<<include>>` Login | Aktivitas Admin untuk menambah, memperbarui, atau menghapus dataset citra referensi (logo, poster, dan ilustrasi) serta konfigurasi layanan agar siap digunakan pada proses deteksi. |
| 3 | **Melihat Laporan Statistik** | Admin | `<<include>>` Login | Aktivitas Admin untuk melihat rekapitulasi log pengujian dan laporan statistik evaluasi sistem secara keseluruhan. |
| 4 | **Melihat Informasi Sistem** | Pengguna | — | Aktivitas Pengguna untuk membaca panduan penggunaan aplikasi serta informasi mengenai metode *Siamese CNN* (SCNN) dan *Cosine Similarity*. |
| 5 | **Menginput Citra Desain** | Pengguna | Prasyarat: Admin telah mengelola dataset referensi | Aktivitas Pengguna untuk mengunggah citra uji dan citra referensi desain grafis 2D yang akan dianalisis kemiripannya oleh sistem. |
| 6 | **Melihat Hasil Deteksi Kemiripan** | Pengguna | `<<include>>` Menginput Citra Desain | Aktivitas Pengguna untuk melihat hasil perhitungan persentase kemiripan (*Cosine Similarity*) beserta status kemiripan desain yang ditampilkan oleh sistem. |

---

## 4. Deskripsi / Skenario Lengkap Use Case

### 4.1 Use Case: Login
| Komponen | Keterangan |
| :--- | :--- |
| **Nama Use Case** | Login |
| **Aktor** | Admin |
| **Deskripsi** | Proses autentikasi Admin menggunakan *username* dan *password* untuk mendapatkan hak akses ke halaman pengelolaan sistem. |
| **Prasyarat (*Pre-condition*)** | Admin berada di halaman utama sistem dan menekan tombol **Login Admin** (atau **Portal Admin**), serta akun Admin telah terdaftar di dalam database. |
| **Alur Utama (*Main Flow*)** | 1. Admin menekan tombol menuju halaman *login*.<br>2. Sistem menampilkan formulir *login* (*username* dan *password*).<br>3. Admin mengisi *username* dan *password*, lalu menekan tombol **Masuk**.<br>4. Sistem memvalidasi data akun ke database.<br>5. Sistem mengarahkan Admin ke halaman Dashboard Admin. |
| **Alur Alternatif** | Jika *username* atau *password* tidak sesuai, sistem menampilkan pesan kesalahan dan meminta Admin mengulangi pengisian formulir *login*. |
| **Pasca-syarat (*Post-condition*)** | Admin berhasil masuk ke dalam sesi aktif dan dapat mengakses menu pengelolaan konten data serta laporan statistik. |

### 4.2 Use Case: Mengelola Konten Data
| Komponen | Keterangan |
| :--- | :--- |
| **Nama Use Case** | Mengelola Konten Data |
| **Aktor** | Admin |
| **Deskripsi** | Aktivitas Admin untuk menambah, memperbarui, atau menghapus dataset citra referensi (logo, poster, dan ilustrasi) serta konfigurasi layanan agar siap digunakan oleh sistem SCNN. |
| **Prasyarat (*Pre-condition*)** | Admin telah berhasil melakukan *login* (`<<include>>` Login). |
| **Alur Utama (*Main Flow*)** | 1. Admin membuka menu **Kelola Konten Data** di Dashboard Admin.<br>2. Sistem menampilkan daftar dataset citra referensi yang tersimpan.<br>3. Admin memilih aksi tambah, ubah, atau hapus citra referensi beserta kategorinya.<br>4. Sistem menyimpan perubahan gambar dan metadata ke penyimpanan/database serta mengekstrak *feature embedding* melalui Sistem SCNN.<br>5. Sistem menampilkan notifikasi bahwa data berhasil diperbarui. |
| **Alur Alternatif** | Jika format file gambar tidak didukung atau ukuran melebihi batas, sistem menolak unggahan dan menampilkan pesan peringatan. |
| **Pasca-syarat (*Post-condition*)** | Dataset referensi di database telah terbarui dan siap dipakai untuk proses deteksi kemiripan oleh Pengguna. |

### 4.3 Use Case: Melihat Laporan Statistik
| Komponen | Keterangan |
| :--- | :--- |
| **Nama Use Case** | Melihat Laporan Statistik |
| **Aktor** | Admin |
| **Deskripsi** | Aktivitas Admin untuk memantau rekapitulasi log pengujian dan statistik evaluasi sistem deteksi kemiripan desain. |
| **Prasyarat (*Pre-condition*)** | Admin telah berhasil melakukan *login* (`<<include>>` Login). |
| **Alur Utama (*Main Flow*)** | 1. Admin membuka menu **Laporan Statistik** di Dashboard Admin.<br>2. Sistem mengambil data riwayat deteksi dari database.<br>3. Sistem menampilkan tabel rekap log pengujian, jumlah pengecekan, serta ringkasan statistik evaluasi sistem. |
| **Alur Alternatif** | Jika belum terdapat riwayat pengujian dari pengguna, sistem menampilkan keterangan bahwa data log masih kosong. |
| **Pasca-syarat (*Post-condition*)** | Admin memperoleh informasi rekapitulasi dan statistik performa sistem. |

### 4.4 Use Case: Melihat Informasi Sistem
| Komponen | Keterangan |
| :--- | :--- |
| **Nama Use Case** | Melihat Informasi Sistem |
| **Aktor** | Pengguna |
| **Deskripsi** | Aktivitas Pengguna untuk membaca panduan penggunaan aplikasi serta penjelasan singkat mengenai metode *Siamese CNN* (SCNN) dan *Cosine Similarity*. |
| **Prasyarat (*Pre-condition*)** | Pengguna mengakses halaman utama web sistem (tanpa perlu *login*). |
| **Alur Utama (*Main Flow*)** | 1. Pengguna memilih menu **Informasi** pada navigasi halaman utama.<br>2. Sistem menampilkan halaman informasi berisi alur penggunaan, format gambar yang didukung, dan penjelasan metode SCNN serta *Cosine Similarity*. |
| **Alur Alternatif** | — |
| **Pasca-syarat (*Post-condition*)** | Pengguna memahami cara kerja dan langkah penggunaan aplikasi sebelum mengunggah citra. |

### 4.5 Use Case: Menginput Citra Desain
| Komponen | Keterangan |
| :--- | :--- |
| **Nama Use Case** | Menginput Citra Desain |
| **Aktor** | Pengguna |
| **Deskripsi** | Aktivitas Pengguna untuk mengunggah pasangan citra desain grafis 2D (citra uji dan citra referensi) yang akan dianalisis kemiripannya oleh sistem. |
| **Prasyarat (*Pre-condition*)** | **Admin telah melakukan *login* dan mengelola dataset referensi terlebih dahulu**, serta Pengguna berada di halaman utama sistem (tanpa perlu *login*). |
| **Alur Utama (*Main Flow*)** | 1. Pengguna mengunggah file **Citra Uji** dan **Citra Referensi** (format JPG/PNG) pada area unggah yang tersedia.<br>2. Sistem memvalidasi format file gambar dan menampilkan pratinjau (*preview*) kedua citra.<br>3. Pengguna menekan tombol **Deteksi Kemiripan**.<br>4. Sistem mengirimkan kedua citra ke **Sistem SCNN** untuk ekstraksi *feature embedding* dan perhitungan *Cosine Similarity*. |
| **Alur Alternatif** | 1. Jika salah satu gambar belum diunggah atau format tidak sesuai, sistem menampilkan pesan peringatan.<br>2. Jika dataset referensi belum tersedia dari Admin, sistem menampilkan pemberitahuan agar menunggu pengelolaan data oleh Admin. |
| **Pasca-syarat (*Post-condition*)** | Kedua citra berhasil diproses oleh Sistem SCNN dan skor kemiripan siap ditampilkan. |

### 4.6 Use Case: Melihat Hasil Deteksi Kemiripan
| Komponen | Keterangan |
| :--- | :--- |
| **Nama Use Case** | Melihat Hasil Deteksi Kemiripan |
| **Aktor** | Pengguna |
| **Deskripsi** | Aktivitas Pengguna untuk melihat persentase kemiripan (*Cosine Similarity*) dan status kemiripan dari pasangan citra desain yang telah dibandingkan. |
| **Prasyarat (*Pre-condition*)** | Pengguna telah menyelesaikan proses **Menginput Citra Desain** (`<<include>>` Menginput Citra Desain). |
| **Alur Utama (*Main Flow*)** | 1. Sistem menerima nilai *Cosine Similarity* dari Sistem SCNN.<br>2. Sistem menyimpan log hasil pengujian ke database untuk keperluan laporan statistik Admin.<br>3. Sistem menampilkan persentase kemiripan (0%–100%) beserta status kemiripan desain di layar Pengguna. |
| **Alur Alternatif** | Jika terjadi kegagalan saat memproses citra di backend, sistem menampilkan pesan gagal memproses dan tombol untuk mencoba ulang. |
| **Pasca-syarat (*Post-condition*)** | Pengguna melihat hasil analisis kemiripan desain dan riwayat pengujian tercatat di sistem. |