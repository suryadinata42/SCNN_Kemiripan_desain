# Referensi Desain Antarmuka Web — Neo-Brutalism

Dokumen ini menjadi acuan visual dan sistem desain (*design system*) untuk **Sistem Deteksi Kemiripan Desain Grafis 2D berbasis *Siamese CNN* (SCNN) dan *Cosine Similarity***. Gaya yang digunakan adalah **Neo-Brutalism** yang terinspirasi dari kedua gambar referensi: garis tepi tegas (*bold borders*), bayangan keras tanpa blur (*hard shadows*), sudut membulat variatif (*rounded/asymmetric corners*), dan kombinasi warna cerah yang kontras.

---

## 1. Palet Warna Utama

| Nama Warna | Kode HEX | Peran & Penggunaan di Web |
| :--- | :--- | :--- |
| **Warm Cream** | `#F8EFE3` | Warna latar belakang utama halaman (*page background*) agar tampilan hangat, bersih, dan tidak menyilaukan. |
| **Vibrant Orange** | `#FE8504` | Warna aksi utama (*Primary CTA*), tombol **`Deteksi Kemiripan`**, **`Masuk`**, serta sorotan aktif / peringatan kemiripan tinggi. |
| **Bright Yellow** | `#FED41A` | Warna aksen sekunder (*Secondary Accent*), *badge*, tab aktif, ikon, dan *header* kartu/bagian penting. |
| **Fresh Green** | `#39AC00` | Warna indikator status berhasil/aman, tombol **`+ Tambah Data Referensi`**, *progress bar* status normal, serta notifikasi sukses. |
| **Deep Black** *(Pendukung)* | `#1A1A1A` | Warna teks utama, garis tepi (*border*) tebal, dan bayangan keras (*hard shadow*). |
| **Pure White** *(Pendukung)* | `#FFFFFF` | Warna latar kartu (*card*), kotak unggah citra, kolom input, dan baris tabel agar konten desain grafis tetap menonjol. |

---

## 2. Karakteristik Gaya Visual (Berdasarkan 2 Gambar Referensi)

1. **Garis Tepi Tegas (*Bold Borders*)**
   * Semua kartu, tombol, kolom input, *badge*, dan tabel menggunakan `border: 2px solid #1A1A1A` hingga `3px solid #1A1A1A`.
2. **Bayangan Keras (*Hard Shadows*)**
   * Tidak menggunakan bayangan lembut/kabur (*blur*). Gunakan bayangan solid bergeser: `box-shadow: 4px 4px 0px #1A1A1A` (atau `6px 6px 0px #1A1A1A` untuk kartu utama).
   * Efek interaktif saat tombol ditekan (*hover/active*): tombol bergeser sedikit ke kanan-bawah dan bayangan mengecil sehingga terasa seperti tombol fisik yang ditekan.
3. **Sudut Membulat Modern (*Playful Rounded Corners*)**
   * Menggabungkan elemen kotak bersudut membulat (`border-radius: 12px` – `16px`), tombol berbentuk pil (`border-radius: 9999px`), dan kartu asimetris ringan (seperti pada gambar referensi kedua) agar tampilan tetap ramah dan modern.
4. **Elemen Dekoratif Minimalis**
   * Bisa menambahkan aksen kecil seperti *pill badge* kategori (`Logo`, `Poster`, `Ilustrasi`), ikon garis tebal, dan *progress bar* ber-border hitam tebal untuk menampilkan skor *Cosine Similarity*.

---

## 3. Tipografi

* **Font Utama (Heading & Tombol):** *Space Grotesk* atau *Plus Jakarta Sans* (ketebalan **700 Bold** / **800 ExtraBold**) agar karakter Neo-Brutalism terasa kuat.
* **Font Pendukung (Body & Tabel):** *Inter* atau *Plus Jakarta Sans* (ketebalan **400 Regular** / **500 Medium**) agar tetap sangat mudah dibaca.
* **Teks Angka Persentase:** Gunakan ukuran besar dan tebal (contoh: `84.50%`) dengan *letter-spacing* rapat pada hasil *Cosine Similarity*.

---

## 4. Penerapan pada Setiap Halaman Sistem

### A. Halaman Utama — Deteksi Kemiripan (Pengguna / *Guest*)
* **Navbar:** Latar `#FFFFFF`, *border-b* `#1A1A1A`. Menu aktif diberi latar `#FED41A` (*pill* dengan border hitam). Tombol **`Portal Admin`** di kanan menggunakan latar `#FFFFFF` dengan *hard shadow*.
* **Kotak Unggah Citra Uji & Citra Referensi (2 Kolom):**
  * Kartu putih (`#FFFFFF`) dengan *border* `3px solid #1A1A1A`, *hard shadow* `6px 6px 0px #1A1A1A`, dan area *drag-and-drop* bergaris putus-putus (`dashed #1A1A1A`).
* **Tombol `Deteksi Kemiripan`:** Tombol pil besar berwarna **`#FE8504`** dengan teks hitam/putih tebal, border `3px solid #1A1A1A`, dan *hard shadow*.
* **Kartu Hasil Deteksi:**
  * Menampilkan *progress bar* ber-border tebal (warna `#39AC00` untuk skor rendah/aman atau `#FE8504` untuk skor kemiripan tinggi).
  * Label **Status Kemiripan** ditampilkan sebagai *pill badge* kontras.

### B. Halaman Informasi Sistem
* **Kartu Langkah Penggunaan (1–4):** Disusun sejajar dengan aksen angka berbentuk lingkaran kuning (`#FED41A`) ber-border hitam.
* **Kartu Metode (SCNN & Cosine Similarity):** Dua kartu berdampingan dengan latar `#FFFFFF` dan garis aksen/header `#FED41A` atau `#39AC00`.

### C. Halaman Login Admin
* **Kartu Login di Tengah:** Latar `#FFFFFF`, border tebal, dan *hard shadow* pada latar belakang `#F8EFE3`.
* **Input Username & Password:** Latar `#FFFFFF`, border `2px solid #1A1A1A`, dan saat fokus diberi aksen ring/border `#FE8504`.
* **Tombol `Masuk`:** Latar **`#FE8504`** penuh lebar kartu.

### D. Dashboard Admin — Kelola Konten Data & Laporan Statistik
* **Sidebar Navigasi:** Latar `#FFFFFF` dengan menu aktif berwarna **`#FED41A`** berbentuk *pill* ber-border hitam.
* **Tombol `+ Tambah Data Referensi`:** Warna **`#39AC00`** dengan teks putih tebal.
* **Filter Kategori (`Semua`, `Logo`, `Poster`, `Ilustrasi`):** Berupa deretan *pill tabs* (aktif berwarna `#FED41A`).
* **Kartu Ringkasan Statistik (KPI Cards):** Tiga kartu sejajar dengan kombinasi warna aksen `#FED41A`, `#FE8504`, dan `#39AC00`.
* **Tabel Data & Log Pengujian:** *Header* tabel berwarna `#FED41A` dengan garis pembatas hitam tegas (`border: 2px solid #1A1A1A`).

---

## 5. Snippet CSS Dasar (Siap Pakai)

```css
:root {
  --bg-cream: #F8EFE3;
  --accent-orange: #FE8504;
  --accent-yellow: #FED41A;
  --accent-green: #39AC00;
  --border-black: #1A1A1A;
  --surface-white: #FFFFFF;
}

body {
  background-color: var(--bg-cream);
  color: var(--border-black);
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
}

.nb-card {
  background-color: var(--surface-white);
  border: 3px solid var(--border-black);
  border-radius: 16px;
  box-shadow: 6px 6px 0px var(--border-black);
}

.nb-btn {
  border: 2.5px solid var(--border-black);
  border-radius: 9999px;
  box-shadow: 4px 4px 0px var(--border-black);
  font-weight: 700;
  transition: transform 0.1s ease, box-shadow 0.1s ease;
}

.nb-btn:hover {
  transform: translate(2px, 2px);
  box-shadow: 2px 2px 0px var(--border-black);
}

.nb-btn:active {
  transform: translate(4px, 4px);
  box-shadow: 0px 0px 0px var(--border-black);
}
```