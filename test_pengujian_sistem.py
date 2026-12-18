r"""
Suite Pengujian Otomatis (Whitebox Testing & Blackbox Testing)
Sistem Deteksi Kemiripan Desain Grafis 2D berbasis Siamese CNN (SCNN) & Cosine Similarity.

Jalankan dengan:
    .\venv\Scripts\python.exe test_pengujian_sistem.py
"""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import create_app
from config import Config
from models import db
from models.database import Admin, DatasetReferensi, RiwayatPengujian
from models.scnn import SCNNService


def _make_sample_image(kind: str = "logo", fmt: str = "PNG") -> io.BytesIO:
    img = Image.new("RGBA" if fmt == "PNG" else "RGB", (256, 256), (248, 239, 227, 255) if fmt == "PNG" else (248, 239, 227))
    draw = ImageDraw.Draw(img)
    if kind == "logo":
        draw.rectangle([28, 28, 228, 228], fill=(254, 133, 4), outline=(26, 26, 26), width=8)
        draw.ellipse([78, 78, 178, 178], fill=(254, 212, 26), outline=(26, 26, 26), width=6)
    elif kind == "logo_mod":
        draw.rectangle([30, 30, 226, 226], fill=(248, 128, 10), outline=(26, 26, 26), width=8)
        draw.ellipse([80, 80, 176, 176], fill=(250, 208, 30), outline=(26, 26, 26), width=6)
    elif kind == "poster":
        draw.rectangle([0, 0, 256, 128], fill=(20, 45, 115))
        draw.rectangle([0, 128, 256, 256], fill=(57, 172, 0))
        draw.polygon([(20, 235), (128, 25), (236, 235)], fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf


class BaseSistemTestCase(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self._tmpdir.name)

        class TestConfig(Config):
            TESTING = True
            INSTANCE_DIR = tmp / "instance"
            SQLALCHEMY_DATABASE_URI = f"sqlite:///{(tmp / 'instance' / 'test_suite.db').as_posix()}"
            UPLOAD_FOLDER = tmp / "uploads"
            UPLOAD_REFERENSI_DIR = tmp / "uploads" / "referensi"
            UPLOAD_PENGUJIAN_DIR = tmp / "uploads" / "pengujian"

        self.app = create_app(TestConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        with self.app.app_context():
            db.session.remove()
            db.engine.dispose()
        self._tmpdir.cleanup()

    def _seed_one_reference(self):
        with self.app.app_context():
            adm = Admin.query.first()
            ds = DatasetReferensi(
                id_admin=adm.id_admin,
                judul_desain="Referensi Awal",
                kategori="logo",
                path_gambar="referensi/dummy.png",
                feature_embedding=json.dumps([0.1] * 16),
            )
            db.session.add(ds)
            db.session.commit()
            return ds.id_referensi


class WhiteboxTestingSuite(BaseSistemTestCase):
    """Whitebox Testing (Basis Path Testing) untuk alur inti deteksi & SCNN."""

    # --- Modul A: deteksi_kemiripan() di routes/public_routes.py (V(G) = 6) ---
    def test_wb_a1_path_dataset_kosong(self):
        """WB-A1 (Path 1: N1->N2->N3->N12): Dataset referensi masih kosong -> HTTP 400."""
        res = self.client.post(
            "/deteksi",
            data={
                "citra_uji": (_make_sample_image("logo"), "uji.png"),
                "citra_referensi": (_make_sample_image("logo"), "ref.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)
        self.assertFalse(res.get_json()["success"])
        self.assertIn("Dataset referensi belum tersedia", res.get_json()["message"])

    def test_wb_a2_path_citra_uji_kosong(self):
        """WB-A2 (Path 2: N1->N2->N4->N5->N12): Citra Uji tidak diunggah -> HTTP 400."""
        self._seed_one_reference()
        res = self.client.post(
            "/deteksi",
            data={"citra_referensi": (_make_sample_image("logo"), "ref.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Citra Uji belum diunggah", res.get_json()["message"])

    def test_wb_a3_path_citra_referensi_kosong(self):
        """WB-A3 (Path 3: N1->N2->N4->N6->N7->N12): Citra Referensi tidak diunggah -> HTTP 400."""
        self._seed_one_reference()
        res = self.client.post(
            "/deteksi",
            data={"citra_uji": (_make_sample_image("logo"), "uji.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Citra Referensi belum diunggah", res.get_json()["message"])

    def test_wb_a4_path_validasi_file_gagal(self):
        """WB-A4 (Path 4: N1->N2->N4->N6->N8->N9->N12): Format file bukan JPG/PNG -> HTTP 400."""
        self._seed_one_reference()
        res = self.client.post(
            "/deteksi",
            data={
                "citra_uji": (io.BytesIO(b"bukan gambar"), "dokumen.txt"),
                "citra_referensi": (_make_sample_image("logo"), "ref.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Format file tidak didukung", res.get_json()["message"])

    def test_wb_a5_path_exception_scnn(self):
        """WB-A5 (Path 5: N1->N2->N4->N6->N8->N10->N11->N12): Error internal saat inferensi SCNN -> HTTP 500 + rollback."""
        self._seed_one_reference()
        with patch("routes.public_routes.get_scnn_service") as mock_svc:
            mock_svc.return_value.compare_images.side_effect = RuntimeError("Simulasi error SCNN")
            res = self.client.post(
                "/deteksi",
                data={
                    "citra_uji": (_make_sample_image("logo"), "uji.png"),
                    "citra_referensi": (_make_sample_image("logo"), "ref.png"),
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(res.status_code, 500)
        self.assertFalse(res.get_json()["success"])
        with self.app.app_context():
            self.assertEqual(RiwayatPengujian.query.count(), 0)

    def test_wb_a6_path_deteksi_sukses(self):
        """WB-A6 (Path 6: N1->N2->N4->N6->N8->N10->N13->N12): Proses deteksi sukses -> HTTP 200 + log tersimpan."""
        self._seed_one_reference()
        res = self.client.post(
            "/deteksi",
            data={
                "citra_uji": (_make_sample_image("logo"), "uji.png"),
                "citra_referensi": (_make_sample_image("logo"), "ref.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()["data"]
        self.assertGreaterEqual(data["skor_kemiripan"], 99.9)
        self.assertEqual(data["status_kemiripan"], "Mirip / Terindikasi Plagiarisme")
        with self.app.app_context():
            self.assertEqual(RiwayatPengujian.query.count(), 1)

    # --- Modul B: cosine_similarity_percent() & compare_images() di models/scnn.py (V(G) = 3) ---
    def test_wb_b1_path_norm_nol(self):
        """WB-B1 (Path 1: M1->M2->M3->M4->M6->M8->M9): Vektor nol -> skor 0.0% (Tidak Mirip)."""
        skor = SCNNService.cosine_similarity_percent([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        self.assertEqual(skor, 0.0)

    def test_wb_b2_path_skor_mirip_diatas_threshold(self):
        """WB-B2 (Path 2: M1->M2->M3->M5->M6->M7->M9): Logo identik/modifikasi ringan -> skor >= 75% (Mirip)."""
        p1 = Path(self._tmpdir.name) / "logo.png"
        p2 = Path(self._tmpdir.name) / "logo_mod.png"
        p1.write_bytes(_make_sample_image("logo").read())
        p2.write_bytes(_make_sample_image("logo_mod").read())

        scnn = SCNNService()
        hasil = scnn.compare_images(p1, p2, threshold=75.0)
        self.assertGreaterEqual(hasil["skor_kemiripan"], 75.0)
        self.assertTrue(hasil["is_mirip"])
        self.assertEqual(hasil["status_kemiripan"], "Mirip / Terindikasi Plagiarisme")

    def test_wb_b3_path_skor_tidak_mirip_dibawah_threshold(self):
        """WB-B3 (Path 3: M1->M2->M3->M5->M6->M8->M9): Dua desain berbeda -> skor < 75% (Tidak Mirip)."""
        p1 = Path(self._tmpdir.name) / "logo.png"
        p2 = Path(self._tmpdir.name) / "poster.jpg"
        p1.write_bytes(_make_sample_image("logo").read())
        p2.write_bytes(_make_sample_image("poster", "JPEG").read())

        scnn = SCNNService()
        hasil = scnn.compare_images(p1, p2, threshold=75.0)
        self.assertLess(hasil["skor_kemiripan"], 75.0)
        self.assertFalse(hasil["is_mirip"])
        self.assertEqual(hasil["status_kemiripan"], "Tidak Mirip")


class BlackboxTestingSuite(BaseSistemTestCase):
    """Blackbox Testing fungsional untuk seluruh fitur Pengguna (Guest) & Admin."""

    def test_bb_01_halaman_beranda_dan_informasi_tanpa_login(self):
        """BB-01 & BB-02: Pengguna (Guest) mengakses Beranda & Informasi tanpa login."""
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn(b"Deteksi Kemiripan Desain Grafis 2D", r_home.data)
        self.assertIn(b"Dataset Referensi Belum Tersedia", r_home.data)

        r_info = self.client.get("/informasi")
        self.assertEqual(r_info.status_code, 200)
        self.assertIn(b"Siamese CNN (SCNN)", r_info.data)
        self.assertIn(b"Cosine Similarity", r_info.data)

    def test_bb_02_proteksi_admin_dan_login_logout(self):
        """BB-03 s.d. BB-06: Proteksi rute Admin, Login gagal, Login berhasil, dan Logout."""
        # Akses tanpa login -> redirect ke /admin/login
        r_unauth = self.client.get("/admin/dashboard")
        self.assertEqual(r_unauth.status_code, 302)
        self.assertIn("/admin/login", r_unauth.headers["Location"])

        # Login gagal
        r_fail = self.client.post("/admin/login", data={"username": "admin", "password": "salah"})
        self.assertEqual(r_fail.status_code, 200)
        self.assertIn(b"tidak sesuai", r_fail.data)

        # Login berhasil
        r_ok = self.client.post("/admin/login", data={"username": "admin", "password": "admin123"}, follow_redirects=True)
        self.assertEqual(r_ok.status_code, 200)
        self.assertIn(b"Kelola Dataset Referensi", r_ok.data)

        # Logout
        r_out = self.client.post("/admin/logout", follow_redirects=True)
        self.assertEqual(r_out.status_code, 200)
        self.assertIn(b"Login Portal Admin", r_out.data)
        self.assertEqual(self.client.get("/admin/dashboard").status_code, 302)

    def test_bb_03_crud_dataset_admin_dan_filter_kategori(self):
        """BB-07 s.d. BB-11: Tambah (Logo/Poster/Ilustrasi), Filter Kategori, Edit, Hapus, & Validasi Format."""
        self.client.post("/admin/login", data={"username": "admin", "password": "admin123"})

        # Tambah 3 kategori berbeda
        for judul, kat, kind, fname in [
            ("Logo Nusantara", "logo", "logo", "logo.png"),
            ("Poster Seminar", "poster", "poster", "poster.jpg"),
            ("Ilustrasi Karakter", "ilustrasi", "logo_mod", "ilus.png"),
        ]:
            fmt = "JPEG" if fname.endswith(".jpg") else "PNG"
            r = self.client.post(
                "/admin/dataset/tambah",
                data={"judul_desain": judul, "kategori": kat, "gambar": (_make_sample_image(kind, fmt), fname)},
                content_type="multipart/form-data",
                follow_redirects=True,
            )
            self.assertEqual(r.status_code, 200)
            self.assertIn(judul.encode(), r.data)

        # Tambah dengan file format tidak valid -> ditolak
        r_bad = self.client.post(
            "/admin/dataset/tambah",
            data={"judul_desain": "File Invalid", "kategori": "logo", "gambar": (io.BytesIO(b"abc"), "test.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertIn(b"Format file tidak didukung", r_bad.data)

        # Filter kategori
        r_flt = self.client.get("/admin/dashboard?kategori=poster")
        self.assertIn(b"Poster Seminar", r_flt.data)
        self.assertNotIn(b"Logo Nusantara", r_flt.data)

        with self.app.app_context():
            item_logo = DatasetReferensi.query.filter_by(kategori="logo").first()
            item_poster = DatasetReferensi.query.filter_by(kategori="poster").first()
            emb = json.loads(item_logo.feature_embedding)
            self.assertEqual(len(emb), 256)
            id_logo = item_logo.id_referensi
            id_poster = item_poster.id_referensi

        # Edit dataset
        r_edit = self.client.post(
            f"/admin/dataset/{id_logo}/edit",
            data={"judul_desain": "Logo Nusantara Updated", "kategori": "logo"},
            follow_redirects=True,
        )
        self.assertIn(b"Logo Nusantara Updated", r_edit.data)

        # Hapus dataset
        r_del = self.client.post(f"/admin/dataset/{id_poster}/hapus", follow_redirects=True)
        self.assertNotIn(b"Poster Seminar", r_del.data)

    def test_bb_04_deteksi_pengguna_dan_laporan_statistik_admin(self):
        """BB-12 s.d. BB-15: Deteksi Mirip (>=75%), Tidak Mirip (<75%), dan Laporan Statistik 3 KPI."""
        self._seed_one_reference()

        # Deteksi 1: Mirip (>= 75%)
        r_mirip = self.client.post(
            "/deteksi",
            data={
                "citra_uji": (_make_sample_image("logo_mod"), "u1.png"),
                "citra_referensi": (_make_sample_image("logo"), "r1.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r_mirip.status_code, 200)
        d1 = r_mirip.get_json()["data"]
        self.assertGreaterEqual(d1["skor_kemiripan"], 75.0)
        self.assertEqual(d1["status_kemiripan"], "Mirip / Terindikasi Plagiarisme")

        # Deteksi 2: Tidak Mirip (< 75%)
        r_beda = self.client.post(
            "/deteksi",
            data={
                "citra_uji": (_make_sample_image("logo"), "u2.png"),
                "citra_referensi": (_make_sample_image("poster", "JPEG"), "r2.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r_beda.status_code, 200)
        d2 = r_beda.get_json()["data"]
        self.assertLess(d2["skor_kemiripan"], 75.0)
        self.assertEqual(d2["status_kemiripan"], "Tidak Mirip")

        # Cek Laporan Statistik Admin
        self.client.post("/admin/login", data={"username": "admin", "password": "admin123"})
        r_lap = self.client.get("/admin/laporan")
        self.assertEqual(r_lap.status_code, 200)
        self.assertIn(b"1 Citra", r_lap.data)
        self.assertIn(b"2 Pengecekan", r_lap.data)
        self.assertIn(b"Mirip / Terindikasi Plagiarisme", r_lap.data)
        self.assertIn(b"Tidak Mirip", r_lap.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
