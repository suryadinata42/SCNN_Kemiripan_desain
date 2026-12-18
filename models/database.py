from datetime import datetime
from models import db


class Admin(db.Model):
    __tablename__ = "admin"

    id_admin = db.Column(db.Integer, primary_key=True, autoincrement=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    nama_lengkap = db.Column(db.String(100), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.now, nullable=False)

    # Relasi 1:N ke dataset_referensi
    dataset_referensi = db.relationship(
        "DatasetReferensi",
        back_populates="admin",
        lazy=True,
    )


class DatasetReferensi(db.Model):
    __tablename__ = "dataset_referensi"

    id_referensi = db.Column(db.Integer, primary_key=True, autoincrement=True)
    id_admin = db.Column(
        db.Integer,
        db.ForeignKey("admin.id_admin", ondelete="RESTRICT"),
        nullable=False,
    )
    judul_desain = db.Column(db.String(150), nullable=False)
    kategori = db.Column(
        db.Enum("logo", "poster", "ilustrasi", name="kategori_desain_enum"),
        nullable=False,
    )
    path_gambar = db.Column(db.String(255), nullable=False)
    feature_embedding = db.Column(db.Text, nullable=False)
    tanggal_upload = db.Column(db.DateTime, default=datetime.now, nullable=False)

    # Relasi ke admin dan 1:N ke riwayat_pengujian
    admin = db.relationship("Admin", back_populates="dataset_referensi")
    riwayat_pengujian = db.relationship(
        "RiwayatPengujian",
        back_populates="referensi",
        lazy=True,
    )


class RiwayatPengujian(db.Model):
    __tablename__ = "riwayat_pengujian"

    id_pengujian = db.Column(db.Integer, primary_key=True, autoincrement=True)
    id_referensi = db.Column(
        db.Integer,
        db.ForeignKey("dataset_referensi.id_referensi", ondelete="SET NULL"),
        nullable=True,
    )
    path_citra_uji = db.Column(db.String(255), nullable=False)
    path_citra_referensi = db.Column(db.String(255), nullable=False)
    skor_kemiripan = db.Column(db.Numeric(5, 2), nullable=False)
    status_kemiripan = db.Column(db.String(60), nullable=False)
    waktu_pengujian = db.Column(db.DateTime, default=datetime.now, nullable=False)

    referensi = db.relationship("DatasetReferensi", back_populates="riwayat_pengujian")
