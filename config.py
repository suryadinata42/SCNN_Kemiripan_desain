import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "tatatulis-scnn-dev-secret-key-2026")

    # Database: SQLite default, mendukung MySQL/Laragon via DATABASE_URL
    INSTANCE_DIR = BASE_DIR / "instance"
    DEFAULT_SQLITE_URI = f"sqlite:///{(INSTANCE_DIR / 'tatatulis.db').as_posix()}"
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL") or DEFAULT_SQLITE_URI
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Upload file
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    UPLOAD_REFERENSI_DIR = UPLOAD_FOLDER / "referensi"
    UPLOAD_PENGUJIAN_DIR = UPLOAD_FOLDER / "pengujian"
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_FILE_SIZE_MB = int(os.getenv("MAX_CONTENT_LENGTH_MB", "5"))
    MAX_CONTENT_LENGTH = MAX_FILE_SIZE_MB * 1024 * 1024 * 2 + (1024 * 1024)  # 2 file + overhead form

    # Threshold kemiripan tetap di backend (tanpa slider di UI)
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "75.0"))

    # Default Admin Seeder
    DEFAULT_ADMIN_USERNAME = os.getenv("DEFAULT_ADMIN_USERNAME", "admin")
    DEFAULT_ADMIN_PASSWORD = os.getenv("DEFAULT_ADMIN_PASSWORD", "admin123")
    DEFAULT_ADMIN_NAMA = os.getenv("DEFAULT_ADMIN_NAMA", "Administrator Sistem")

    # Path opsional bobot model SCNN hasil training khusus
    SCNN_WEIGHTS_PATH = BASE_DIR / "models" / "scnn_weights.pth"
