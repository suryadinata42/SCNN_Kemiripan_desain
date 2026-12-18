import os
from flask import Flask, flash, jsonify, redirect, request, url_for
from sqlalchemy import event
from sqlalchemy.engine import Engine
from werkzeug.security import generate_password_hash

from config import Config
from models import db
from models.database import Admin
from routes.public_routes import public_bp
from routes.admin_routes import admin_bp


@event.listens_for(Engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    """Aktifkan foreign key constraint pada SQLite agar konsisten dengan MySQL."""
    if dbapi_connection.__class__.__module__.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def seed_default_admin(app: Flask) -> None:
    """Membuat akun Admin default secara otomatis jika tabel admin masih kosong."""
    if Admin.query.count() == 0:
        default_admin = Admin(
            username=app.config["DEFAULT_ADMIN_USERNAME"],
            password=generate_password_hash(app.config["DEFAULT_ADMIN_PASSWORD"]),
            nama_lengkap=app.config["DEFAULT_ADMIN_NAMA"],
        )
        db.session.add(default_admin)
        db.session.commit()


def create_app(config_class=Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Pastikan folder penyimpanan tersedia
    app.config["INSTANCE_DIR"].mkdir(parents=True, exist_ok=True)
    app.config["UPLOAD_REFERENSI_DIR"].mkdir(parents=True, exist_ok=True)
    app.config["UPLOAD_PENGUJIAN_DIR"].mkdir(parents=True, exist_ok=True)

    db.init_app(app)

    # Daftarkan Blueprint
    app.register_blueprint(public_bp)
    app.register_blueprint(admin_bp)

    # Error handler untuk ukuran upload terlalu besar
    @app.errorhandler(413)
    def request_entity_too_large(error):
        max_mb = app.config["MAX_FILE_SIZE_MB"]
        msg = f"Ukuran file terlalu besar. Maksimal {max_mb} MB per gambar."
        if request.path.startswith("/deteksi"):
            return jsonify({"success": False, "message": msg}), 413
        flash(msg, "danger")
        return redirect(request.referrer or url_for("public.index"))

    with app.app_context():
        db.create_all()
        seed_default_admin(app)

    return app


app = create_app()

if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "True").lower() == "true"
    app.run(host="127.0.0.1", port=5000, debug=debug_mode)
