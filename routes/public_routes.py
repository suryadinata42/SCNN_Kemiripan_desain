from decimal import Decimal
from flask import (
    Blueprint,
    current_app,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from models import db
from models.database import DatasetReferensi, RiwayatPengujian
from models.scnn import get_scnn_service
from utils.file_handler import validate_and_save_image, delete_uploaded_file

public_bp = Blueprint("public", __name__)


@public_bp.route("/")
def index():
    dataset_count = DatasetReferensi.query.count()
    return render_template(
        "index.html",
        active_nav="beranda",
        dataset_ready=dataset_count > 0,
        dataset_count=dataset_count,
    )


@public_bp.route("/informasi")
def informasi():
    return render_template(
        "informasi.html",
        active_nav="informasi",
    )


@public_bp.route("/deteksi", methods=["POST"])
def deteksi_kemiripan():
    # Prasyarat Use Case 4.5: Admin telah mengelola dataset referensi terlebih dahulu
    if DatasetReferensi.query.count() == 0:
        return (
            jsonify(
                {
                    "success": False,
                    "message": (
                        "Dataset referensi belum tersedia. "
                        "Mohon tunggu Admin mengelola dataset referensi terlebih dahulu."
                    ),
                }
            ),
            400,
        )

    citra_uji = request.files.get("citra_uji")
    citra_referensi = request.files.get("citra_referensi")

    if not citra_uji or not citra_uji.filename:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Citra Uji belum diunggah. Mohon unggah kedua citra terlebih dahulu.",
                }
            ),
            400,
        )

    if not citra_referensi or not citra_referensi.filename:
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Citra Referensi belum diunggah. Mohon unggah kedua citra terlebih dahulu.",
                }
            ),
            400,
        )

    max_mb = current_app.config["MAX_FILE_SIZE_MB"]
    pengujian_dir = current_app.config["UPLOAD_PENGUJIAN_DIR"]
    upload_root = current_app.config["UPLOAD_FOLDER"]

    rel_uji, abs_uji, err_uji = validate_and_save_image(
        citra_uji, pengujian_dir, "pengujian", max_size_mb=max_mb
    )
    if err_uji:
        return jsonify({"success": False, "message": f"Citra Uji: {err_uji}"}), 400

    rel_ref, abs_ref, err_ref = validate_and_save_image(
        citra_referensi, pengujian_dir, "pengujian", max_size_mb=max_mb
    )
    if err_ref:
        delete_uploaded_file(upload_root, rel_uji)
        return jsonify({"success": False, "message": f"Citra Referensi: {err_ref}"}), 400

    try:
        scnn = get_scnn_service(current_app.config.get("SCNN_WEIGHTS_PATH"))
        threshold = current_app.config["SIMILARITY_THRESHOLD"]
        hasil = scnn.compare_images(abs_uji, abs_ref, threshold=threshold)

        # Catat otomatis ke tabel riwayat_pengujian
        log = RiwayatPengujian(
            id_referensi=None,
            path_citra_uji=rel_uji,
            path_citra_referensi=rel_ref,
            skor_kemiripan=Decimal(f"{hasil['skor_kemiripan']:.2f}"),
            status_kemiripan=hasil["status_kemiripan"],
        )
        db.session.add(log)
        db.session.commit()

        return jsonify(
            {
                "success": True,
                "data": {
                    "id_pengujian": log.id_pengujian,
                    "skor_kemiripan": float(hasil["skor_kemiripan"]),
                    "skor_formatted": f"{hasil['skor_kemiripan']:.2f}%",
                    "status_kemiripan": hasil["status_kemiripan"],
                    "is_mirip": hasil["is_mirip"],
                    "url_citra_uji": url_for("public.serve_upload", filename=rel_uji),
                    "url_citra_referensi": url_for("public.serve_upload", filename=rel_ref),
                    "waktu_pengujian": log.waktu_pengujian.strftime("%d/%m/%Y %H:%M:%S"),
                },
            }
        )
    except Exception:
        db.session.rollback()
        delete_uploaded_file(upload_root, rel_uji)
        delete_uploaded_file(upload_root, rel_ref)
        return (
            jsonify(
                {
                    "success": False,
                    "message": "Terjadi kegagalan saat memproses citra di sistem SCNN. Silakan coba ulang.",
                }
            ),
            500,
        )


@public_bp.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(current_app.config["UPLOAD_FOLDER"], filename)
