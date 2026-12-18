from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sqlalchemy import func
from werkzeug.security import check_password_hash

from models import db
from models.database import Admin, DatasetReferensi, RiwayatPengujian
from models.scnn import get_scnn_service
from utils.auth import admin_required
from utils.file_handler import validate_and_save_image, delete_uploaded_file

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")

VALID_KATEGORI = {"logo", "poster", "ilustrasi"}


@admin_bp.route("/login", methods=["GET", "POST"])
def login():
    if session.get("admin_id"):
        return redirect(url_for("admin.dashboard"))

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if not username or not password:
            flash("Username dan password wajib diisi.", "danger")
            return render_template("admin_login.html", active_nav="admin", username=username)

        admin = Admin.query.filter_by(username=username).first()
        if not admin or not check_password_hash(admin.password, password):
            flash("Username atau password tidak sesuai. Silakan coba lagi.", "danger")
            return render_template("admin_login.html", active_nav="admin", username=username)

        session.clear()
        session["admin_id"] = admin.id_admin
        session["admin_username"] = admin.username
        session["admin_nama"] = admin.nama_lengkap
        flash(f"Selamat datang, {admin.nama_lengkap}!", "success")
        return redirect(url_for("admin.dashboard"))

    return render_template("admin_login.html", active_nav="admin", username="")


@admin_bp.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    flash("Anda telah berhasil keluar dari Portal Admin.", "info")
    return redirect(url_for("admin.login"))


@admin_bp.route("/dashboard")
@admin_required
def dashboard():
    kategori = (request.args.get("kategori") or "semua").lower()
    if kategori not in VALID_KATEGORI and kategori != "semua":
        kategori = "semua"

    page = request.args.get("page", 1, type=int)
    per_page = 25

    query = DatasetReferensi.query
    if kategori != "semua":
        query = query.filter_by(kategori=kategori)

    pagination = query.order_by(DatasetReferensi.tanggal_upload.desc(), DatasetReferensi.id_referensi.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    total_all = DatasetReferensi.query.count()

    return render_template(
        "admin_dashboard.html",
        active_sidebar="kelola",
        dataset_list=pagination.items,
        pagination=pagination,
        active_kategori=kategori,
        total_all=total_all,
    )


@admin_bp.route("/dataset/tambah", methods=["POST"])
@admin_required
def tambah_dataset():
    judul_desain = (request.form.get("judul_desain") or "").strip()
    kategori = (request.form.get("kategori") or "").strip().lower()
    gambar = request.files.get("gambar")

    if not judul_desain:
        flash("Judul desain wajib diisi.", "danger")
        return redirect(url_for("admin.dashboard"))

    if kategori not in VALID_KATEGORI:
        flash("Kategori tidak valid. Pilih Logo, Poster, atau Ilustrasi.", "danger")
        return redirect(url_for("admin.dashboard"))

    max_mb = current_app.config["MAX_FILE_SIZE_MB"]
    ref_dir = current_app.config["UPLOAD_REFERENSI_DIR"]
    upload_root = current_app.config["UPLOAD_FOLDER"]

    rel_path, abs_path, err = validate_and_save_image(
        gambar, ref_dir, "referensi", max_size_mb=max_mb
    )
    if err:
        flash(err, "danger")
        return redirect(url_for("admin.dashboard"))

    try:
        scnn = get_scnn_service(current_app.config.get("SCNN_WEIGHTS_PATH"))
        embedding_json = scnn.extract_embedding_json(abs_path)

        item = DatasetReferensi(
            id_admin=session["admin_id"],
            judul_desain=judul_desain,
            kategori=kategori,
            path_gambar=rel_path,
            feature_embedding=embedding_json,
        )
        db.session.add(item)
        db.session.commit()
        flash("Data referensi berhasil ditambahkan dan feature embedding SCNN telah diekstrak.", "success")
    except Exception:
        db.session.rollback()
        delete_uploaded_file(upload_root, rel_path)
        flash("Gagal memproses gambar atau menyimpan data referensi.", "danger")

    return redirect(url_for("admin.dashboard"))


@admin_bp.route("/dataset/<int:id_referensi>/edit", methods=["POST"])
@admin_required
def edit_dataset(id_referensi: int):
    item = db.session.get(DatasetReferensi, id_referensi)
    if not item:
        flash("Data referensi tidak ditemukan.", "danger")
        return redirect(url_for("admin.dashboard"))

    judul_desain = (request.form.get("judul_desain") or "").strip()
    kategori = (request.form.get("kategori") or "").strip().lower()
    gambar = request.files.get("gambar")

    if not judul_desain:
        flash("Judul desain wajib diisi.", "danger")
        return redirect(url_for("admin.dashboard"))

    if kategori not in VALID_KATEGORI:
        flash("Kategori tidak valid. Pilih Logo, Poster, atau Ilustrasi.", "danger")
        return redirect(url_for("admin.dashboard"))

    upload_root = current_app.config["UPLOAD_FOLDER"]
    old_path = item.path_gambar
    new_rel_path = None

    if gambar and gambar.filename:
        max_mb = current_app.config["MAX_FILE_SIZE_MB"]
        ref_dir = current_app.config["UPLOAD_REFERENSI_DIR"]
        new_rel_path, abs_path, err = validate_and_save_image(
            gambar, ref_dir, "referensi", max_size_mb=max_mb
        )
        if err:
            flash(err, "danger")
            return redirect(url_for("admin.dashboard"))

        try:
            scnn = get_scnn_service(current_app.config.get("SCNN_WEIGHTS_PATH"))
            item.feature_embedding = scnn.extract_embedding_json(abs_path)
            item.path_gambar = new_rel_path
        except Exception:
            delete_uploaded_file(upload_root, new_rel_path)
            flash("Gagal mengekstrak feature embedding pada gambar baru.", "danger")
            return redirect(url_for("admin.dashboard"))

    try:
        item.judul_desain = judul_desain
        item.kategori = kategori
        db.session.commit()
        if new_rel_path and old_path and old_path != new_rel_path:
            delete_uploaded_file(upload_root, old_path)
        flash("Data referensi berhasil diperbarui.", "success")
    except Exception:
        db.session.rollback()
        if new_rel_path:
            delete_uploaded_file(upload_root, new_rel_path)
        flash("Terjadi kesalahan saat memperbarui data referensi.", "danger")

    return redirect(url_for("admin.dashboard"))


@admin_bp.route("/dataset/<int:id_referensi>/hapus", methods=["POST"])
@admin_required
def hapus_dataset(id_referensi: int):
    item = db.session.get(DatasetReferensi, id_referensi)
    if not item:
        flash("Data referensi tidak ditemukan.", "danger")
        return redirect(url_for("admin.dashboard"))

    old_path = item.path_gambar
    upload_root = current_app.config["UPLOAD_FOLDER"]

    try:
        db.session.delete(item)
        db.session.commit()
        delete_uploaded_file(upload_root, old_path)
        flash("Data referensi berhasil dihapus.", "success")
    except Exception:
        db.session.rollback()
        flash("Terjadi kesalahan saat menghapus data referensi.", "danger")

    return redirect(url_for("admin.dashboard"))


@admin_bp.route("/laporan")
@admin_required
def laporan():
    total_dataset = DatasetReferensi.query.count()
    total_pengujian = RiwayatPengujian.query.count()
    avg_score = db.session.query(func.avg(RiwayatPengujian.skor_kemiripan)).scalar()
    rata_rata_kemiripan = round(float(avg_score), 2) if avg_score is not None else 0.0

    riwayat_list = (
        RiwayatPengujian.query.order_by(RiwayatPengujian.waktu_pengujian.desc()).all()
    )

    return render_template(
        "admin_laporan.html",
        active_sidebar="laporan",
        total_dataset=total_dataset,
        total_pengujian=total_pengujian,
        rata_rata_kemiripan=rata_rata_kemiripan,
        riwayat_list=riwayat_list,
    )
