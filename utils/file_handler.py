import os
import uuid
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename


ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


def is_allowed_file(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_and_save_image(file_storage, target_dir: Path, relative_prefix: str, max_size_mb: int = 5):
    """
    Validasi ekstensi (JPG/JPEG/PNG), ukuran file (maks max_size_mb),
    keabsahan isi citra via Pillow, lalu simpan dengan nama unik.
    Mengembalikan tuple: (relative_path, absolute_path, error_message)
    """
    if not file_storage or not file_storage.filename:
        return None, None, "File gambar belum dipilih."

    original_name = secure_filename(file_storage.filename)
    if not is_allowed_file(original_name):
        return None, None, "Format file tidak didukung. Gunakan format JPG, JPEG, atau PNG."

    # Cek ukuran file
    file_storage.stream.seek(0, os.SEEK_END)
    file_size = file_storage.stream.tell()
    file_storage.stream.seek(0)

    max_bytes = max_size_mb * 1024 * 1024
    if file_size == 0:
        return None, None, "File gambar kosong atau rusak."
    if file_size > max_bytes:
        return None, None, f"Ukuran file melebihi batas maksimal {max_size_mb} MB."

    # Verifikasi file benar-benar gambar valid
    try:
        img = Image.open(file_storage.stream)
        img.verify()
    except (UnidentifiedImageError, Exception):
        return None, None, "File bukan gambar yang valid atau file rusak."
    finally:
        file_storage.stream.seek(0)

    ext = original_name.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"

    target_dir.mkdir(parents=True, exist_ok=True)
    abs_path = target_dir / unique_name
    file_storage.save(str(abs_path))

    rel_path = f"{relative_prefix.rstrip('/')}/{unique_name}"
    return rel_path, abs_path, None


def delete_uploaded_file(upload_root: Path, relative_path: str) -> None:
    """Menghapus file upload secara aman jika file ada di dalam direktori uploads."""
    if not relative_path:
        return
    try:
        full_path = (upload_root / relative_path).resolve()
        root_resolved = upload_root.resolve()
        if str(full_path).startswith(str(root_resolved)) and full_path.is_file():
            full_path.unlink()
    except OSError:
        pass
