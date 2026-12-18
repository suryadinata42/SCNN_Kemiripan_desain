"""
Skrip Seeding Otomatis Dataset Referensi SCNN
Membaca gambar dari folder:
  - dataset/Logo/      -> kategori 'logo'
  - dataset/Poster/    -> kategori 'poster'
  - dataset/Ilustrasi/ -> kategori 'ilustrasi'

Melakukan validasi gambar, menyalin ke uploads/referensi/, menjalankan
preprocessing & ekstraksi feature embedding SCNN secara batch, lalu menyimpan
ke tabel dataset_referensi secara idempoten (tidak menduplikasi data yang sudah ada).
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import app
from models import db
from models.database import Admin, DatasetReferensi
from models.scnn import get_scnn_service

ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}
CATEGORY_MAP = {
    "logo": "logo",
    "poster": "poster",
    "ilustrasi": "ilustrasi",
}
HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{24,}$")


def format_title(stem: str, kategori: str, index: int) -> str:
    """Membuat judul desain yang rapi dari nama file."""
    cleaned = stem.strip()
    if HEX_HASH_RE.match(cleaned) or cleaned.lower() == "download":
        return f"{kategori.capitalize()} #{index:03d} ({cleaned[:8]})"
    title = re.sub(r"[-_]+", " ", cleaned)
    title = re.sub(r"\s+", " ", title).strip()
    return title[:145].title()


def is_valid_image(path: Path) -> bool:
    if path.suffix.lower() not in ALLOWED_EXTS:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def seed_from_dataset(dataset_root: Path, batch_size: int = 32, limit_per_category: int = 0) -> None:
    if not dataset_root.is_dir():
        print(f"[ERROR] Folder dataset tidak ditemukan: {dataset_root}")
        return

    with app.app_context():
        admin = Admin.query.first()
        if not admin:
            print("[ERROR] Akun Admin belum ada di database.")
            return

        scnn = get_scnn_service(app.config.get("SCNN_WEIGHTS_PATH"))
        upload_ref_dir: Path = app.config["UPLOAD_REFERENSI_DIR"]
        upload_ref_dir.mkdir(parents=True, exist_ok=True)

        # Kumpulkan path gambar yang sudah ada agar idempoten
        existing_paths = {
            row[0] for row in db.session.query(DatasetReferensi.path_gambar).all()
        }

        total_inserted = 0
        total_skipped_existing = 0
        total_skipped_invalid = 0

        # Temukan subfolder yang cocok (case-insensitive)
        subfolders = [p for p in sorted(dataset_root.iterdir()) if p.is_dir()]
        for sub in subfolders:
            kat_key = sub.name.strip().lower()
            if kat_key not in CATEGORY_MAP:
                continue
            kategori = CATEGORY_MAP[kat_key]

            files = sorted([f for f in sub.iterdir() if f.is_file()])
            if limit_per_category > 0:
                files = files[:limit_per_category]

            pending: List[Tuple[Path, str, str, str]] = []
            valid_idx = 0

            for src_file in files:
                if not is_valid_image(src_file):
                    total_skipped_invalid += 1
                    continue

                valid_idx += 1
                # Nama file deterministik berdasarkan kategori + nama asli agar idempoten
                file_hash = hashlib.md5(f"{kategori}:{src_file.name}".encode("utf-8")).hexdigest()[:16]
                ext = src_file.suffix.lower().lstrip(".")
                dest_name = f"{kategori}_{file_hash}.{ext}"
                rel_path = f"referensi/{dest_name}"

                if rel_path in existing_paths:
                    total_skipped_existing += 1
                    continue

                dest_path = upload_ref_dir / dest_name
                if not dest_path.exists():
                    shutil.copy2(src_file, dest_path)

                judul = format_title(src_file.stem, kategori, valid_idx)
                pending.append((dest_path, rel_path, judul, kategori))

            print(f"[{kategori.upper()}] Siap diproses: {len(pending)} gambar baru...")

            # Proses ekstraksi SCNN secara batch agar jauh lebih cepat
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                tensors = []
                valid_chunk = []

                for item in chunk:
                    dest_path = item[0]
                    try:
                        tensors.append(scnn.preprocess_image(dest_path))
                        valid_chunk.append(item)
                    except Exception:
                        total_skipped_invalid += 1

                if not tensors:
                    continue

                batch_tensor = torch.cat(tensors, dim=0)
                with torch.no_grad():
                    embeddings = scnn.model.forward_once(batch_tensor).cpu().numpy()

                records = []
                for (_, rel_path, judul, kat), emb in zip(valid_chunk, embeddings):
                    emb_json = json.dumps([round(float(v), 6) for v in emb])
                    records.append(
                        DatasetReferensi(
                            id_admin=admin.id_admin,
                            judul_desain=judul,
                            kategori=kat,
                            path_gambar=rel_path,
                            feature_embedding=emb_json,
                        )
                    )
                    existing_paths.add(rel_path)

                db.session.bulk_save_objects(records)
                db.session.commit()
                total_inserted += len(records)

            print(f"[{kategori.upper()}] Selesai.")

        total_db = DatasetReferensi.query.count()
        print("\n=== RINGKASAN SEEDING DATASET SCNN ===")
        print(f"Baru ditambahkan      : {total_inserted}")
        print(f"Dilewati (sudah ada)  : {total_skipped_existing}")
        print(f"Dilewati (non-valid)  : {total_skipped_invalid}")
        print(f"Total di database     : {total_db} citra referensi")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed dataset referensi SCNN dari folder dataset/.")
    parser.add_argument("--dataset-dir", type=str, default=str(BASE_DIR / "dataset"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-per-category", type=int, default=0, help="0 = semua gambar valid")
    args = parser.parse_args()

    seed_from_dataset(
        dataset_root=Path(args.dataset_dir),
        batch_size=args.batch_size,
        limit_per_category=args.limit_per_category,
    )
