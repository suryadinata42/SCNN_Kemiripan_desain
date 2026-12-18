"""
Skrip Evaluasi Akurasi Model Siamese CNN (SCNN) & Cosine Similarity
Menggunakan citra asli dari folder dataset/ (Logo, Poster, Ilustrasi) untuk membentuk:
  - Pasangan Positif (Mirip): modifikasi resize, rotasi ringan, perubahan hue/warna, & inversi latar/warna.
  - Pasangan Negatif (Tidak Mirip): pasangan dua desain berbeda (antar-logo, antar-poster, & lintas kategori).

Menghitung: Accuracy, Precision, Recall, F1-Score, serta rata-rata skor Cosine Similarity.
"""

import random
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config
from models.scnn import SCNNService


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
        return img.convert("RGB")


def make_variant(img: Image.Image, mode: str) -> Image.Image:
    """Membuat variasi positif (desain sama dengan modifikasi visual ringan/warna)."""
    if mode == "resize_compress":
        w, h = img.size
        small = img.resize((max(64, int(w * 0.65)), max(64, int(h * 0.65))), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BICUBIC)
    elif mode == "rotate_light":
        return img.rotate(4, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    elif mode == "color_shift":
        arr = np.array(img)
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.int32)
        hsv[:, :, 0] = (hsv[:, :, 0] + 60) % 180  # Geser hue signifikan (beda warna objek)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + 25, 0, 255)
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return Image.fromarray(rgb)
    elif mode == "invert_bg":
        # Simulasi kasus logo identik beda warna latar/objek (mis. putih di biru vs biru di putih)
        return ImageOps.invert(img)
    return img


def collect_sample_images(dataset_root: Path, per_cat: int = 12) -> List[Tuple[str, Path]]:
    rng = random.Random(42)
    samples = []
    for sub_name in ("Logo", "Poster", "Ilustrasi"):
        sub = dataset_root / sub_name
        if not sub.is_dir():
            continue
        valid = [p for p in sorted(sub.iterdir()) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        rng.shuffle(valid)
        picked = []
        for p in valid:
            try:
                load_rgb(p)
                picked.append((sub_name.lower(), p))
                if len(picked) >= per_cat:
                    break
            except Exception:
                continue
        samples.extend(picked)
    return samples


def evaluate(threshold: float = 75.0) -> None:
    dataset_root = BASE_DIR / "dataset"
    samples = collect_sample_images(dataset_root, per_cat=12)
    scnn = SCNNService(weights_path=Config.SCNN_WEIGHTS_PATH)

    y_true: List[int] = []
    y_pred: List[int] = []
    pos_scores_by_mode = {
        "resize_compress": [],
        "rotate_light": [],
        "color_shift": [],
        "invert_bg": [],
    }
    neg_scores: List[float] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        modes = list(pos_scores_by_mode.keys())

        # 1. Pasangan Positif (Mirip): 36 gambar x 1 mode bergantian = 36 pasang (9 per mode)
        for idx, (kat, img_path) in enumerate(samples):
            mode = modes[idx % len(modes)]
            orig = load_rgb(img_path)
            mod = make_variant(orig, mode)
            mod_path = tmp / f"mod_{idx}_{mode}.png"
            mod.save(mod_path)

            res = scnn.compare_images(img_path, mod_path, threshold=threshold)
            score = res["skor_kemiripan"]
            pos_scores_by_mode[mode].append(score)
            y_true.append(1)
            y_pred.append(1 if score >= threshold else 0)

        # 2. Pasangan Negatif (Tidak Mirip): 36 pasang berbeda (campuran sesama kategori & lintas kategori)
        rng = random.Random(99)
        n = len(samples)
        for i in range(n):
            j = (i + rng.randint(1, n - 1)) % n
            if j == i:
                j = (i + 1) % n
            res = scnn.compare_images(samples[i][1], samples[j][1], threshold=threshold)
            score = res["skor_kemiripan"]
            neg_scores.append(score)
            y_true.append(0)
            y_pred.append(1 if score >= threshold else 0)

    all_pos = [s for arr in pos_scores_by_mode.values() for s in arr]
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, zero_division=0) * 100.0
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100.0

    print(f"=== HASIL EVALUASI SCNN + COSINE SIMILARITY (Threshold = {threshold:.1f}%) ===")
    print(f"Total Pasangan Uji : {len(y_true)} ({len(all_pos)} Positif/Mirip, {len(neg_scores)} Negatif/Tidak Mirip)")
    print(f"Accuracy           : {acc:.2f}%")
    print(f"Precision          : {prec:.2f}%")
    print(f"Recall             : {rec:.2f}%")
    print(f"F1-Score           : {f1:.2f}%")
    print("\n--- Rata-rata Skor Cosine Similarity ---")
    print(f"Rata-rata Pasangan Positif (Semua)     : {np.mean(all_pos):.2f}%")
    for mode, arr in pos_scores_by_mode.items():
        print(f"  - Mode {mode:<16}             : {np.mean(arr):.2f}% (min={np.min(arr):.2f}%, max={np.max(arr):.2f}%)")
    print(f"Rata-rata Pasangan Negatif (Berbeda)   : {np.mean(neg_scores):.2f}% (min={np.min(neg_scores):.2f}%, max={np.max(neg_scores):.2f}%)")


if __name__ == "__main__":
    evaluate(threshold=Config.SIMILARITY_THRESHOLD)
