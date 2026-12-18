"""
Skrip Ekspor Data Mentah Perhitungan Manual SCNN & Cosine Similarity
Mengekspor seluruh data eksekusi asli dari model SCNN aktif (SCNN kustom 256-dim tanpa pretrained)
ke dalam file doc/data_hitung_manual_scnn.md untuk keperluan laporan Tata Tulis Ilmiah.

Catatan:
- Tidak mengubah models/scnn.py, evaluate_scnn.py, maupun bobot/checkpoint model.
- Menggunakan SCNNService & logika pasangan uji yang identik dengan evaluate_scnn.py.
"""

import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config
from evaluate_scnn import collect_sample_images, load_rgb, make_variant
from models.scnn import SCNNService


def _fmt_matrix_md(mat: np.ndarray, row_prefix: str = "r", col_prefix: str = "c") -> str:
    rows, cols = mat.shape
    header = "| |" + "".join(f" {col_prefix}{c} |" for c in range(cols))
    sep = "| :--- |" + "".join(" :---: |" for _ in range(cols))
    lines = [header, sep]
    for r in range(rows):
        row_vals = "".join(f" {mat[r, c]:.6f} |" for c in range(cols))
        lines.append(f"| **{row_prefix}{r}** |{row_vals}")
    return "\n".join(lines)


def _get_image_meta(path: Path) -> Dict[str, object]:
    with Image.open(path) as img:
        w, h = img.size
        mode = img.mode
    return {"width": w, "height": h, "mode": mode}


def _extract_pixel_samples(path: Path, coords: List[Tuple[int, int]], image_size: int = 224) -> List[Dict[str, object]]:
    with Image.open(path) as raw_img:
        raw_mode = raw_img.mode
        raw_w, raw_h = raw_img.size
        raw_px_access = raw_img.load()

        if raw_img.mode in ("RGBA", "LA") or (raw_img.mode == "P" and "transparency" in raw_img.info):
            bg = Image.new("RGBA", raw_img.size, (255, 255, 255, 255))
            rgb_img = Image.alpha_composite(bg, raw_img.convert("RGBA")).convert("RGB")
        else:
            rgb_img = raw_img.convert("RGB")
        img_np = np.array(rgb_img)

    resized = cv2.resize(img_np, (image_size, image_size), interpolation=cv2.INTER_AREA)
    normalized = (resized.astype(np.float32) / 127.5) - 1.0

    rows = []
    for x, y in coords:
        # Koordinat asli (x, y) jika berada dalam dimensi asli, atau dipetakan proporsional bila gambar < 224
        orig_x = min(x, raw_w - 1)
        orig_y = min(y, raw_h - 1)
        raw_val = raw_px_access[orig_x, orig_y]
        r_res, g_res, b_res = int(resized[y, x, 0]), int(resized[y, x, 1]), int(resized[y, x, 2])
        r_n, g_n, b_n = float(normalized[y, x, 0]), float(normalized[y, x, 1]), float(normalized[y, x, 2])
        rows.append(
            {
                "coord": (x, y),
                "orig_coord": (orig_x, orig_y),
                "raw_mode": raw_mode,
                "raw_val": raw_val,
                "resized_rgb": (r_res, g_res, b_res),
                "norm_rgb": (r_n, g_n, b_n),
            }
        )
    return rows


def _compute_backend_control(vec_a: List[float], vec_b: List[float], threshold: float) -> Dict[str, object]:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    dot_ab = float(np.dot(a, b))
    sum_a2 = float(np.sum(a ** 2))
    sum_b2 = float(np.sum(b ** 2))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    norm_prod = norm_a * norm_b
    cos_sim = 0.0 if (norm_a == 0.0 or norm_b == 0.0) else float(dot_ab / norm_prod)
    clamped = max(0.0, min(1.0, cos_sim))
    skor_pct = round(clamped * 100.0, 2)
    is_mirip = skor_pct >= threshold
    status = "Mirip / Terindikasi Plagiarisme" if is_mirip else "Tidak Mirip"
    return {
        "dot_ab": dot_ab,
        "sum_a2": sum_a2,
        "sum_b2": sum_b2,
        "norm_a": norm_a,
        "norm_b": norm_b,
        "norm_prod": norm_prod,
        "cos_sim": cos_sim,
        "clamped": clamped,
        "skor_pct": skor_pct,
        "is_mirip": is_mirip,
        "status": status,
    }


def _build_embedding_table_md(vec_a: List[float], vec_b: List[float]) -> str:
    lines = [
        "| i | A[i] (Uji) | B[i] (Ref) | A[i]*B[i] | A[i]^2 | B[i]^2 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, (av, bv) in enumerate(zip(vec_a, vec_b), start=1):
        lines.append(
            f"| {idx} | {av:.6f} | {bv:.6f} | {av * bv:.6f} | {av * av:.6f} | {bv * bv:.6f} |"
        )
    return "\n".join(lines)


def _trace_architecture(scnn: SCNNService) -> List[Dict[str, str]]:
    x = torch.zeros((1, 3, 224, 224), dtype=torch.float32, device=scnn.device)
    rows = []
    with torch.no_grad():
        cur = x
        for i, layer in enumerate(scnn.model.conv_encoder):
            cur = layer(cur)
            lname = layer.__class__.__name__
            if isinstance(layer, torch.nn.Conv2d):
                rows.append(
                    {
                        "tahap": f"conv_encoder[{i}] ({lname})",
                        "in_ch": str(layer.in_channels),
                        "out_ch": str(layer.out_channels),
                        "kernel": str(layer.kernel_size),
                        "stride": str(layer.stride),
                        "padding": str(layer.padding),
                        "info": f"bias={layer.bias is not None}",
                        "out_shape": str(tuple(cur.shape)),
                    }
                )
            elif isinstance(layer, torch.nn.InstanceNorm2d):
                rows.append(
                    {
                        "tahap": f"conv_encoder[{i}] ({lname})",
                        "in_ch": str(layer.num_features),
                        "out_ch": str(layer.num_features),
                        "kernel": "-",
                        "stride": "-",
                        "padding": "-",
                        "info": f"affine={layer.affine}, eps={layer.eps}",
                        "out_shape": str(tuple(cur.shape)),
                    }
                )
            elif isinstance(layer, torch.nn.Tanh):
                rows.append(
                    {
                        "tahap": f"conv_encoder[{i}] ({lname})",
                        "in_ch": "-",
                        "out_ch": "-",
                        "kernel": "-",
                        "stride": "-",
                        "padding": "-",
                        "info": "Aktivasi Tanh (bukan ReLU)",
                        "out_shape": str(tuple(cur.shape)),
                    }
                )
            elif isinstance(layer, torch.nn.AvgPool2d):
                rows.append(
                    {
                        "tahap": f"conv_encoder[{i}] ({lname})",
                        "in_ch": "-",
                        "out_ch": "-",
                        "kernel": str(layer.kernel_size),
                        "stride": str(layer.stride),
                        "padding": str(layer.padding),
                        "info": "Average Pooling",
                        "out_shape": str(tuple(cur.shape)),
                    }
                )
            elif isinstance(layer, torch.nn.AdaptiveAvgPool2d):
                rows.append(
                    {
                        "tahap": f"conv_encoder[{i}] ({lname})",
                        "in_ch": "-",
                        "out_ch": "-",
                        "kernel": "-",
                        "stride": "-",
                        "padding": "-",
                        "info": f"output_size={layer.output_size}",
                        "out_shape": str(tuple(cur.shape)),
                    }
                )
        conv_flat = torch.flatten(cur, 1)
        rows.append(
            {
                "tahap": "torch.flatten(conv_feat, 1)",
                "in_ch": "-",
                "out_ch": "-",
                "kernel": "-",
                "stride": "-",
                "padding": "-",
                "info": "Flatten fitur konvolusi",
                "out_shape": str(tuple(conv_flat.shape)),
            }
        )
        sp = scnn.model.spatial_pool(x)
        rows.append(
            {
                "tahap": "spatial_pool (AdaptiveAvgPool2d)",
                "in_ch": "3",
                "out_ch": "3",
                "kernel": "-",
                "stride": "-",
                "padding": "-",
                "info": "Cabang paralel warna & tata letak (output_size=(4, 4))",
                "out_shape": str(tuple(sp.shape)),
            }
        )
        sp_flat = torch.flatten(sp, 1)
        rows.append(
            {
                "tahap": "torch.flatten(spatial_feat, 1)",
                "in_ch": "-",
                "out_ch": "-",
                "kernel": "-",
                "stride": "-",
                "padding": "-",
                "info": "Flatten cabang spasial-warna",
                "out_shape": str(tuple(sp_flat.shape)),
            }
        )
        comb = torch.cat([conv_flat, sp_flat], dim=1)
        rows.append(
            {
                "tahap": "torch.cat([conv_flat, spatial_flat], dim=1)",
                "in_ch": "-",
                "out_ch": "-",
                "kernel": "-",
                "stride": "-",
                "padding": "-",
                "info": "Penggabungan 512 + 48 fitur",
                "out_shape": str(tuple(comb.shape)),
            }
        )
        p_cur = comb
        for i, layer in enumerate(scnn.model.projection):
            p_cur = layer(p_cur)
            lname = layer.__class__.__name__
            if isinstance(layer, torch.nn.Linear):
                rows.append(
                    {
                        "tahap": f"projection[{i}] ({lname})",
                        "in_ch": str(layer.in_features),
                        "out_ch": str(layer.out_features),
                        "kernel": "-",
                        "stride": "-",
                        "padding": "-",
                        "info": f"bias={layer.bias is not None}",
                        "out_shape": str(tuple(p_cur.shape)),
                    }
                )
            elif isinstance(layer, torch.nn.LayerNorm):
                rows.append(
                    {
                        "tahap": f"projection[{i}] ({lname})",
                        "in_ch": str(layer.normalized_shape),
                        "out_ch": str(layer.normalized_shape),
                        "kernel": "-",
                        "stride": "-",
                        "padding": "-",
                        "info": f"elementwise_affine={layer.elementwise_affine}, eps={layer.eps}",
                        "out_shape": str(tuple(p_cur.shape)),
                    }
                )
        out = F.normalize(p_cur, p=2, dim=1)
        rows.append(
            {
                "tahap": "F.normalize(embedding, p=2, dim=1)",
                "in_ch": "256",
                "out_ch": "256",
                "kernel": "-",
                "stride": "-",
                "padding": "-",
                "info": "Normalisasi L2 (tanpa ReLU akhir)",
                "out_shape": str(tuple(out.shape)),
            }
        )
    return rows


def main() -> None:
    threshold = Config.SIMILARITY_THRESHOLD
    dataset_root = BASE_DIR / "dataset"
    samples = collect_sample_images(dataset_root, per_cat=12)
    scnn = SCNNService(weights_path=Config.SCNN_WEIGHTS_PATH)

    weights_exists = Config.SCNN_WEIGHTS_PATH.is_file()
    modes = ["resize_compress", "rotate_light", "color_shift", "invert_bg"]

    # Jalankan 72 pasangan identik dengan evaluate_scnn.py sekaligus kumpulkan Data 1 & Data 2
    rekap_72: List[Dict[str, object]] = []
    data1_info = None
    data2_info = None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pair_no = 0

        # 1. 36 Pasangan Positif
        for idx, (kat, img_path) in enumerate(samples):
            pair_no += 1
            mode = modes[idx % len(modes)]
            orig = load_rgb(img_path)
            mod = make_variant(orig, mode)
            mod_path = tmp / f"mod_{idx}_{mode}.png"
            mod.save(mod_path)

            res = scnn.compare_images(img_path, mod_path, threshold=threshold)
            score = res["skor_kemiripan"]
            pred = "Mirip" if score >= threshold else "Tidak Mirip"
            cm = "TP" if score >= threshold else "FN"
            rel_ref = img_path.relative_to(BASE_DIR).as_posix()

            rekap_72.append(
                {
                    "no": pair_no,
                    "kelompok": f"Positif ({mode})",
                    "file_uji": f"{img_path.name} [{mode}]",
                    "file_ref": rel_ref,
                    "skor": score,
                    "aktual": "Positif (Mirip)",
                    "prediksi": pred,
                    "cm": cm,
                }
            )

            # Pilih Data 1: skenario rotate_light dengan dimensi asli >= 224x224 & skor >= 75%
            if data1_info is None and mode == "rotate_light" and score >= threshold:
                meta_ref = _get_image_meta(img_path)
                if meta_ref["width"] >= 224 and meta_ref["height"] >= 224:
                    meta_uji = _get_image_meta(mod_path)
                    coords = [(0, 0), (50, 50), (112, 112), (150, 100), (200, 200)]
                    px_uji = _extract_pixel_samples(mod_path, coords)
                    px_ref = _extract_pixel_samples(img_path, coords)

                    # Ekstraksi sampel konvolusi lapisan pertama pada Citra Uji (output ch 0, pos (0, 0))
                    t_uji = scnn.preprocess_image(mod_path)
                    conv0 = scnn.model.conv_encoder[0]
                    norm0 = scnn.model.conv_encoder[1]
                    act0 = scnn.model.conv_encoder[2]

                    with torch.no_grad():
                        padded = F.pad(t_uji, (2, 2, 2, 2), mode="constant", value=0.0)
                        patch_5x5 = padded[0, :, 0:5, 0:5].cpu().numpy()  # (3, 5, 5)
                        kernel_5x5 = conv0.weight[0].detach().cpu().numpy()  # (3, 5, 5)
                        conv_out_full = conv0(t_uji)
                        norm_out_full = norm0(conv_out_full)
                        act_out_full = act0(norm_out_full)

                        conv_val = float(conv_out_full[0, 0, 0, 0].item())
                        ch0_map = conv_out_full[0, 0].cpu().numpy()
                        ch0_mean = float(np.mean(ch0_map))
                        ch0_var = float(np.var(ch0_map, ddof=0))
                        norm_val = float(norm_out_full[0, 0, 0, 0].item())
                        act_val = float(act_out_full[0, 0, 0, 0].item())

                    data1_info = {
                        "kategori": kat,
                        "mode_modifikasi": mode,
                        "file_uji_label": f"mod_{idx}_{mode}.png (hasil rotasi +4° dari {rel_ref})",
                        "file_ref_path": rel_ref,
                        "meta_uji": meta_uji,
                        "meta_ref": meta_ref,
                        "px_uji": px_uji,
                        "px_ref": px_ref,
                        "patch_5x5": patch_5x5,
                        "kernel_5x5": kernel_5x5,
                        "bias": None if conv0.bias is None else float(conv0.bias[0].item()),
                        "sum_r": float(np.sum(patch_5x5[0] * kernel_5x5[0])),
                        "sum_g": float(np.sum(patch_5x5[1] * kernel_5x5[1])),
                        "sum_b": float(np.sum(patch_5x5[2] * kernel_5x5[2])),
                        "conv_val": conv_val,
                        "ch0_mean": ch0_mean,
                        "ch0_var": ch0_var,
                        "norm_val": norm_val,
                        "act_val": act_val,
                        "vec_uji": res["embedding_uji"],
                        "vec_ref": res["embedding_referensi"],
                        "ctrl": _compute_backend_control(res["embedding_uji"], res["embedding_referensi"], threshold),
                        "compare_result": res,
                    }

        # 2. 36 Pasangan Negatif
        rng = random.Random(99)
        n = len(samples)
        for i in range(n):
            pair_no += 1
            j = (i + rng.randint(1, n - 1)) % n
            if j == i:
                j = (i + 1) % n
            kat_i, path_i = samples[i]
            kat_j, path_j = samples[j]
            res = scnn.compare_images(path_i, path_j, threshold=threshold)
            score = res["skor_kemiripan"]
            pred = "Mirip" if score >= threshold else "Tidak Mirip"
            cm = "FP" if score >= threshold else "TN"
            rel_i = path_i.relative_to(BASE_DIR).as_posix()
            rel_j = path_j.relative_to(BASE_DIR).as_posix()

            rekap_72.append(
                {
                    "no": pair_no,
                    "kelompok": f"Negatif ({kat_i} vs {kat_j})",
                    "file_uji": rel_i,
                    "file_ref": rel_j,
                    "skor": score,
                    "aktual": "Negatif (Tidak Mirip)",
                    "prediksi": pred,
                    "cm": cm,
                }
            )

            # Pilih Data 2: pasangan negatif dengan 10% < skor < 65% agar perhitungan manual tidak bernilai 0
            if data2_info is None and 10.0 < score < 65.0:
                data2_info = {
                    "kategori_uji": kat_i,
                    "kategori_ref": kat_j,
                    "file_uji_path": rel_i,
                    "file_ref_path": rel_j,
                    "meta_uji": _get_image_meta(path_i),
                    "meta_ref": _get_image_meta(path_j),
                    "vec_uji": res["embedding_uji"],
                    "vec_ref": res["embedding_referensi"],
                    "ctrl": _compute_backend_control(res["embedding_uji"], res["embedding_referensi"], threshold),
                    "compare_result": res,
                }

    # Hitung rekap CM dari 72 pasangan
    tp = sum(1 for r in rekap_72 if r["cm"] == "TP")
    fn = sum(1 for r in rekap_72 if r["cm"] == "FN")
    fp = sum(1 for r in rekap_72 if r["cm"] == "FP")
    tn = sum(1 for r in rekap_72 if r["cm"] == "TN")

    arch_rows = _trace_architecture(scnn)

    # Susun dokumen Markdown lengkap tanpa pemotongan
    md: List[str] = []
    md.append("# Data Mentah Perhitungan Manual — Model SCNN Kustom (256 Dimensi) & Cosine Similarity")
    md.append("")
    md.append(
        "Dokumen ini diekspor secara otomatis oleh `export_hitung_manual.py` langsung dari eksekusi nyata "
        "model aktif `models/scnn.py` (**Siamese CNN kustom tanpa *pretrained***, 256 dimensi) tanpa mengubah kode maupun bobot model."
    )
    md.append("")

    # === BAGIAN A ===
    md.append("## A. Identitas Data & Lingkungan")
    md.append("")
    md.append("### A.1 Konfigurasi Model & Lingkungan Eksekusi")
    md.append(f"- **Model Aktif:** `SiameseCNN(embedding_dim=256)` pada `models/scnn.py` (kustom tanpa *pretrained*).")
    md.append(
        f"- **Status Bobot / Checkpoint:** File `{Config.SCNN_WEIGHTS_PATH.relative_to(BASE_DIR).as_posix()}` "
        f"**{'DITEMUKAN' if weights_exists else 'TIDAK ADA (diinisialisasi ortogonal deterministik tanpa training/pretrained)'}**."
    )
    md.append("- **Random Seed Inisialisasi Bobot:** `torch.Generator().manual_seed(42)` dengan `nn.init.orthogonal_(module.weight, generator=generator)` untuk seluruh layer `Conv2d` dan `Linear` (`bias=False`).")
    md.append(f"- **Device Eksekusi:** `{scnn.device}`")
    md.append(f"- **Threshold Klasifikasi:** `{threshold:.1f}%` (`>= 75.0%` → `Mirip / Terindikasi Plagiarisme`; `< 75.0%` → `Tidak Mirip`).")
    md.append("- **Tipe Data Floating Point:** `torch.float32` (tensor & bobot PyTorch pada `preprocess_image()` dan `SiameseCNN`), lalu `numpy.float64` (pada `cosine_similarity_percent()`).")
    md.append("")

    md.append("### A.2 Identitas Data 1 (Pasangan Positif / Mirip — Skor >= 75,00%)")
    md.append(f"- **Kategori:** `{data1_info['kategori']}`")
    md.append(f"- **Jenis Modifikasi:** `{data1_info['mode_modifikasi']}` (rotasi ringan +4° dengan *BICUBIC resampling* & latar putih `(255, 255, 255)`)")
    md.append(f"- **Citra Uji:** `{data1_info['file_uji_label']}` — Dimensi asli: `{data1_info['meta_uji']['width']} × {data1_info['meta_uji']['height']}` px, Mode warna asli: `{data1_info['meta_uji']['mode']}`")
    md.append(f"- **Citra Referensi:** `{data1_info['file_ref_path']}` — Dimensi asli: `{data1_info['meta_ref']['width']} × {data1_info['meta_ref']['height']}` px, Mode warna asli: `{data1_info['meta_ref']['mode']}`")
    md.append("")

    md.append("### A.3 Identitas Data 2 (Pasangan Negatif / Tidak Mirip — Skor < 75,00%)")
    md.append(f"- **Citra Uji:** `{data2_info['file_uji_path']}` (Kategori: `{data2_info['kategori_uji']}`) — Dimensi asli: `{data2_info['meta_uji']['width']} × {data2_info['meta_uji']['height']}` px, Mode warna asli: `{data2_info['meta_uji']['mode']}`")
    md.append(f"- **Citra Referensi:** `{data2_info['file_ref_path']}` (Kategori: `{data2_info['kategori_ref']}`) — Dimensi asli: `{data2_info['meta_ref']['width']} × {data2_info['meta_ref']['height']}` px, Mode warna asli: `{data2_info['meta_ref']['mode']}`")
    md.append("")

    # === BAGIAN B ===
    md.append("## B. Ringkasan Arsitektur Model SCNN Aktif (`models/scnn.py`)")
    md.append("")
    md.append("Satu cabang `forward_once(x)` (digunakan bersama/*weight sharing* untuk Citra Uji dan Citra Referensi) menerima tensor input `(1, 3, 224, 224)` dan menghasilkan vektor *embedding* `(1, 256)` yang **tidak melewati ReLU**, melainkan melewati aktivasi `Tanh` pada lapisan konvolusi, `LayerNorm`, serta **normalisasi L2 (`F.normalize(..., p=2, dim=1)`)** di akhir:")
    md.append("")
    md.append("| No | Layer / Operasi | `in_channels` / `in_features` | `out_channels` / `out_features` | `kernel_size` | `stride` | `padding` | Keterangan | Output Tensor Shape |")
    md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |")
    for idx, row in enumerate(arch_rows, start=1):
        md.append(
            f"| {idx} | `{row['tahap']}` | `{row['in_ch']}` | `{row['out_ch']}` | `{row['kernel']}` | `{row['stride']}` | `{row['padding']}` | {row['info']} | `{row['out_shape']}` |"
        )
    md.append("")
    md.append("### Potongan Kode Asli Normalisasi (`preprocess_image()` di `models/scnn.py`, baris 110–113)")
    md.append("```python")
    md.append("resized = cv2.resize(img_np, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)")
    md.append("normalized = (resized.astype(np.float32) / 127.5) - 1.0")
    md.append("tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)")
    md.append("return tensor.to(self.device)")
    md.append("```")
    md.append("")
    md.append("### Potongan Kode Asli Perhitungan Skor (`cosine_similarity_percent()` di `models/scnn.py`, baris 133–142)")
    md.append("```python")
    md.append("a = np.asarray(vec1, dtype=np.float64)")
    md.append("b = np.asarray(vec2, dtype=np.float64)")
    md.append("norm_a = np.linalg.norm(a)")
    md.append("norm_b = np.linalg.norm(b)")
    md.append("if norm_a == 0.0 or norm_b == 0.0:")
    md.append("    return 0.0")
    md.append("")
    md.append("cos_sim = float(np.dot(a, b) / (norm_a * norm_b))")
    md.append("clamped = max(0.0, min(1.0, cos_sim))")
    md.append("return round(clamped * 100.0, 2)")
    md.append("```")
    md.append("")

    # === BAGIAN C ===
    md.append("## C. Data Prapemrosesan (5 Piksel Sampel — Data 1)")
    md.append("")
    md.append("Rumus normalisasi per kanal piksel: $x_{\\text{norm}} = \\frac{x_{\\text{resized}}}{127.5} - 1.0 \\in [-1.0, 1.0]$.")
    md.append("")
    md.append("### C.1 5 Piksel Sampel — Citra Uji (Data 1)")
    md.append("| Koordinat (x, y) | Nilai Mentah Sebelum Resize (0–255) | RGB Sesudah Resize 224×224 (0–255) | Nilai Normalisasi `[-1, 1]` (R, G, B) |")
    md.append("| :---: | :---: | :---: | :---: |")
    for p in data1_info["px_uji"]:
        r_n, g_n, b_n = p["norm_rgb"]
        md.append(
            f"| `{p['coord']}` | `{p['raw_val']}` (mode `{p['raw_mode']}`) | `{p['resized_rgb']}` | `({r_n:.6f}, {g_n:.6f}, {b_n:.6f})` |"
        )
    md.append("")
    md.append("### C.2 5 Piksel Sampel — Citra Referensi (Data 1)")
    md.append("| Koordinat (x, y) | Nilai Mentah Sebelum Resize (0–255) | RGB Sesudah Resize 224×224 (0–255) | Nilai Normalisasi `[-1, 1]` (R, G, B) |")
    md.append("| :---: | :---: | :---: | :---: |")
    for p in data1_info["px_ref"]:
        r_n, g_n, b_n = p["norm_rgb"]
        md.append(
            f"| `{p['coord']}` | `{p['raw_val']}` (mode `{p['raw_mode']}`) | `{p['resized_rgb']}` | `({r_n:.6f}, {g_n:.6f}, {b_n:.6f})` |"
        )
    md.append("")

    # === BAGIAN D ===
    md.append("## D. Sampel Perhitungan Konvolusi Lapisan Pertama (Data 1 — Citra Uji)")
    md.append("")
    md.append(
        "Lapisan pertama adalah `conv_encoder[0]`: `Conv2d(in_channels=3, out_channels=32, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2), bias=False)`, "
        "diikuti `InstanceNorm2d(32, eps=1e-05, affine=False)` dan aktivasi `Tanh()`."
    )
    md.append("Sampel diambil pada **posisi output `(row=0, col=0)`** untuk **filter/channel keluaran ke-0 (`out_ch=0`)**.")
    md.append("")

    ch_names = ["Kanal R (Channel 0)", "Kanal G (Channel 1)", "Kanal B (Channel 2)"]
    for c_idx, c_label in enumerate(ch_names):
        md.append(f"### D.{c_idx + 1} {c_label}")
        md.append(f"**Matriks Input Patch 5×5 (setelah `padding=2`, baris 0–1 & kolom 0–1 bernilai 0):**")
        md.append("")
        md.append(_fmt_matrix_md(data1_info["patch_5x5"][c_idx], "r", "c"))
        md.append("")
        md.append(f"**Matriks Bobot Kernel 5×5 (`conv_encoder[0].weight[0, {c_idx}]`):**")
        md.append("")
        md.append(_fmt_matrix_md(data1_info["kernel_5x5"][c_idx], "k", "j"))
        md.append("")

    sum_total = data1_info["sum_r"] + data1_info["sum_g"] + data1_info["sum_b"]
    md.append("### D.4 Ringkasan Perhitungan Konvolusi, InstanceNorm2d, dan Aktivasi Tanh pada `(out_ch=0, row=0, col=0)`")
    md.append(f"- **Hasil Dot-Product Kanal R (`sum_R`):** `{data1_info['sum_r']:.6f}`")
    md.append(f"- **Hasil Dot-Product Kanal G (`sum_G`):** `{data1_info['sum_g']:.6f}`")
    md.append(f"- **Hasil Dot-Product Kanal B (`sum_B`):** `{data1_info['sum_b']:.6f}`")
    md.append(f"- **Nilai Bias (`conv_encoder[0].bias`):** `None` (`0.000000`, karena `bias=False`)")
    md.append(f"- **Total Sebelum Normalisasi & Aktivasi (`z = sum_R + sum_G + sum_B`):** `{sum_total:.6f}` (verifikasi langsung output `conv_encoder[0](t_uji)[0, 0, 0, 0]` = `{data1_info['conv_val']:.6f}`)")
    md.append(f"- **Statistik Feature Map Channel 0 (ukuran 112×112) untuk `InstanceNorm2d`:** `mean = {data1_info['ch0_mean']:.6f}`, `var = {data1_info['ch0_var']:.6f}`, `eps = 0.000010`")
    md.append(f"- **Hasil Sesudah `InstanceNorm2d` (`(z - mean) / sqrt(var + eps)`):** `{data1_info['norm_val']:.6f}`")
    md.append(f"- **Hasil Akhir Sesudah Aktivasi `Tanh(norm_val)`:** `{data1_info['act_val']:.6f}`")
    md.append("")

    # === BAGIAN E & F (DATA 1) ===
    md.append("## E. Vektor Embedding Lengkap & Tabel Perantara Cosine Similarity (256 Dimensi Penuh)")
    md.append("")
    md.append("### E.1 Data 1 — Pasangan Positif / Mirip (256 Baris Penuh)")
    md.append("")
    md.append(_build_embedding_table_md(data1_info["vec_uji"], data1_info["vec_ref"]))
    md.append("")
    md.append("#### Array JSON Presisi Penuh (`float32`) — Data 1")
    md.append("```json")
    md.append(json.dumps({"A_uji": data1_info["vec_uji"], "B_ref": data1_info["vec_ref"]}, indent=2))
    md.append("```")
    md.append("")

    md.append("### E.2 Data 2 — Pasangan Negatif / Tidak Mirip (256 Baris Penuh)")
    md.append("")
    md.append(_build_embedding_table_md(data2_info["vec_uji"], data2_info["vec_ref"]))
    md.append("")
    md.append("#### Array JSON Presisi Penuh (`float32`) — Data 2")
    md.append("```json")
    md.append(json.dumps({"A_uji": data2_info["vec_uji"], "B_ref": data2_info["vec_ref"]}, indent=2))
    md.append("```")
    md.append("")

    # === BAGIAN F ===
    md.append("## F. Angka Kontrol Backend (`cosine_similarity_percent()` & `compare_images()`)")
    md.append("")
    for label, d_obj in [
        ("F.1 Data 1 — Pasangan Positif / Mirip", data1_info),
        ("F.2 Data 2 — Pasangan Negatif / Tidak Mirip", data2_info),
    ]:
        c = d_obj["ctrl"]
        md.append(f"### {label}")
        md.append(f"- **Total `sum(A[i] * B[i])` / `dot(A, B)`:** `{c['dot_ab']:.10f}` (6 desimal: `{c['dot_ab']:.6f}`)")
        md.append(f"- **Total `sum(A[i]^2)`:** `{c['sum_a2']:.10f}` → **`norm_a = sqrt(sum(A[i]^2))`:** `{c['norm_a']:.10f}`")
        md.append(f"- **Total `sum(B[i]^2)`:** `{c['sum_b2']:.10f}` → **`norm_b = sqrt(sum(B[i]^2))`:** `{c['norm_b']:.10f}`")
        md.append(f"- **Perkalian Norma (`norm_a * norm_b`):** `{c['norm_prod']:.10f}`")
        md.append(f"- **Nilai `cos_sim` mentah (`dot / (norm_a * norm_b)`):** `{c['cos_sim']:.10f}`")
        md.append(f"- **Nilai setelah `clamp [0.0, 1.0]`:** `{c['clamped']:.10f}`")
        md.append(f"- **Skor Persentase Akhir (`round(clamped * 100.0, 2)`):** **`{c['skor_pct']:.2f}%`** (output `compare_images()`: `{d_obj['compare_result']['skor_kemiripan']:.2f}%`)")
        cmp_op = ">=" if c["is_mirip"] else "<"
        md.append(f"- **Perbandingan dengan Threshold:** `{c['skor_pct']:.2f}% {cmp_op} {threshold:.1f}%` → **`status_kemiripan = \"{c['status']}\"`**")
        md.append("")

    # === BAGIAN G ===
    md.append("## G. Rekap 72 Pasangan Uji (`evaluate_scnn.py`)")
    md.append("")
    md.append(f"Total verifikasi *Confusion Matrix*: **TP = {tp}**, **FN = {fn}**, **FP = {fp}**, **TN = {tn}** (Total = **{tp + fn + fp + tn}** pasangan).")
    md.append("")
    md.append("| No | Kelompok | File_Uji | File_Ref | Skor_% | Aktual | Prediksi | Kategori_CM |")
    md.append("| :---: | :--- | :--- | :--- | :---: | :--- | :--- | :---: |")
    for r in rekap_72:
        md.append(
            f"| {r['no']} | {r['kelompok']} | `{r['file_uji']}` | `{r['file_ref']}` | {r['skor']:.2f}% | {r['aktual']} | {r['prediksi']} | **{r['cm']}** |"
        )
    md.append("")

    out_path = BASE_DIR / "doc" / "data_hitung_manual_scnn.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md), encoding="utf-8")

    print(f"[OK] Berhasil mengekspor ke: {out_path}")
    print(f"Data 1 (Positif): {data1_info['file_ref_path']} ({data1_info['mode_modifikasi']}) -> skor={data1_info['ctrl']['skor_pct']:.2f}% ({data1_info['ctrl']['status']})")
    print(f"Data 2 (Negatif): {data2_info['file_uji_path']} vs {data2_info['file_ref_path']} -> skor={data2_info['ctrl']['skor_pct']:.2f}% ({data2_info['ctrl']['status']})")
    print(f"Rekap 72 pasangan: TP={tp}, FN={fn}, FP={fp}, TN={tn}, Total={tp + fn + fp + tn}")


if __name__ == "__main__":
    main()
