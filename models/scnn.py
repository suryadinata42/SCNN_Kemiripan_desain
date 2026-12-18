import json
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class SiameseCNN(nn.Module):
    """
    Arsitektur Siamese Convolutional Neural Network (SCNN) kustom (tanpa pretrained)
    dengan weight sharing untuk mengekstrak feature embedding citra desain grafis 2D (224x224 RGB).
    """

    def __init__(self, embedding_dim: int = 256):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Shared Convolutional Encoder (weight sharing untuk kedua cabang)
        self.conv_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.InstanceNorm2d(32, affine=False),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # 56x56

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(64, affine=False),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # 14x14

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(128, affine=False),
            nn.Tanh(),
            nn.AdaptiveAvgPool2d((2, 2)),  # 128 * 2 * 2 = 512
        )

        # Cabang spasial-warna (menangkap distribusi warna & tata letak 2D)
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 4))  # 3 * 4 * 4 = 48

        self.projection = nn.Sequential(
            nn.Linear(512 + 48, embedding_dim, bias=False),
            nn.LayerNorm(embedding_dim, elementwise_affine=False),
        )

        self._init_deterministic_weights()

    def _init_deterministic_weights(self):
        """Inisialisasi bobot ortogonal deterministik (tanpa pretrained)."""
        generator = torch.Generator()
        generator.manual_seed(42)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(module.weight, generator=generator)

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        """Ekstraksi feature embedding dari satu citra input (shape: B x 3 x 224 x 224)."""
        conv_feat = self.conv_encoder(x)
        conv_flat = torch.flatten(conv_feat, 1)

        spatial_feat = self.spatial_pool(x)
        spatial_flat = torch.flatten(spatial_feat, 1)

        combined = torch.cat([conv_flat, spatial_flat], dim=1)
        embedding = self.projection(combined)
        return F.normalize(embedding, p=2, dim=1)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass kembar (weight sharing) untuk pasangan Citra Uji dan Citra Referensi."""
        emb1 = self.forward_once(img1)
        emb2 = self.forward_once(img2)
        return emb1, emb2


class SCNNService:
    """Service wrapper untuk preprocessing citra, ekstraksi embedding SCNN, dan Cosine Similarity."""

    def __init__(self, weights_path: Optional[Path] = None, image_size: int = 224):
        self.image_size = image_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SiameseCNN(embedding_dim=256).to(self.device)

        if weights_path and Path(weights_path).is_file():
            try:
                state = torch.load(str(weights_path), map_location=self.device, weights_only=True)
                self.model.load_state_dict(state, strict=False)
            except Exception:
                pass

        self.model.eval()

    def preprocess_image(self, image_path: Path) -> torch.Tensor:
        """
        Preprocessing citra 2D:
        1. Baca gambar dengan Pillow (konversi ke RGB agar konsisten dengan PNG transparan).
        2. Resize ke 224x224 menggunakan OpenCV (INTER_AREA).
        3. Normalisasi piksel ke rentang [-1.0, 1.0] lalu ubah ke tensor (1, 3, 224, 224).
        """
        with Image.open(str(image_path)) as pil_img:
            if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
                background = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
                pil_img = Image.alpha_composite(background, pil_img.convert("RGBA")).convert("RGB")
            else:
                pil_img = pil_img.convert("RGB")
            img_np = np.array(pil_img)

        resized = cv2.resize(img_np, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        normalized = (resized.astype(np.float32) / 127.5) - 1.0
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def extract_embedding(self, image_path: Path) -> List[float]:
        """Mengekstrak vektor feature embedding (256-dim) dari satu file gambar."""
        tensor = self.preprocess_image(image_path)
        with torch.no_grad():
            emb = self.model.forward_once(tensor)
        return emb.squeeze(0).cpu().numpy().astype(float).tolist()

    def extract_embedding_json(self, image_path: Path) -> str:
        """Mengekstrak feature embedding dan menyerialisasinya ke string JSON untuk database."""
        embedding = self.extract_embedding(image_path)
        return json.dumps([round(v, 6) for v in embedding])

    @staticmethod
    def cosine_similarity_percent(vec1: List[float], vec2: List[float]) -> float:
        """
        Menghitung Cosine Similarity antara dua vektor embedding dan
        mengonversinya ke persentase 0.00% - 100.00%.
        """
        a = np.asarray(vec1, dtype=np.float64)
        b = np.asarray(vec2, dtype=np.float64)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        cos_sim = float(np.dot(a, b) / (norm_a * norm_b))
        clamped = max(0.0, min(1.0, cos_sim))
        return round(clamped * 100.0, 2)

    def compare_images(self, path_uji: Path, path_referensi: Path, threshold: float = 75.0) -> dict:
        """
        Membandingkan Citra Uji dan Citra Referensi menggunakan Siamese CNN & Cosine Similarity.
        """
        t1 = self.preprocess_image(path_uji)
        t2 = self.preprocess_image(path_referensi)

        with torch.no_grad():
            emb1, emb2 = self.model(t1, t2)

        vec1 = emb1.squeeze(0).cpu().numpy().tolist()
        vec2 = emb2.squeeze(0).cpu().numpy().tolist()

        skor = self.cosine_similarity_percent(vec1, vec2)
        is_mirip = skor >= threshold
        status = "Mirip / Terindikasi Plagiarisme" if is_mirip else "Tidak Mirip"

        return {
            "skor_kemiripan": skor,
            "status_kemiripan": status,
            "is_mirip": is_mirip,
            "embedding_uji": vec1,
            "embedding_referensi": vec2,
        }


_scnn_instance: Optional[SCNNService] = None


def get_scnn_service(weights_path: Optional[Path] = None) -> SCNNService:
    global _scnn_instance
    if _scnn_instance is None:
        _scnn_instance = SCNNService(weights_path=weights_path)
    return _scnn_instance
