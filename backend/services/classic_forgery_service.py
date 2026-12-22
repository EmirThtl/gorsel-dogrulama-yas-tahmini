"""Kullanıcı Hikayesi 2: OpenCV ORB ve AKAZE kullanarak klasik kopyala-taşı (copy-move) sahtecilik tespiti."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.core.config import Settings, get_settings
from backend.services.image_loader_service import LoadedImage


@dataclass(frozen=True)
class ClassicForgeryOutput:
    """ORB ve AKAZE kopyala-taşı tespit metrikleri ile normalleştirilmiş katman noktaları."""

    is_forged: bool
    copy_move_pct: float
    threshold_pct: float
    orb_keypoints: int
    akaze_keypoints: int
    matched_points: int
    risk_label: str
    overlay_data: dict[str, Any]


class ClassicForgeryService:
    """ORB ve AKAZE tanımlayıcılarını kendi içinde eşleştirerek klonlanmış/çoğaltılmış bölgeleri tespit eder."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def _prepare_grayscale(self, rgb_array: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        max_side = self._settings.classic_forgery_max_side
        longest = max(h, w)
        if longest <= max_side:
            return gray
        scale = max_side / float(longest)
        return cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _find_self_matches(
        keypoints: tuple[cv2.KeyPoint, ...],
        descriptors: np.ndarray | None,
        min_spatial_dist: float,
        max_hamming_dist: int,
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        if descriptors is None or len(keypoints) < 4:
            return []

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn_matches = matcher.knnMatch(descriptors, descriptors, k=3)
        pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []

        for candidates in knn_matches:
            if len(candidates) < 2:
                continue
            for match in candidates[1:]:
                if match.distance > max_hamming_dist:
                    continue
                pt1 = keypoints[match.queryIdx].pt
                pt2 = keypoints[match.trainIdx].pt
                dist = float(np.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1]))
                if dist >= min_spatial_dist:
                    pairs.append(((pt1[0], pt1[1]), (pt2[0], pt2[1])))
                    break
        return pairs

    def analyze(self, loaded: LoadedImage) -> ClassicForgeryOutput:
        """ORB ve AKAZE anahtar nokta öz-eşleştirmesini çalıştırır ve adli analiz skorunu döndürür."""
        gray = self._prepare_grayscale(loaded.rgb_array)
        h, w = gray.shape[:2]
        min_spatial = max(20.0, min(w, h) * 0.08)

        orb = cv2.ORB_create(nfeatures=900)
        orb_kp, orb_desc = orb.detectAndCompute(gray, None)
        orb_pairs = self._find_self_matches(orb_kp, orb_desc, min_spatial, max_hamming_dist=28)

        akaze = cv2.AKAZE_create()
        akaze_kp, akaze_desc = akaze.detectAndCompute(gray, None)
        akaze_pairs = self._find_self_matches(akaze_kp, akaze_desc, min_spatial, max_hamming_dist=42)

        all_pairs = orb_pairs + akaze_pairs
        total_kp = max(1, len(orb_kp) + len(akaze_kp))
        raw_ratio = (len(all_pairs) / total_kp) * 100.0
        copy_move_pct = round(min(99.0, raw_ratio * 2.2), 1)
        threshold = self._settings.classic_forgery_threshold_pct
        is_forged = copy_move_pct >= threshold and len(all_pairs) >= 12

        if is_forged:
            risk_label = "Yüksek Copy-Move Şüphesi"
        elif copy_move_pct >= threshold * 0.5:
            risk_label = "Orta Risk — İnceleme Önerilir"
        else:
            risk_label = "Çok Düşük Risk"

        sample_pairs = [
            {
                "x1": round(a[0] / w, 4),
                "y1": round(a[1] / h, 4),
                "x2": round(b[0] / w, 4),
                "y2": round(b[1] / h, 4),
            }
            for a, b in all_pairs[:40]
        ]

        return ClassicForgeryOutput(
            is_forged=is_forged,
            copy_move_pct=copy_move_pct,
            threshold_pct=threshold,
            orb_keypoints=len(orb_kp),
            akaze_keypoints=len(akaze_kp),
            matched_points=len(all_pairs),
            risk_label=risk_label,
            overlay_data={"pairs": sample_pairs},
        )
