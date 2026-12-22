"""Kullanıcı Hikayeleri 3, 5 ve 6: Çift Modelli Yapay Zeka Sahtecilik Topluluğu, YOLOv8n Kişi Tespiti ve Yaş Tahmini.

Mimari (4 GB RAM VDS için CPU dostu ve RTX 3050 için CUDA FP16 uyumlu):
1. Yapay Zeka Modeli 1 (Birincil CPU-ONNX Piksel Adli Analizi ve Açık Küme Yapay Zeka Dedektörü):
   - `raiw-source-classify` üzerinden `wiltodelta/ai-image-detector` (61 MB ONNX, gerçek akıllı telefon/kamera
     fotoğraflarında ~%0 yanlış pozitif oranı; WhatsApp'tan yeniden kodlanmış çıktılar dahil 10+ yapay zeka üreticisini tespit eder).
   - Kullanılamadığında yedek: 2B FFT + DCT spektral analizci.
2. Yapay Zeka Modeli 2 (İkincil Derin Görme + Uzamsal Adli Analiz Motoru):
   - Önceden eğitilmiş Swin yapay zeka dedektörü (`Organika/sdxl-detector`), bağımsız SRM çok çekirdekli
     gürültü artığı, ELA tekdüzeliği ve yerel yama doku adli analizi ile birleştirilir.
   - Yanlış pozitif önleyici mutabakat, gerçek akıllı telefon HDR fotoğraflarının (Model 1 gerçek dediğinde
     ve fiziksel SRM/doku gerçek kamerayı doğruladığında) tek bir Swin sıçraması ile yanlış işaretlenmesini engeller.
3. Yaş Tahmini:
   - Birincil MiVOLO v2 (yüz + gövde) modeli ve yedek olarak %30 yüz kenar payı ile 9 yaş aralığında
     olasılık ağırlıklı beklenen yaş hesaplayan FairFace Vision Transformer (`nateraw/vit-age-classifier`).
"""

from dataclasses import dataclass
import logging
import math
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.core.config import Settings, get_settings
from backend.core.model_manager import AIModelManager
from backend.services.forensic_signal_service import ForensicSignalService
from backend.services.image_loader_service import LoadedImage

logger = logging.getLogger(__name__)

_AI_LABEL_KEYWORDS: tuple[str, ...] = (
    "artificial",
    "ai",
    "fake",
    "generated",
    "synthetic",
    "deepfake",
    "sdxl",
    "diffusion",
)
_REAL_LABEL_KEYWORDS: tuple[str, ...] = ("human", "hum", "real", "natural", "authentic", "camera")

_FAIRFACE_BUCKET_MIDPOINTS: tuple[tuple[str, float], ...] = (
    ("0-2", 1.5),
    ("3-9", 6.0),
    ("10-19", 16.0),
    ("20-29", 24.5),
    ("30-39", 34.5),
    ("40-49", 44.5),
    ("50-59", 54.5),
    ("60-69", 64.5),
    ("more than 70", 75.0),
    ("70+", 75.0),
)


@dataclass(frozen=True)
class AIForgeryOutput:
    """Tam alt sinyal dökümü ile birleştirilmiş 2 modelli yapay zeka sahtecilik değerlendirmesi."""

    is_ai_generated: bool
    xception_fake_pct: float
    custom_cnn_fake_pct: float
    ensemble_pct: float
    verdict: str
    heatmap_data: dict[str, Any]


@dataclass(frozen=True)
class DetectedPersonOutput:
    """Normalleştirilmiş sınırlayıcı kutusu ve tahmini yaşı ile tek bir tespit edilmiş kişi/yüz."""

    index: int
    label: str
    age_group: str
    estimated_age: float | None
    confidence: float
    face_detected: bool
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float


@dataclass(frozen=True)
class PeopleAndAgeOutput:
    """Toplam kişi sayısı ve kişi başına yaş tahminleri."""

    person_count: int
    faces_detected: int
    persons: list[DetectedPersonOutput]
    demographics_summary: str


def _age_to_group(age: float | None) -> str:
    if age is None:
        return "Bilinmiyor"
    if age < 13:
        return "Çocuk"
    if age < 20:
        return "Genç"
    if age < 35:
        return "Genç Yetişkin"
    if age < 55:
        return "Yetişkin"
    return "İleri Yaş"


def compute_age_range(age: float | None) -> tuple[int | None, int | None, str | None]:
    """MAE kalibreli dinamik yaş aralığını hesaplar (0-12: +-2, 13-45: +-3, 46+: +-5)."""
    if age is None:
        return None, None, None
    rounded = max(1, int(round(float(age))))
    if rounded <= 12:
        margin = 2
    elif rounded <= 45:
        margin = 3
    else:
        margin = 5
    age_min = max(1, rounded - margin)
    age_max = min(100, rounded + margin)
    return age_min, age_max, f"{age_min} - {age_max} Yaş"


def _extract_ai_probability_from_logits(probs: list[float], id2label: dict[int, str]) -> float:
    """Herhangi bir HF ikili sınıflandırıcısından yapay zeka üretim olasılığını [0..1] dinamik olarak çıkarır."""
    ai_prob = 0.0
    real_prob = 0.0
    matched_ai = False
    matched_real = False

    for idx, prob in enumerate(probs):
        label = str(id2label.get(idx, id2label.get(str(idx), ""))).strip().lower()
        tokens = set(re.split(r"[^a-z0-9]+", label))
        if label in _AI_LABEL_KEYWORDS or any(kw in tokens or kw in label for kw in _AI_LABEL_KEYWORDS):
            ai_prob += prob
            matched_ai = True
        elif label in _REAL_LABEL_KEYWORDS or any(kw in tokens or kw in label for kw in _REAL_LABEL_KEYWORDS):
            real_prob += prob
            matched_real = True

    if matched_ai:
        return max(0.0, min(1.0, ai_prob))
    if matched_real:
        return max(0.0, min(1.0, 1.0 - real_prob))
    return max(0.0, min(1.0, probs[0] if probs else 0.5))


def _expected_age_from_fairface_logits(probs: list[float], id2label: dict[int, str]) -> float:
    """FairFace ViT çıktısından düşük olasılıklı yüksek yaş kuyruk gürültüsünü filtreleyerek sürekli beklenen yaşı hesaplar."""
    exact_map = dict(_FAIRFACE_BUCKET_MIDPOINTS)
    bucket_probs: list[tuple[float, float]] = []

    for idx, prob in enumerate(probs):
        label = str(id2label.get(idx, id2label.get(str(idx), ""))).strip().lower()
        midpoint = exact_map.get(label)
        if midpoint is None:
            nums = [int(n) for n in re.findall(r"\d+", label)]
            if len(nums) >= 2:
                midpoint = (nums[0] + nums[1]) / 2.0
            elif len(nums) == 1:
                midpoint = float(nums[0]) + 5.0
            else:
                midpoint = 28.0
        bucket_probs.append((float(prob), midpoint))

    # 60-70+ aralığındaki %1'lik kuyruk olasılıklarının genç yetişkinleri yukarı çekmemesi için prob >= 0.05 olan ilk 3 kovayı tut
    bucket_probs.sort(key=lambda item: item[0], reverse=True)
    significant = [item for item in bucket_probs[:3] if item[0] >= 0.05] or bucket_probs[:1]
    total_prob = sum(p for p, _ in significant)
    weighted_sum = sum(p * mid for p, mid in significant)

    expected = weighted_sum / total_prob if total_prob > 0 else 28.0
    return round(max(1.0, min(85.0, expected)), 1)


def _clamp_square_crop(
    pil_image: Image.Image, center_x: float, center_y: float, side: int
) -> Image.Image:
    """(center_x, center_y) etrafında görsel sınırları içinde kalan kare bir PIL kırpması döndürür."""
    w, h = pil_image.size
    safe_side = max(128, min(side, w, h))
    half = safe_side / 2.0
    left = int(round(max(0.0, min(w - safe_side, center_x - half))))
    top = int(round(max(0.0, min(h - safe_side, center_y - half))))
    return pil_image.crop((left, top, left + safe_side, top + safe_side))


def _crop_padded_face_pil(
    rgb_array: np.ndarray, bx1: int, by1: int, bx2: int, by2: int, pad_ratio: float = 0.35
) -> Image.Image:
    """FairFace ViT eğitim geometrisine uygun, dolgu paylı kare RGB baş ve yüz kırpması çıkarır."""
    h, w = rgb_array.shape[:2]
    fw = max(1, bx2 - bx1)
    fh = max(1, by2 - by1)
    side = int(round(max(fw, fh) * (1.0 + 2.0 * pad_ratio)))
    cx = (bx1 + bx2) / 2.0
    cy = (by1 + by2) / 2.0 - fh * 0.05
    half = side / 2.0
    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))
    return Image.fromarray(rgb_array[y1:y2, x1:x2], mode="RGB")


def _align_and_crop_face_rgb(
    rgb_array: np.ndarray,
    box: tuple[int, int, int, int],
    landmarks_5pt: list[tuple[float, float]] | None,
    *,
    output_size: int,
    scale_factor: float,
    y_shift_ratio: float = 0.0,
    align_eyes: bool = True,
    constant_border: bool = False,
) -> np.ndarray:
    """Yaş modelleri için (isteğe bağlı YuNet 5 noktalı göz hizalamalı) kare afin yüz kırpması oluşturur."""
    bx1, by1, bx2, by2 = box
    fw = max(1.0, float(bx2 - bx1))
    fh = max(1.0, float(by2 - by1))
    cx = (bx1 + bx2) / 2.0
    cy = (by1 + by2) / 2.0 - fh * y_shift_ratio

    angle_deg = 0.0
    if align_eyes and landmarks_5pt is not None and len(landmarks_5pt) >= 2:
        dx = landmarks_5pt[1][0] - landmarks_5pt[0][0]
        dy = landmarks_5pt[1][1] - landmarks_5pt[0][1]
        if abs(dx) > 1e-3:
            raw_angle = math.degrees(math.atan2(dy, dx))
            if 2.0 <= abs(raw_angle) <= 35.0:
                angle_deg = raw_angle

    scale = float(output_size) / max(1.0, max(fw, fh) * scale_factor)
    matrix = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    matrix[0, 2] += (output_size / 2.0) - cx
    matrix[1, 2] += (output_size / 2.0) - cy
    border_mode = cv2.BORDER_CONSTANT if constant_border else cv2.BORDER_REPLICATE
    return cv2.warpAffine(
        rgb_array,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LANCZOS4,
        borderMode=border_mode,
        borderValue=(0, 0, 0),
    )


def _crop_mivolo_face_bgr(
    rgb_array: np.ndarray, face_bbox_px: tuple[int, int, int, int]
) -> np.ndarray:
    """Resmi MiVOLO sıkı BGR yüz kırpmasını çıkarır (MiVOLOImageProcessor siyah letterbox uygular)."""
    h, w = rgb_array.shape[:2]
    x1, y1, x2, y2 = face_bbox_px
    fw = max(1, x2 - x1)
    fh = max(1, y2 - y1)
    # %4-6'lık ince alın/çene payı doğal MiVOLO ölçeğini korurken YOLO-yüz kutularıyla eşleşir
    cx1 = max(0, int(round(x1 - fw * 0.04)))
    cy1 = max(0, int(round(y1 - fh * 0.06)))
    cx2 = min(w, int(round(x2 + fw * 0.04)))
    cy2 = min(h, int(round(y2 + fh * 0.04)))
    if cx2 <= cx1 or cy2 <= cy1:
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))
    return cv2.cvtColor(rgb_array[cy1:cy2, cx1:cx2], cv2.COLOR_RGB2BGR)


def _crop_body_bgr(
    rgb_array: np.ndarray,
    body_bbox_px: tuple[int, int, int, int] | None,
    all_face_boxes: list[tuple[int, int, int, int]] | None = None,
    other_body_boxes: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray | None:
    """Yüzleri ve çakışan komşu kişileri maskeleyerek resmi MiVOLO BGR gövde kırpmasını çıkarır."""
    if body_bbox_px is None:
        return None
    h, w = rgb_array.shape[:2]
    x1 = max(0, min(w, int(body_bbox_px[0])))
    y1 = max(0, min(h, int(body_bbox_px[1])))
    x2 = max(0, min(w, int(body_bbox_px[2])))
    y2 = max(0, min(h, int(body_bbox_px[3])))
    crop_w, crop_h = x2 - x1, y2 - y1
    # Resmi MiVOLO MIN_PERSON_SIZE = 50 kuralı
    if crop_w < 50 or crop_h < 50:
        return None

    obj_bgr = cv2.cvtColor(rgb_array[y1:y2, x1:x2], cv2.COLOR_RGB2BGR).copy()
    cur_box = (x1, y1, x2, y2)
    crop_round_rate = 0.30

    # 1. Kesişen tüm yüz kutularını maskele (resmi MiVOLO gereği kişinin kendi yüzü dahil)
    for fbox in all_face_boxes or ():
        if _bbox_iou(cur_box, fbox) <= 1e-6:
            continue
        ox1 = max(fbox[0] - x1, 0)
        oy1 = max(fbox[1] - y1, 0)
        ox2 = min(fbox[2] - x1, crop_w)
        oy2 = min(fbox[3] - y1, crop_h)
        if ox2 > ox1 and oy2 > oy1:
            obj_bgr[oy1:oy2, ox1:ox2] = 0

    # 2. Çakışan komşu kişi kutularını MiVOLO CROP_ROUND_RATE = 0.30 ile maskele
    for pbox in other_body_boxes or ():
        if pbox == cur_box or _bbox_iou(cur_box, pbox) <= 1e-6:
            continue
        ox1 = max(pbox[0] - x1, 0)
        oy1 = max(pbox[1] - y1, 0)
        ox2 = min(pbox[2] - x1, crop_w)
        oy2 = min(pbox[3] - y1, crop_h)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        if (oy1 / crop_h) < crop_round_rate:
            oy1 = 0
        if ((crop_h - oy2) / crop_h) < crop_round_rate:
            oy2 = crop_h
        if (ox1 / crop_w) < crop_round_rate:
            ox1 = 0
        if ((crop_w - ox2) / crop_w) < crop_round_rate:
            ox2 = crop_w
        obj_bgr[oy1:oy2, ox1:ox2] = 0

    # Resmi MiVOLO MIN_PERSON_CROP_AFTERCUT_RATIO = 0.40 -> aşırı örtülüyse None döndür
    remain_ratio = float(np.count_nonzero(obj_bgr)) / float(obj_bgr.size)
    if remain_ratio < 0.40:
        return None
    return obj_bgr


def _extract_mivolo_ages(raw_age_values: Any) -> list[float]:
    """MiVOLO age_output değerini (skaler, 1B [B] veya 2B [B, 1]) sınırlandırılmış yaş ondalık listesine normalleştirir."""
    if isinstance(raw_age_values, (int, float)):
        flat = [float(raw_age_values)]
    elif isinstance(raw_age_values, list):
        flat = []
        for item in raw_age_values:
            if isinstance(item, list) and item:
                flat.append(float(item[0]))
            elif isinstance(item, (int, float)):
                flat.append(float(item))
    else:
        flat = []
    return [round(max(1.0, min(85.0, val)), 1) for val in flat]


def _average_tta_ages(orig_ages: list[float], flip_ages: list[float]) -> list[float]:
    """Orijinal ve yatay çevrilmiş TTA yaş tahminlerinin deterministik ortalamasını alır."""
    if len(orig_ages) != len(flip_ages):
        return orig_ages
    return [
        round(max(1.0, min(85.0, (a + b) / 2.0)), 1)
        for a, b in zip(orig_ages, flip_ages, strict=True)
    ]


def _calibrate_mivolo_age(raw_age: float, base_offset: float = -4.5) -> float:
    """MiVOLO v2'nin pozitif yetişkin sapmasını düzelten yumuşak parçalı alan kalibrasyonu uygular.

    Küçük çocukları (<=6) değiştirmeden korur, çocuk/genç/erken 20'lerde yumuşak geçiş yapar,
    IMDB ağırlıklı görünür yaş sapmasının tepe yaptığı 30-58 aralığında tam sapma düzeltmesi uygular
    ve ileri yaşlarda (58-78+) düzeltmeyi kademeli olarak azaltır.
    """
    if base_offset == 0.0:
        return round(max(1.0, min(85.0, raw_age)), 1)

    if raw_age <= 6.0:
        scale = 0.0
    elif raw_age <= 24.0:
        scale = 0.65 * ((raw_age - 6.0) / 18.0)
    elif raw_age <= 30.0:
        scale = 0.65 + 0.35 * ((raw_age - 24.0) / 6.0)
    elif raw_age <= 58.0:
        scale = 1.0
    elif raw_age < 78.0:
        scale = 1.0 - 0.67 * ((raw_age - 58.0) / 20.0)
    else:
        scale = 0.33

    calibrated = raw_age + (base_offset * scale)
    return round(max(1.0, min(85.0, calibrated)), 1)


def _fuse_hybrid_age(insightface_age: float | None, fairface_age: float | None) -> float | None:
    """FairFace ViT (genç/yetişkinlerde birincil) ile InsightFace ONNX (45+ ileri yaşlarda güçlü) tahminlerini birleştirir."""
    if insightface_age is None and fairface_age is None:
        return None
    if insightface_age is None:
        return round(max(1.0, min(85.0, float(fairface_age))), 1)
    if fairface_age is None:
        return round(max(1.0, min(85.0, float(insightface_age))), 1)

    if fairface_age <= 16.0:
        # InsightFace çocukları ve erken gençleri olduğundan büyük tahmin eder; FairFace ViT'e güven
        fused = float(fairface_age)
    elif insightface_age >= 45.0 and fairface_age >= 27.0:
        # FairFace 10 yıllık kova beklentisi 45-80 yaş grubunu aşağı çeker; InsightFace regresyonunu güçlü biçimde harmanla
        fused = 0.68 * insightface_age + 0.32 * fairface_age
    elif fairface_age <= 32.0:
        # Sakallı 20'li yaşlardaki genç yetişkinlerde InsightFace'in +8..+12 yaş sapmasını engelle
        capped_insight = min(insightface_age, fairface_age + 4.0)
        fused = 0.15 * capped_insight + 0.85 * fairface_age
    else:
        fused = 0.30 * insightface_age + 0.70 * fairface_age
    return round(max(1.0, min(85.0, fused)), 1)


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """İki (x1, y1, x2, y2) kutusu arasındaki kesişim-birleşim oranını (IoU) hesaplar."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def _has_valid_face_landmarks(
    box: tuple[int, int, int, int],
    landmarks_5pt: list[tuple[float, float]] | None,
    score: float,
) -> bool:
    """5 referans noktası yüz geometrisini bozan düşük güvenli yanlış pozitifleri (el/kumaş kıvrımı) reddeder."""
    if score >= 0.85 or not landmarks_5pt or len(landmarks_5pt) < 5:
        return True
    fw = max(1.0, float(box[2] - box[0]))
    re_x, re_y = landmarks_5pt[0]
    le_x, le_y = landmarks_5pt[1]
    _, nose_y = landmarks_5pt[2]
    _, rm_y = landmarks_5pt[3]
    _, lm_y = landmarks_5pt[4]

    eye_y = (re_y + le_y) / 2.0
    mouth_y = (rm_y + lm_y) / 2.0
    eye_dist = math.hypot(le_x - re_x, le_y - re_y)
    # Dik insan yüzü değişmezi: gözler burundan, burun ağızdan yukarıda olmalı ve göz arası mesafe makul olmalıdır
    return (eye_y < nose_y < mouth_y) and (0.14 * fw <= eye_dist <= 0.88 * fw)


def _is_plausible_face_patch(
    rgb_array: np.ndarray,
    box: tuple[int, int, int, int],
    score: float,
    ref_luma: float | None = None,
) -> bool:
    """0.84 güven altındaki karanlık, düşük kontrastlı hayalet tespitleri (cam yansımaları, gölgeler) reddeder."""
    if score >= 0.84:
        return True
    h, w = rgb_array.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return False

    patch = rgb_array[y1:y2, x1:x2]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))

    # Karanlık, düz cam yansımalarını / gölgeleri reddet (gerçek gece yüzleri >=0.85 skor veya std >=35 alır)
    if mean_luma < 65.0 and std_luma < 32.0:
        return False
    # Parlak ana kişilerin arkasında kalan loş gölge/yansıma lekelerini reddet
    if ref_luma is not None and ref_luma >= 105.0 and mean_luma < ref_luma * 0.52 and std_luma < 35.0:
        return False
    return True


def _merge_multiscale_yunet_faces(
    faces_960: list[tuple[int, int, int, int, float, list[tuple[float, float]]]],
    faces_1440: list[tuple[int, int, int, int, float, list[tuple[float, float]]]] | None,
    min_single_scale_score: float = 0.82,
) -> list[tuple[int, int, int, int, float, list[tuple[float, float]]]]:
    """960px ve 1440px YuNet geçişlerini birleştirir; yalnızca küçültmede çıkan hayalet tespitleri (<0.82) eler."""
    if faces_1440 is None:
        return list(faces_960)

    merged: list[tuple[int, int, int, int, float, list[tuple[float, float]]]] = list(faces_1440)
    boxes_1440 = [(f[0], f[1], f[2], f[3]) for f in faces_1440]
    for cand in faces_960:
        cbox = (cand[0], cand[1], cand[2], cand[3])
        if float(cand[4]) >= min_single_scale_score or any(
            _bbox_iou(cbox, b1440) >= 0.25 for b1440 in boxes_1440
        ):
            merged.append(cand)
    return merged


def _compute_reference_face_luma(
    rgb_array: np.ndarray,
    faces: list[tuple[int, int, int, int, float, list[tuple[float, float]]]],
) -> float | None:
    """Sahnedeki yüksek güvenli (>=0.88) yüzlerin medyan gri tonlama parlaklığını hesaplar."""
    h, w = rgb_array.shape[:2]
    lumas: list[float] = []
    for fx1, fy1, fx2, fy2, score, _ in faces:
        if score < 0.88:
            continue
        x1, y1 = max(0, fx1), max(0, fy1)
        x2, y2 = min(w, fx2), min(h, fy2)
        if x2 > x1 + 4 and y2 > y1 + 4:
            gray = cv2.cvtColor(rgb_array[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
            lumas.append(float(np.mean(gray)))
    return float(np.median(lumas)) if lumas else None


def _compute_foreground_face_min_sizes(
    face_heights: list[int],
    img_w: int,
    img_h: int,
    min_rel_height: float = 0.36,
    min_norm_height: float = 0.018,
) -> tuple[float, float]:
    """Ön plandaki yüzler için sahneye duyarlı minimum (height_px, width_px) boyutlarını hesaplar."""
    min_px_w = max(16.0, img_w * 0.014)
    if not face_heights:
        return max(18.0, img_h * min_norm_height), min_px_w

    heights = sorted(face_heights, reverse=True)
    ref_base = heights[1] if len(heights) >= 3 else heights[0]
    near_ref_count = sum(1 for fh in heights if fh >= 0.48 * ref_base)
    is_group_scene = near_ref_count >= 4

    if is_group_scene:
        median_h = float(np.median(heights))
        min_px_h = max(18.0, median_h * 0.35, img_h * min_norm_height)
    else:
        min_px_h = max(18.0, ref_base * min_rel_height, img_h * min_norm_height)
    return min_px_h, min_px_w


def _filter_foreground_faces(
    faces: list[tuple[Any, ...]],
    img_w: int,
    img_h: int,
    min_rel_height: float = 0.36,
    min_norm_height: float = 0.018,
) -> list[tuple[Any, ...]]:
    """Ön plan kişilerini korur (özçekim perspektifine dayanıklı) ve yinelenen kutular ile uzaktaki figüranları eler."""
    if not faces:
        return []

    # 1. Çakışan tespitleri (IoU >= 0.40) en yüksek dedektör skorunu koruyarak tekilleştir
    ordered = sorted(faces, key=lambda f: float(f[4]), reverse=True)
    deduped: list[tuple[Any, ...]] = []
    for cand in ordered:
        cbox = (int(cand[0]), int(cand[1]), int(cand[2]), int(cand[3]))
        if any(_bbox_iou(cbox, (int(k[0]), int(k[1]), int(k[2]), int(k[3]))) >= 0.40 for k in deduped):
            continue
        deduped.append(cand)

    # 2. Sahneye duyarlı ön plan eşiği (uzaktaki kişilerin sızmaması için 2. aşama ROI YuNet ile paylaşılır)
    heights = [int(f[3]) - int(f[1]) for f in deduped]
    min_px_h, min_px_w = _compute_foreground_face_min_sizes(
        heights, img_w, img_h, min_rel_height=min_rel_height, min_norm_height=min_norm_height
    )

    kept = [
        f
        for f in deduped
        if (int(f[3]) - int(f[1])) >= min_px_h and (int(f[2]) - int(f[0])) >= min_px_w
    ]
    kept.sort(key=lambda f: (int(f[0]), int(f[1])))
    return kept


def _build_hf_inspection_views(
    pil_image: Image.Image,
    rgb_array: np.ndarray,
    face_cascade: cv2.CascadeClassifier | None = None,
) -> list[tuple[str, Image.Image]]:
    """Kalabalıktaki küçük yüzlere aşırı yaklaşmadan tam kare + akıllı portre/sahne kırpmaları oluşturur."""
    views: list[tuple[str, Image.Image]] = [("full", pil_image)]
    w, h = pil_image.size
    min_side = min(w, h)
    if min_side < 384:
        return views

    focus_x, focus_y = w * 0.5, h * 0.44
    portrait_side = int(min_side * 0.65)
    portrait_name = "upper_center"
    is_portrait_subject = False

    if face_cascade is not None and not face_cascade.empty():
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(48, 48))
        if 1 <= len(faces) <= 2:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            # Yalnızca yüz baskın bir portre öznesi olduğunda (genişlik >=%14) yüz kırpmasına yakınlaş
            if fw >= w * 0.14:
                focus_x = fx + fw * 0.5
                focus_y = fy + fh * 0.5
                portrait_side = max(256, int(max(fw, fh) * 1.75))
                portrait_name = "face_portrait"
                is_portrait_subject = True

    views.append((portrait_name, _clamp_square_crop(pil_image, focus_x, focus_y, portrait_side)))
    # Portreler veya standart çözünürlüklü görseller için 1:1 doğal detay kırpması ekle (19MP fotoğraflarda %1 duvar yamasını önler)
    if min_side >= 720 and (is_portrait_subject or min_side <= 2200):
        views.append(("native_detail", _clamp_square_crop(pil_image, focus_x, focus_y, 384)))
    return views


def _fuse_hf_view_scores(view_scores: dict[str, float]) -> float:
    """Temiz gerçek fotoğrafları şişirmeden tam kare ve doğal kırpma HF olasılıklarını birleştirir."""
    full_pct = float(view_scores.get("full", 0.0))
    crop_scores = [float(v) for k, v in view_scores.items() if k != "full"]
    if not crop_scores:
        return round(full_pct, 1)

    crop_max = max(crop_scores)
    crop_mean = sum(crop_scores) / len(crop_scores)
    if full_pct >= 12.0:
        fused = max(full_pct, 0.85 * crop_max + 0.15 * full_pct)
    else:
        fused = max(full_pct, 0.50 * crop_mean + 0.50 * full_pct)
    return round(max(0.0, min(100.0, fused)), 1)


def _fuse_ensemble_decision(
    *,
    primary_pct: float,
    secondary_pct: float | None,
    spatial_pct: float,
    srm_noise_pct: float,
    texture_inconsistency_pct: float,
    chromatic_noise_pct: float,
    primary_is_raiw: bool = False,
    raiw_detected: bool = False,
    raiw_provider: str = "unknown",
    raiw_subfamily: str | None = None,
    primary_is_hf: bool = False,
    secondary_is_hf: bool = False,
    has_ai_tags: bool = False,
    has_exif: bool = False,
    threshold: float = 45.0,
) -> tuple[float, bool, bool, bool, str]:
    """Gerçek kamera fotoğraflarında düşük yanlış pozitif mutabakatı ile RAIW ONNX + Swin + fiziksel adli analizi birleştirir."""
    disagreement_damped = False
    compression_corroborated = False

    if primary_is_raiw:
        sec_val = secondary_pct if secondary_pct is not None else spatial_pct
        if raiw_detected:
            # RAIW kalibreli açık küme dedektörü sentetik üretimi açıkça işaretledi
            raw_ens = 0.60 * primary_pct + 0.25 * sec_val + 0.15 * spatial_pct
            min_floor = 78.0 if raiw_provider != "unknown" else 62.0
            ensemble_pct = round(min(98.0, max(raw_ens, min_floor)), 1)
            is_ai = True
        else:
            # RAIW yaklaşık %50 iç eşiğini tetiklemedi. Sınırda kalan yapay zeka vakalarını şu kurallarla yakala:
            # (A) RAIW eşiğe çok yakınsa (>=%42) VE Swin güçlü biçimde yapay zeka diyorsa (>=%80)
            #     (örn. deneme10.jpeg: pürüzlü taş arka planda RAIW=%47.9, Swin=%99.8), VEYA
            # (B) RAIW >= %30 VE Swin >= %85 VE HEM fiziksel SRM (>=%40) hem doku (>=%35)
            #     sentetik pürüzsüzlüğü doğruluyorsa (gorsel2.jpeg'i yakalarken deneme2.jpeg'i korur).
            boundary_dual_ai = (
                secondary_is_hf
                and secondary_pct is not None
                and secondary_pct >= 80.0
                and primary_pct >= 42.0
            )
            swin_forensic_ai = (
                secondary_is_hf
                and secondary_pct is not None
                and secondary_pct >= 85.0
                and primary_pct >= 30.0
                and srm_noise_pct >= 40.0
                and texture_inconsistency_pct >= 35.0
            )
            if boundary_dual_ai or swin_forensic_ai:
                ensemble_pct = round(
                    min(96.0, 0.45 * primary_pct + 0.45 * float(secondary_pct) + 0.10 * spatial_pct), 1
                )
                is_ai = True
            else:
                raw_ens = 0.70 * primary_pct + 0.30 * sec_val
                if secondary_is_hf and secondary_pct is not None and secondary_pct >= 70.0:
                    disagreement_damped = True
                ensemble_pct = round(min(32.0, raw_ens), 1)
                is_ai = False
    elif primary_is_hf or (secondary_is_hf and secondary_pct is not None):
        hf_pct = primary_pct if primary_is_hf else float(secondary_pct or 0.0)
        ensemble_pct = round(min(99.0, 0.72 * hf_pct + 0.28 * spatial_pct), 1)
        if srm_noise_pct <= 18.0 and texture_inconsistency_pct <= 18.0 and not has_ai_tags:
            disagreement_damped = True
            ensemble_pct = round(min(ensemble_pct, 32.0), 1)
            is_ai = False
        else:
            compression_corroborated = (
                (not has_exif)
                and (hf_pct >= 18.0)
                and (spatial_pct >= 50.0 or (chromatic_noise_pct >= 75.0 and srm_noise_pct >= 25.0))
            )
            if compression_corroborated:
                ensemble_pct = round(min(96.0, max(ensemble_pct + 16.0, threshold + 7.0)), 1)
            is_ai = ensemble_pct >= threshold or hf_pct >= 75.0 or compression_corroborated
    else:
        ensemble_pct = round(min(98.0, 0.50 * primary_pct + 0.50 * spatial_pct), 1)
        is_ai = ensemble_pct >= threshold

    if has_ai_tags:
        ensemble_pct = round(max(ensemble_pct, 86.0), 1)
        is_ai = True

    if has_ai_tags:
        verdict = "AI Üretimi Tespit Edildi (Metadata / C2PA Üretici İmzası Doğrulandı)"
    elif is_ai and primary_is_raiw and raiw_detected and raiw_provider != "unknown":
        source_tag = raiw_subfamily or raiw_provider
        verdict = f"AI Üretimi Tespit Edildi (Olası Üretici Ailesi: {source_tag})"
    elif is_ai:
        verdict = "AI Üretimi / Sentetik Görsel Şüphesi Yüksek"
    elif disagreement_damped:
        verdict = "Doğal Kamera Görüntüsü (Birincil Dedektör + Fiziksel Sensör Gürültüsü Doğruladı)"
    elif ensemble_pct >= threshold - 10.0 and not has_exif:
        verdict = "Belirsiz — Orta Düzey Sentetik Sinyal (İnceleme Önerilir)"
    else:
        verdict = "Doğal Görüntü Karakteristiği (Düşük AI Riski)"

    return ensemble_pct, is_ai, compression_corroborated, disagreement_damped, verdict


class AIForgeryAndPeopleService:
    """Çift modelli yapay zeka sahtecilik tespitini, YOLOv8n kişi tespitini ve yaş tahminini koordine eder."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._manager = AIModelManager.get_instance(self._settings)
        self._forensic_signals = ForensicSignalService()

    def _run_raiw_ai_detector(self, loaded: LoadedImage) -> dict[str, Any] | None:
        """CPU yerel 61 MB ONNX açık küme yapay zeka dedektörünü (`wiltodelta/ai-image-detector`) çalıştırır."""
        if self._settings.lightweight_mode:
            return None
        try:
            from raiw_source_classify import SourceClassifier
        except ImportError:
            return None

        model_id = self._settings.ai_detector_model_id

        def _load_raiw() -> Any:
            return SourceClassifier.from_pretrained(model_id)

        try:
            clf = self._manager.get_or_load(f"raiw_ai:{model_id}", _load_raiw)
            res = clf.classify(loaded.pil_image)
            return {
                "prob_pct": round(max(0.0, min(100.0, float(res.synthetic_probability) * 100.0)), 1),
                "detected": bool(res.synthetic_detected),
                "provider": str(res.label or "unknown"),
                "subfamily": res.version_subfamily,
                "reason": str(res.reason or ""),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAIW yapay zeka dedektörü (%s) kullanılamıyor: %s", model_id, exc)
            return None

    def _run_hf_ai_model(
        self, model_id: str, views: list[tuple[str, Image.Image]]
    ) -> tuple[float, dict[str, float]] | None:
        """Singleton altında çoklu görünümlerde bir Hugging Face ikili yapay zeka dedektörü çalıştırır."""
        if self._settings.lightweight_mode or not model_id.strip():
            return None
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError:
            return None

        def _load_bundle() -> tuple[Any, Any]:
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForImageClassification.from_pretrained(model_id)
            model.eval()
            if self._manager.device == "cuda":
                model.to("cuda")
            return processor, model

        try:
            processor, model = self._manager.get_or_load(f"hf_ai:{model_id}", _load_bundle)
            view_scores: dict[str, float] = {}
            with self._manager.inference_context():
                for view_name, view_img in views:
                    inputs = processor(images=view_img, return_tensors="pt")
                    if self._manager.device == "cuda":
                        inputs = {k: v.to("cuda") for k, v in inputs.items()}
                    logits = model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
                    ai_prob = _extract_ai_probability_from_logits(probs, model.config.id2label)
                    view_scores[view_name] = round(ai_prob * 100.0, 1)

            fused_pct = _fuse_hf_view_scores(view_scores)
            view_scores["fused"] = fused_pct
            return fused_pct, view_scores
        except Exception as exc:  # noqa: BLE001
            logger.warning("HF yapay zeka dedektörü (%s) kullanılamıyor: %s", model_id, exc)
            return None

    def detect_ai_forgery(
        self,
        loaded: LoadedImage,
        has_ai_tags: bool,
        has_exif: bool = False,
    ) -> AIForgeryOutput:
        """RAIW ONNX + Swin çoklu görünüm + frekans/uzamsal adli analizini çalıştırıp mutabakatla birleştirir."""
        spectral = self._forensic_signals.analyze_frequency_spectrum(loaded.rgb_array)
        spatial = self._forensic_signals.analyze_spatial_forensics(loaded.rgb_array)

        raiw_res = self._run_raiw_ai_detector(loaded)
        views = _build_hf_inspection_views(
            loaded.pil_image,
            loaded.rgb_array,
            self._get_haar_face_cascade(),
        )
        secondary_res = self._run_hf_ai_model(self._settings.ai_secondary_model_id, views)

        primary_is_raiw = raiw_res is not None
        secondary_is_hf = secondary_res is not None

        primary_pct = float(raiw_res["prob_pct"]) if raiw_res is not None else spectral.combined_spectral_pct
        secondary_raw_pct = secondary_res[0] if secondary_res is not None else None

        # Model 1 gösterimi: RAIW piksel-adli ONNX olasılığı (veya FFT/DCT yedeği)
        model1_display = primary_pct
        # Model 2 gösterimi: SRM/ELA/Doku adli analizi ile birleştirilmiş Swin dedektörü (veya saf uzamsal adli analiz)
        model2_display = (
            round(0.60 * secondary_raw_pct + 0.40 * spatial.combined_forensic_pct, 1)
            if secondary_raw_pct is not None
            else spatial.combined_forensic_pct
        )

        if has_ai_tags:
            model1_display = round(max(model1_display, 86.0), 1)
            model2_display = round(max(model2_display, 78.0), 1)

        ensemble_pct, is_ai, compression_corroborated, disagreement_damped, verdict = _fuse_ensemble_decision(
            primary_pct=primary_pct,
            secondary_pct=secondary_raw_pct,
            spatial_pct=spatial.combined_forensic_pct,
            srm_noise_pct=spatial.srm_noise_pct,
            texture_inconsistency_pct=spatial.texture_inconsistency_pct,
            chromatic_noise_pct=spatial.chromatic_noise_pct,
            primary_is_raiw=primary_is_raiw,
            raiw_detected=bool(raiw_res["detected"]) if raiw_res is not None else False,
            raiw_provider=str(raiw_res["provider"]) if raiw_res is not None else "unknown",
            raiw_subfamily=raiw_res["subfamily"] if raiw_res is not None else None,
            primary_is_hf=False,
            secondary_is_hf=secondary_is_hf,
            has_ai_tags=has_ai_tags,
            has_exif=has_exif,
            threshold=self._settings.ai_forgery_threshold_pct,
        )

        if primary_is_raiw and secondary_is_hf:
            engine_mode = "raiw_onnx_plus_swin_forensics"
        elif primary_is_raiw:
            engine_mode = "raiw_onnx_plus_forensics"
        elif secondary_is_hf:
            engine_mode = "swin_plus_forensics"
        else:
            engine_mode = "fft_dct_plus_ela_srm"

        heatmap_data: dict[str, Any] = {
            "engine_mode": engine_mode,
            "model1_source": self._settings.ai_detector_model_id if primary_is_raiw else "fft_dct_spectrum",
            "model2_source": (
                f"{self._settings.ai_secondary_model_id}+srm_ela"
                if secondary_is_hf
                else "srm_ela_local_texture"
            ),
            "raiw": raiw_res or {},
            "secondary_views": secondary_res[1] if secondary_res is not None else {},
            "compression_corroborated": compression_corroborated,
            "disagreement_damped": disagreement_damped,
            "signals": {
                "fft_pct": spectral.fft_score_pct,
                "dct_pct": spectral.dct_score_pct,
                "high_freq_ratio": spectral.high_freq_ratio,
                "srm_noise_pct": spatial.srm_noise_pct,
                "ela_uniformity_pct": spatial.ela_uniformity_pct,
                "texture_inconsistency_pct": spatial.texture_inconsistency_pct,
                "chromatic_noise_pct": spatial.chromatic_noise_pct,
            },
        }

        return AIForgeryOutput(
            is_ai_generated=is_ai,
            xception_fake_pct=model1_display,
            custom_cnn_fake_pct=model2_display,
            ensemble_pct=ensemble_pct,
            verdict=verdict,
            heatmap_data=heatmap_data,
        )

    def _get_yunet_model_path(self) -> str | None:
        """Yerel veya Hugging Face önbelleğindeki 227 KB OpenCV YuNet ONNX yüz dedektörünün yolunu çözer."""
        if self._settings.lightweight_mode or not hasattr(cv2, "FaceDetectorYN"):
            return None

        def _resolve() -> str | None:
            local_path = self._settings.resolved_weights_dir / self._settings.yunet_filename
            if local_path.exists():
                return str(local_path)
            try:
                from huggingface_hub import hf_hub_download

                return hf_hub_download(self._settings.yunet_repo_id, self._settings.yunet_filename)
            except Exception as exc:  # noqa: BLE001
                logger.warning("YuNet yüz dedektörü kullanılamıyor, Haar yöntemine geçiliyor: %s", exc)
                return None

        return self._manager.get_or_load("opencv_yunet_path", _resolve)

    def _detect_yunet_faces(
        self, rgb_array: np.ndarray
    ) -> list[tuple[int, int, int, int, float, list[tuple[float, float]]]] | None:
        """Kutular + 5 referans noktası döndüren çok ölçekli (960px + 1440px) YuNet CNN yüz dedektörünü çalıştırır."""
        model_path = self._get_yunet_model_path()
        if not model_path:
            return None
        try:
            bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
            h, w = bgr.shape[:2]
            scale_results: list[list[tuple[int, int, int, int, float, list[tuple[float, float]]]]] = []

            for max_side in (960.0, 1440.0):
                scale = min(1.0, max_side / max(h, w))
                dw = max(64, int(round(w * scale)))
                dh = max(64, int(round(h * scale)))
                work = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr

                detector = cv2.FaceDetectorYN.create(
                    model_path,
                    "",
                    (dw, dh),
                    score_threshold=0.70,
                    nms_threshold=0.30,
                    top_k=60,
                )
                _, raw_faces = detector.detect(work)
                pass_faces: list[tuple[int, int, int, int, float, list[tuple[float, float]]]] = []
                if raw_faces is not None and len(raw_faces) > 0:
                    inv_scale = 1.0 / scale
                    for row in raw_faces:
                        fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        score = float(row[-1])
                        x1 = max(0, int(round(fx * inv_scale)))
                        y1 = max(0, int(round(fy * inv_scale)))
                        x2 = min(w, int(round((fx + fw) * inv_scale)))
                        y2 = min(h, int(round((fy + fh) * inv_scale)))
                        if x2 > x1 + 8 and y2 > y1 + 8:
                            lm5 = [
                                (float(row[4]) * inv_scale, float(row[5]) * inv_scale),
                                (float(row[6]) * inv_scale, float(row[7]) * inv_scale),
                                (float(row[8]) * inv_scale, float(row[9]) * inv_scale),
                                (float(row[10]) * inv_scale, float(row[11]) * inv_scale),
                                (float(row[12]) * inv_scale, float(row[13]) * inv_scale),
                            ]
                            if _has_valid_face_landmarks((x1, y1, x2, y2), lm5, score):
                                pass_faces.append((x1, y1, x2, y2, score, lm5))
                scale_results.append(pass_faces)
                if scale >= 1.0:
                    break

            faces_960 = scale_results[0] if scale_results else []
            faces_1440 = scale_results[1] if len(scale_results) > 1 else None
            merged = _merge_multiscale_yunet_faces(faces_960, faces_1440)
            ref_luma = _compute_reference_face_luma(rgb_array, merged)
            plausible = [
                f
                for f in merged
                if _is_plausible_face_patch(rgb_array, (f[0], f[1], f[2], f[3]), f[4], ref_luma=ref_luma)
            ]
            return _filter_foreground_faces(plausible, w, h)  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001
            logger.warning("YuNet çıkarımı başarısız oldu, Haar yöntemine geçiliyor: %s", exc)
            return None

    def _detect_yunet_in_roi(
        self,
        rgb_array: np.ndarray,
        person_box: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int, float, list[tuple[float, float]]] | None:
        """Eşleşmemiş bir YOLO kişi kutusunun üst %48 baş bölgesinde 2. aşama yerel YuNet geçişi çalıştırır."""
        model_path = self._get_yunet_model_path()
        if not model_path:
            return None

        h, w = rgb_array.shape[:2]
        px1, py1, px2, py2 = person_box
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)
        pad_x = int(round(pw * 0.10))
        rx1 = max(0, px1 - pad_x)
        rx2 = min(w, px2 + pad_x)
        ry1 = max(0, py1)
        ry2 = min(h, py1 + max(48, int(round(ph * 0.48))))
        if rx2 - rx1 < 20 or ry2 - ry1 < 20:
            return None

        roi_bgr = cv2.cvtColor(rgb_array[ry1:ry2, rx1:rx2], cv2.COLOR_RGB2BGR)
        rh, rw = roi_bgr.shape[:2]
        # YuNet'in uzak veya sıkışık grup yüzlerini yakalaması için küçük baş bölgelerini 2x büyüt
        scale = 2.0 if max(rw, rh) < 180 else min(1.0, 480.0 / max(rw, rh))
        dw = max(48, int(round(rw * scale)))
        dh = max(48, int(round(rh * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        work = cv2.resize(roi_bgr, (dw, dh), interpolation=interp) if scale != 1.0 else roi_bgr

        try:
            detector = cv2.FaceDetectorYN.create(
                model_path,
                "",
                (dw, dh),
                score_threshold=0.68,
                nms_threshold=0.30,
                top_k=5,
            )
            _, raw_faces = detector.detect(work)
            if raw_faces is None or len(raw_faces) == 0:
                return None

            best = max(raw_faces, key=lambda r: float(r[-1]))
            inv = 1.0 / scale
            fx1 = max(0, rx1 + int(round(float(best[0]) * inv)))
            fy1 = max(0, ry1 + int(round(float(best[1]) * inv)))
            fx2 = min(w, rx1 + int(round((float(best[0]) + float(best[2])) * inv)))
            fy2 = min(h, ry1 + int(round((float(best[1]) + float(best[3])) * inv)))
            if fx2 - fx1 < 16 or fy2 - fy1 < 16:
                return None
            lm5 = [
                (rx1 + float(best[4]) * inv, ry1 + float(best[5]) * inv),
                (rx1 + float(best[6]) * inv, ry1 + float(best[7]) * inv),
                (rx1 + float(best[8]) * inv, ry1 + float(best[9]) * inv),
                (rx1 + float(best[10]) * inv, ry1 + float(best[11]) * inv),
                (rx1 + float(best[12]) * inv, ry1 + float(best[13]) * inv),
            ]
            return (fx1, fy1, fx2, fy2, float(best[-1]), lm5)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Yerel ROI YuNet başarısız oldu: %s", exc)
            return None

    def _get_haar_face_cascade(self) -> cv2.CascadeClassifier:
        def _loader() -> cv2.CascadeClassifier:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            return cv2.CascadeClassifier(cascade_path)

        return self._manager.get_or_load("opencv_haar_face", _loader)

    def _get_haar_face_alt_cascade(self) -> cv2.CascadeClassifier:
        def _loader() -> cv2.CascadeClassifier:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
            return cv2.CascadeClassifier(cascade_path)

        return self._manager.get_or_load("opencv_haar_face_alt2", _loader)

    def _try_yolo_person_boxes(
        self, rgb_array: np.ndarray, min_conf: float
    ) -> list[tuple[int, int, int, int, float]] | None:
        """CPU/GPU üzerinde ön plan kişi tespiti için imgsz=960 ile YOLOv8n çalıştırır."""
        if self._settings.lightweight_mode:
            return None
        try:
            from ultralytics import YOLO
        except ImportError:
            return None

        def _load_yolo() -> Any:
            model_path = self._settings.resolved_weights_dir / self._settings.yolo_model_name
            source = str(model_path) if model_path.exists() else self._settings.yolo_model_name
            return YOLO(source)

        model = self._manager.get_or_load("yolov8n", _load_yolo)
        with self._manager.inference_context():
            results = model.predict(
                source=rgb_array,
                classes=[0],
                conf=max(0.28, min(min_conf, 0.35)),
                iou=0.68,
                imgsz=960,
                device=0 if self._manager.device == "cuda" else "cpu",
                half=self._manager.fp16_enabled,
                verbose=False,
            )

        boxes: list[tuple[int, int, int, int, float]] = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                coords = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                boxes.append((int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3]), conf))
        boxes.sort(key=lambda b: (b[0], b[1]))
        return boxes

    def _try_mivolo_age_batch(
        self,
        face_bgr_crops: list[np.ndarray],
        body_bgr_crops: list[np.ndarray | None],
    ) -> list[float] | None:
        """MiVOLO v2 (yüz + gövde, Singleton, uyarlanabilir yatay çevirme TTA) ile tutarlı yaş tahmini yapar."""
        if self._settings.lightweight_mode or not face_bgr_crops:
            return None
        try:
            import mivolo  # noqa: F401
            import torch
            from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification
        except ImportError:
            return None

        model_id = self._settings.mivolo_model_id

        def _load_mivolo_bundle() -> tuple[Any, Any]:
            config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            dtype = (
                torch.float16
                if (self._manager.device == "cuda" and self._manager.fp16_enabled)
                else torch.float32
            )
            model = AutoModelForImageClassification.from_pretrained(
                model_id,
                config=config,
                trust_remote_code=True,
                torch_dtype=dtype,
                low_cpu_mem_usage=False,
            )
            model.to(self._manager.device)
            model.eval()
            processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
            return processor, model

        def _infer_chunk(
            processor: Any,
            model: Any,
            faces: list[np.ndarray],
            bodies: list[np.ndarray | None],
        ) -> list[float]:
            faces_in = processor(images=faces)["pixel_values"].to(dtype=model.dtype, device=model.device)
            bodies_in = processor(images=bodies)["pixel_values"].to(dtype=model.dtype, device=model.device)
            outputs = model(faces_input=faces_in, body_input=bodies_in)
            raw_vals = outputs.age_output.detach().cpu().tolist()
            del faces_in, bodies_in, outputs
            return _extract_mivolo_ages(raw_vals)

        try:
            processor, model = self._manager.get_or_load(f"hf_mivolo:{model_id}", _load_mivolo_bundle)
            use_tta = len(face_bgr_crops) <= self._settings.mivolo_tta_max_faces
            predicted_ages: list[float] = []
            # 4 GB RAM sınırında rahat kalmak için mini-batch boyutunu küçük tut (4 çift 384x384 kırpma)
            chunk_size = 4
            with self._manager.inference_context():
                for start in range(0, len(face_bgr_crops), chunk_size):
                    f_chunk = face_bgr_crops[start : start + chunk_size]
                    b_chunk = body_bgr_crops[start : start + chunk_size]
                    orig_chunk_ages = _infer_chunk(processor, model, f_chunk, b_chunk)
                    if use_tta:
                        f_flip = [cv2.flip(f, 1) for f in f_chunk]
                        b_flip = [cv2.flip(b, 1) if b is not None else None for b in b_chunk]
                        flip_chunk_ages = _infer_chunk(processor, model, f_flip, b_flip)
                        chunk_ages = _average_tta_ages(orig_chunk_ages, flip_chunk_ages)
                    else:
                        chunk_ages = orig_chunk_ages
                    offset = self._settings.mivolo_age_calibration_offset
                    predicted_ages.extend(_calibrate_mivolo_age(age, offset) for age in chunk_ages)
            return predicted_ages
        except Exception as exc:  # noqa: BLE001
            logger.warning("MiVOLO v2 (%s) kullanılamıyor, ikincil yaş tahmincisine geçiliyor: %s", model_id, exc)
            return None

    def _try_insightface_age_batch(self, aligned_96_rgb_crops: list[np.ndarray]) -> list[float] | None:
        """CPU üzerinde 1.3 MB InsightFace genderage.onnx ile sürekli yaş tahmini yapar (~5ms/yüz)."""
        if self._settings.lightweight_mode or not aligned_96_rgb_crops:
            return None
        try:
            import onnxruntime as ort
        except ImportError:
            return None

        def _load_session() -> tuple[Any, str]:
            local_path = self._settings.resolved_weights_dir / "genderage.onnx"
            if local_path.exists():
                model_path = str(local_path)
            else:
                from huggingface_hub import hf_hub_download

                model_path = hf_hub_download(
                    self._settings.insightface_age_repo_id,
                    self._settings.insightface_age_filename,
                )
            session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            return session, session.get_inputs()[0].name

        try:
            session, input_name = self._manager.get_or_load("onnx_insightface_age", _load_session)
            ages: list[float] = []
            for crop in aligned_96_rgb_crops:
                blob = np.transpose(crop.astype(np.float32), (2, 0, 1))[None, ...]
                out = session.run(None, {input_name: blob})[0][0]
                age = max(1.0, min(85.0, float(out[2]) * 100.0))
                ages.append(round(age, 1))
            return ages
        except Exception as exc:  # noqa: BLE001
            logger.warning("InsightFace genderage.onnx kullanılamıyor, yalnızca FairFace ViT kullanılacak: %s", exc)
            return None

    def _try_hf_age_batch(self, face_crops: list[Image.Image]) -> list[float] | None:
        """Önceden eğitilmiş FairFace ViT (nateraw/vit-age-classifier) ile yüz yaşı tahmini yapar."""
        if self._settings.lightweight_mode or not face_crops:
            return None
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError:
            return None

        model_id = self._settings.age_model_id

        def _load_age_bundle() -> tuple[Any, Any]:
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForImageClassification.from_pretrained(model_id)
            model.eval()
            if self._manager.device == "cuda":
                model.to("cuda")
            return processor, model

        try:
            processor, model = self._manager.get_or_load(f"hf_age:{model_id}", _load_age_bundle)
            predicted_ages: list[float] = []
            chunk_size = 6
            with self._manager.inference_context():
                for start in range(0, len(face_crops), chunk_size):
                    chunk = face_crops[start : start + chunk_size]
                    inputs = processor(images=chunk, return_tensors="pt")
                    if self._manager.device == "cuda":
                        inputs = {k: v.to("cuda") for k, v in inputs.items()}
                    logits = model(**inputs).logits
                    batch_probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
                    for probs in batch_probs:
                        predicted_ages.append(_expected_age_from_fairface_logits(probs, model.config.id2label))
            return predicted_ages
        except Exception as exc:  # noqa: BLE001
            logger.warning("HF yaş tahmincisi (%s) kullanılamıyor, hafif yedek yöntem kullanılacak: %s", model_id, exc)
            return None

    @staticmethod
    def _estimate_face_age_lightweight(face_crop: np.ndarray) -> float:
        """Çevrimdışı ve birim testi yedek akışı için deterministik doku/kontrast tabanlı yüz yaşı tahmincisi."""
        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(resized, 60, 140)
        edge_density = float(np.mean(edges > 0))
        estimated = 20.0 + min(42.0, edge_density * 145.0)
        return round(estimated, 1)

    def _collect_foreground_candidates(
        self,
        rgb_array: np.ndarray,
        yolo_boxes: list[tuple[int, int, int, int, float]] | None,
        yunet_faces: list[tuple[int, int, int, int, float, list[tuple[float, float]]]] | None,
    ) -> list[dict[str, Any]]:
        """Uzaktaki figüranları elerken ön plan YuNet yüzlerini YOLO kişileriyle bire bir eşleştirir."""
        h, w = rgb_array.shape[:2]
        candidates: list[dict[str, Any]] = []

        if yunet_faces is not None:
            used_yolo: set[int] = set()
            matched_body_boxes: list[tuple[int, int, int, int]] = []
            max_body_h = max((b[3] - b[1] for b in (yolo_boxes or [])), default=h)

            # 1. Önce en yüksek güvenli ön plan YuNet yüzlerini YOLO gövde kutularıyla bire bir eşleştir
            unmatched_faces: list[tuple[int, int, int, int, float, list[tuple[float, float]]]] = []
            for fx1, fy1, fx2, fy2, fscore, lm5 in sorted(yunet_faces, key=lambda f: f[4], reverse=True):
                fcx = (fx1 + fx2) / 2.0
                fcy = (fy1 + fy2) / 2.0
                best_yidx: int | None = None
                best_yscore = -1.0

                if yolo_boxes:
                    for yidx, (x1, y1, x2, y2, yconf) in enumerate(yolo_boxes):
                        if yidx in used_yolo:
                            continue
                        head_limit = y1 + (y2 - y1) * 0.60
                        if x1 <= fcx <= x2 and y1 <= fcy <= head_limit and yconf > best_yscore:
                            best_yidx = yidx
                            best_yscore = yconf

                if best_yidx is not None and yolo_boxes is not None:
                    used_yolo.add(best_yidx)
                    bx1, by1, bx2, by2, yconf = yolo_boxes[best_yidx]
                    body_box_matched = (bx1, by1, bx2, by2)
                    matched_body_boxes.append(body_box_matched)
                    candidates.append(
                        {
                            "conf": round(max(yconf, fscore) * 100.0, 1),
                            "face_found": True,
                            "bbox_px": (fx1, fy1, fx2, fy2),
                            "body_bbox_px": body_box_matched,
                            "landmarks_5pt": lm5,
                        }
                    )
                else:
                    unmatched_faces.append((fx1, fy1, fx2, fy2, fscore, lm5))

            # 1b. Geçerli eşleşmemiş yüzleri (örn. YOLO'nun kaçırdığı kalabalık grup üyelerini) koru;
            #     düşük güvenli (YOLO etkinken <0.78) arka plan/yansıma hayaletlerini ve eşleşmiş
            #     kişilerin alt gövde/el bölgesindeki düşük güvenli (<0.85) yanlış tespitleri ele.
            ref_luma = _compute_reference_face_luma(rgb_array, yunet_faces)
            has_yolo_model = yolo_boxes is not None
            for fx1, fy1, fx2, fy2, fscore, lm5 in unmatched_faces:
                fcx = (fx1 + fx2) / 2.0
                fcy = (fy1 + fy2) / 2.0
                if has_yolo_model and fscore < 0.78:
                    continue
                if not _is_plausible_face_patch(rgb_array, (fx1, fy1, fx2, fy2), fscore, ref_luma=ref_luma):
                    continue
                is_torso_false_hit = fscore < 0.85 and any(
                    mb[0] <= fcx <= mb[2] and (mb[1] + (mb[3] - mb[1]) * 0.45) <= fcy <= mb[3]
                    for mb in matched_body_boxes
                )
                if is_torso_false_hit:
                    continue
                candidates.append(
                    {
                        "conf": round(fscore * 100.0, 1),
                        "face_found": True,
                        "bbox_px": (fx1, fy1, fx2, fy2),
                        "body_bbox_px": None,
                        "landmarks_5pt": lm5,
                    }
                )

            # 2. Eşleşmemiş YOLO kutularında (üst %48 baş bölgesi, 2x büyütme) 2. aşama yerel ROI YuNet çalıştır;
            #    uzaktaki koridor geçenlerinin ve karanlık cam yansımalarının geri sızmaması için
            #    1. aşamadaki ön plan yüz boyutu, referans noktası ve yama kontrollerini aynen uygula.
            matched_face_boxes = [c["bbox_px"] for c in candidates if c["face_found"]]
            min_roi_face_h, min_roi_face_w = _compute_foreground_face_min_sizes(
                [fb[3] - fb[1] for fb in matched_face_boxes], w, h
            )
            if yolo_boxes:
                for yidx, (x1, y1, x2, y2, yconf) in enumerate(yolo_boxes):
                    if yidx in used_yolo:
                        continue
                    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                    bw, bh = cx2 - cx1, cy2 - cy1
                    # Zaten eşleşmiş bir yüzü çevreleyen yinelenen/çakışan YOLO gövde kutusunu atla
                    already_covers_face = any(
                        cx1 <= (fb[0] + fb[2]) / 2.0 <= cx2
                        and cy1 <= (fb[1] + fb[3]) / 2.0 <= cy1 + bh * 0.65
                        for fb in matched_face_boxes
                    )
                    if already_covers_face:
                        continue
                    if yconf >= 0.38 and bh >= max_body_h * 0.25:
                        roi_hit = self._detect_yunet_in_roi(rgb_array, (cx1, cy1, cx2, cy2))
                        if roi_hit is not None:
                            rfx1, rfy1, rfx2, rfy2, rfscore, rlm5 = roi_hit
                            rbox = (rfx1, rfy1, rfx2, rfy2)
                            rfw, rfh = rfx2 - rfx1, rfy2 - rfy1
                            is_foreground_face = (
                                rfh >= min_roi_face_h
                                and rfw >= min_roi_face_w
                                and _has_valid_face_landmarks(rbox, rlm5, rfscore)
                                and _is_plausible_face_patch(rgb_array, rbox, rfscore, ref_luma=ref_luma)
                            )
                            if is_foreground_face and not any(_bbox_iou(rbox, fb) >= 0.40 for fb in matched_face_boxes):
                                matched_face_boxes.append(rbox)
                                matched_body_boxes.append((cx1, cy1, cx2, cy2))
                                used_yolo.add(yidx)
                                candidates.append(
                                    {
                                        "conf": round(max(yconf, rfscore) * 100.0, 1),
                                        "face_found": True,
                                        "bbox_px": rbox,
                                        "body_bbox_px": (cx1, cy1, cx2, cy2),
                                        "landmarks_5pt": rlm5,
                                    }
                                )
                                continue

                    # 3. Hala yüz bulunamadıysa: yalnızca kenar dilimi olmayan belirgin ön plan kişilerini koru
                    is_edge_sliver = cx1 <= int(w * 0.025) or cx2 >= int(w * 0.975)
                    if is_edge_sliver:
                        continue
                    if yconf < 0.78 or bh < max_body_h * 0.50 or bw < w * 0.12:
                        continue
                    if any(_bbox_iou((cx1, cy1, cx2, cy2), mb) >= 0.55 for mb in matched_body_boxes):
                        continue
                    candidates.append(
                        {
                            "conf": round(yconf * 100.0, 1),
                            "face_found": False,
                            "bbox_px": (cx1, cy1, cx2, cy2),
                            "body_bbox_px": (cx1, cy1, cx2, cy2),
                            "landmarks_5pt": None,
                        }
                    )
        else:
            # Ön plan ve yineleme filtrelemeli çevrimdışı / birim testi Haar yedek akışı
            cascade = self._get_haar_face_cascade()
            gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
            raw_faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(32, 32))
            haar_list = [
                (int(fx), int(fy), int(fx + fw), int(fy + fh), 0.915) for (fx, fy, fw, fh) in raw_faces
            ]
            for f in _filter_foreground_faces(haar_list, w, h):
                candidates.append(
                    {
                        "conf": round(float(f[4]) * 100.0, 1),
                        "face_found": True,
                        "bbox_px": (int(f[0]), int(f[1]), int(f[2]), int(f[3])),
                        "body_bbox_px": None,
                        "landmarks_5pt": None,
                    }
                )

        candidates.sort(key=lambda c: (c["bbox_px"][0], c["bbox_px"][1]))
        return candidates

    def detect_people_and_ages(
        self, loaded: LoadedImage, min_confidence_pct: int | None = None
    ) -> PeopleAndAgeOutput:
        """Ön plan kişilerini (YuNet + YOLOv8n) tespit eder ve MiVOLO v2 (yedekli) ile yaş tahmini yapar."""
        h, w = loaded.rgb_array.shape[:2]
        min_conf = (min_confidence_pct / 100.0) if min_confidence_pct else self._settings.person_confidence_threshold

        yolo_boxes = self._try_yolo_person_boxes(loaded.rgb_array, min_conf)
        yunet_faces = self._detect_yunet_faces(loaded.rgb_array)
        candidates = self._collect_foreground_candidates(loaded.rgb_array, yolo_boxes, yunet_faces)

        all_face_boxes: list[tuple[int, int, int, int]] = [
            c["bbox_px"] for c in candidates if c["face_found"]
        ]
        all_body_boxes: list[tuple[int, int, int, int]] = [
            (max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3]))
            for b in (yolo_boxes or ())
        ]

        mivolo_face_bgr_crops: list[np.ndarray] = []
        mivolo_body_bgr_crops: list[np.ndarray | None] = []
        face_candidate_indices: list[int] = []
        for idx, cand in enumerate(candidates):
            if cand["face_found"]:
                box = cand["bbox_px"]
                body_box = cand.get("body_bbox_px")
                norm_body_box = (
                    (max(0, body_box[0]), max(0, body_box[1]), min(w, body_box[2]), min(h, body_box[3]))
                    if body_box is not None
                    else None
                )
                other_bodies = [pb for pb in all_body_boxes if pb != norm_body_box]
                face_candidate_indices.append(idx)
                mivolo_face_bgr_crops.append(_crop_mivolo_face_bgr(loaded.rgb_array, box))
                mivolo_body_bgr_crops.append(
                    _crop_body_bgr(
                        loaded.rgb_array,
                        norm_body_box,
                        all_face_boxes=all_face_boxes,
                        other_body_boxes=other_bodies,
                    )
                )

        # Birincil SOTA yaş tahmincisi: MiVOLO v2 (yüz + gövde, ~115 MB, uyarlanabilir yatay çevirme TTA)
        mivolo_ages = self._try_mivolo_age_batch(mivolo_face_bgr_crops, mivolo_body_bgr_crops)

        age_by_candidate: dict[int, float] = {}
        if mivolo_ages is not None and len(mivolo_ages) == len(face_candidate_indices):
            for pos, cand_idx in enumerate(face_candidate_indices):
                age_by_candidate[cand_idx] = mivolo_ages[pos]
        else:
            # MiVOLO v2 kullanılamadığında ikincil yedek akış (örn. çevrimdışı ortam / birim testleri)
            aligned_96_crops: list[np.ndarray] = []
            aligned_vit_pil_crops: list[Image.Image] = []
            for cand_idx in face_candidate_indices:
                cand = candidates[cand_idx]
                box = cand["bbox_px"]
                lm5 = cand.get("landmarks_5pt")
                aligned_96_crops.append(
                    _align_and_crop_face_rgb(
                        loaded.rgb_array,
                        box,
                        lm5,
                        output_size=96,
                        scale_factor=1.50,
                        y_shift_ratio=0.0,
                        align_eyes=False,
                        constant_border=True,
                    )
                )
                aligned_224 = _align_and_crop_face_rgb(
                    loaded.rgb_array,
                    box,
                    lm5,
                    output_size=224,
                    scale_factor=1.70,
                    y_shift_ratio=0.05,
                    align_eyes=True,
                    constant_border=False,
                )
                aligned_vit_pil_crops.append(Image.fromarray(aligned_224, mode="RGB"))

            insight_ages = self._try_insightface_age_batch(aligned_96_crops)
            fairface_ages = self._try_hf_age_batch(aligned_vit_pil_crops)
            for pos, cand_idx in enumerate(face_candidate_indices):
                if_age = insight_ages[pos] if insight_ages is not None and pos < len(insight_ages) else None
                ff_age = fairface_ages[pos] if fairface_ages is not None and pos < len(fairface_ages) else None
                fused_age = _fuse_hybrid_age(if_age, ff_age)
                if fused_age is not None:
                    age_by_candidate[cand_idx] = fused_age
                else:
                    bx1, by1, bx2, by2 = candidates[cand_idx]["bbox_px"]
                    age_by_candidate[cand_idx] = self._estimate_face_age_lightweight(
                        loaded.rgb_array[by1:by2, bx1:bx2]
                    )

        persons: list[DetectedPersonOutput] = []
        faces_count = 0
        for num, (cand_idx, cand) in enumerate(((i, c) for i, c in enumerate(candidates)), start=1):
            bx1, by1, bx2, by2 = cand["bbox_px"]
            face_found = bool(cand["face_found"])
            age = age_by_candidate.get(cand_idx) if face_found else None
            if face_found:
                faces_count += 1
            persons.append(
                DetectedPersonOutput(
                    index=num,
                    label=f"Kişi #{num:02d}",
                    age_group=_age_to_group(age),
                    estimated_age=age,
                    confidence=float(cand["conf"]),
                    face_detected=face_found,
                    bbox_x1=round(max(0.0, min(1.0, bx1 / w)), 4),
                    bbox_y1=round(max(0.0, min(1.0, by1 / h)), 4),
                    bbox_x2=round(max(0.0, min(1.0, bx2 / w)), 4),
                    bbox_y2=round(max(0.0, min(1.0, by2 / h)), 4),
                )
            )

        ages = [p.estimated_age for p in persons if p.estimated_age is not None]
        if ages:
            ranges = [compute_age_range(a) for a in ages]
            min_a = min(r[0] for r in ranges if r[0] is not None)
            max_a = max(r[1] for r in ranges if r[1] is not None)
            avg_a = sum(ages) / len(ages)
            demographics = f"{_age_to_group(avg_a)} Grubu ({min_a} - {max_a} Yaş)"
        else:
            demographics = "Görselde yaş tahmini yapılabilecek yüz tespit edilmedi."

        return PeopleAndAgeOutput(
            person_count=len(persons),
            faces_detected=faces_count,
            persons=persons,
            demographics_summary=demographics,
        )
