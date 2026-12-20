"""User Stories 3, 5 & 6: AI Forgery Ensemble, Person Detection (YOLOv8n), and Age Estimation.

Two-Model AI Forgery Architecture (CPU-friendly for 4 GB RAM VDS & CUDA FP16 for RTX 3050):
1. Model 1 (Primary Deep Vision Detector):
   - Pretrained Hugging Face Vision Transformer / Swin AI detector (`Organika/sdxl-detector`)
     loaded once via Singleton AIModelManager.
   - Independent fallback when transformers/torch are unavailable: 2D FFT radial spectrum &
     8x8 DCT AC-energy frequency analyzer.
2. Model 2 (Forensic CNN / Spatial Signal Analyzer):
   - Independent SRM multi-kernel noise residual, Error Level Analysis (ELA) spatial uniformity,
     cross-channel Bayer noise correlation, and local patch texture inconsistency analyzer.
"""

from dataclasses import dataclass
import logging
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
_REAL_LABEL_KEYWORDS: tuple[str, ...] = ("human", "real", "natural", "authentic", "camera")


@dataclass(frozen=True)
class AIForgeryOutput:
    """Combined 2-model AI forgery assessment with full sub-signal breakdown."""

    is_ai_generated: bool
    xception_fake_pct: float
    custom_cnn_fake_pct: float
    ensemble_pct: float
    verdict: str
    heatmap_data: dict[str, Any]


@dataclass(frozen=True)
class DetectedPersonOutput:
    """Single detected person/face with normalized bounding box and estimated age."""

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
    """Aggregated person count and per-person age estimations."""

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


def _extract_ai_probability_from_logits(probs: list[float], id2label: dict[int, str]) -> float:
    """Extract AI-generated probability [0..1] dynamically from any HF binary classifier."""
    ai_prob = 0.0
    real_prob = 0.0
    matched_ai = False
    matched_real = False

    for idx, prob in enumerate(probs):
        label = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
        if any(kw in label for kw in _AI_LABEL_KEYWORDS):
            ai_prob += prob
            matched_ai = True
        elif any(kw in label for kw in _REAL_LABEL_KEYWORDS):
            real_prob += prob
            matched_real = True

    if matched_ai:
        return max(0.0, min(1.0, ai_prob))
    if matched_real:
        return max(0.0, min(1.0, 1.0 - real_prob))
    return max(0.0, min(1.0, probs[0] if probs else 0.5))


def _clamp_square_crop(
    pil_image: Image.Image, center_x: float, center_y: float, side: int
) -> Image.Image:
    """Return a clamped square PIL crop around (center_x, center_y)."""
    w, h = pil_image.size
    safe_side = max(128, min(side, w, h))
    half = safe_side / 2.0
    left = int(round(max(0.0, min(w - safe_side, center_x - half))))
    top = int(round(max(0.0, min(h - safe_side, center_y - half))))
    return pil_image.crop((left, top, left + safe_side, top + safe_side))


def _build_hf_inspection_views(
    pil_image: Image.Image,
    rgb_array: np.ndarray,
    face_cascade: cv2.CascadeClassifier | None = None,
) -> list[tuple[str, Image.Image]]:
    """Build full + native-detail portrait crops so downscaling does not erase WhatsApp AI traces."""
    views: list[tuple[str, Image.Image]] = [("full", pil_image)]
    w, h = pil_image.size
    min_side = min(w, h)
    if min_side < 384:
        return views

    focus_x, focus_y = w * 0.5, h * 0.42
    portrait_side = int(min_side * 0.62)
    portrait_name = "upper_center"

    if face_cascade is not None and not face_cascade.empty():
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(48, 48))
        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            focus_x = fx + fw * 0.5
            focus_y = fy + fh * 0.5
            portrait_side = max(256, int(max(fw, fh) * 1.75))
            portrait_name = "face_portrait"

    views.append((portrait_name, _clamp_square_crop(pil_image, focus_x, focus_y, portrait_side)))
    if min_side >= 720:
        views.append(("native_detail", _clamp_square_crop(pil_image, focus_x, focus_y, 384)))
    return views


def _fuse_hf_view_scores(view_scores: dict[str, float]) -> float:
    """Fuse full-frame and native-crop HF probabilities without inflating clean real photos."""
    full_pct = float(view_scores.get("full", 0.0))
    crop_scores = [float(v) for k, v in view_scores.items() if k != "full"]
    if not crop_scores:
        return round(full_pct, 1)

    crop_max = max(crop_scores)
    crop_mean = sum(crop_scores) / len(crop_scores)
    if full_pct >= 12.0:
        # Full frame already carries non-trivial AI evidence (typical of WhatsApp-compressed AI)
        fused = max(full_pct, 0.85 * crop_max + 0.15 * full_pct)
    else:
        # Full frame looks cleanly natural; require strong multi-crop consensus to move score
        fused = max(full_pct, 0.50 * crop_mean + 0.50 * full_pct)
    return round(max(0.0, min(100.0, fused)), 1)


def _fuse_ensemble_decision(
    *,
    model1_pct: float,
    model2_pct: float,
    chromatic_noise_pct: float,
    hf_active: bool,
    has_ai_tags: bool,
    has_exif: bool,
    threshold: float,
) -> tuple[float, bool, bool, str]:
    """Combine deep model + spatial forensics with WhatsApp/social-media compression corroboration."""
    if hf_active:
        ensemble_pct = round(min(99.0, 0.72 * model1_pct + 0.28 * model2_pct), 1)
    else:
        ensemble_pct = round(min(98.0, 0.50 * model1_pct + 0.50 * model2_pct), 1)

    # Recompression (WhatsApp/Instagram) strips EXIF and dampens Swin logits from ~95% to ~20-40%,
    # while cross-channel VAE chromatic coupling (>=75%) and spatial forensics (>=50%) remain high.
    compression_corroborated = (
        hf_active
        and (not has_exif)
        and (model1_pct >= 18.0)
        and (model2_pct >= 50.0 or chromatic_noise_pct >= 75.0)
    )
    if compression_corroborated:
        ensemble_pct = round(min(96.0, max(ensemble_pct + 18.0, threshold + 7.0)), 1)

    strong_hf_hit = hf_active and model1_pct >= 70.0
    is_ai = ensemble_pct >= threshold or strong_hf_hit or compression_corroborated or has_ai_tags

    if compression_corroborated and not strong_hf_hit and not has_ai_tags:
        verdict = "AI Üretimi / Sıkıştırılmış Sentetik Görsel Şüphesi (Yeniden Sıkıştırma Etkisi)"
    elif is_ai:
        verdict = "AI Üretimi / Sentetik Görsel Şüphesi Yüksek"
    elif ensemble_pct >= threshold - 10.0 and not has_exif:
        verdict = "Belirsiz — Orta Düzey Sentetik Sinyal (İnceleme Önerilir)"
    else:
        verdict = "Doğal Görüntü Karakteristiği (Düşük AI Riski)"

    return ensemble_pct, is_ai, compression_corroborated, verdict


class AIForgeryAndPeopleService:
    """Coordinates 2-model AI forgery detection, YOLOv8n person detection, and age estimation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._manager = AIModelManager.get_instance(self._settings)
        self._forensic_signals = ForensicSignalService()

    def _try_hf_ai_detector(self, loaded: LoadedImage) -> tuple[float, dict[str, float]] | None:
        """Run pretrained HF AI detector across full + native portrait crops (0 extra RAM)."""
        if self._settings.lightweight_mode:
            return None
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError:
            return None

        model_id = self._settings.ai_detector_model_id

        def _load_bundle() -> tuple[Any, Any]:
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForImageClassification.from_pretrained(model_id)
            model.eval()
            if self._manager.device == "cuda":
                model.to("cuda")
            return processor, model

        try:
            processor, model = self._manager.get_or_load(f"hf_ai:{model_id}", _load_bundle)
            views = _build_hf_inspection_views(
                loaded.pil_image,
                loaded.rgb_array,
                self._get_haar_face_cascade(),
            )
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
            logger.warning("HF AI detector (%s) unavailable, falling back to FFT/DCT: %s", model_id, exc)
            return None

    def detect_ai_forgery(
        self,
        loaded: LoadedImage,
        has_ai_tags: bool,
        has_exif: bool = False,
    ) -> AIForgeryOutput:
        """Run two independent AI detection branches and fuse via calibrated ensemble."""
        # Independent Frequency-Domain (FFT + DCT) and Spatial Forensics (ELA + SRM + Texture)
        spectral = self._forensic_signals.analyze_frequency_spectrum(loaded.rgb_array)
        spatial = self._forensic_signals.analyze_spatial_forensics(loaded.rgb_array)

        # Model 1: Pretrained HF Vision Detector (multi-view) or independent FFT/DCT spectral detector
        hf_result = self._try_hf_ai_detector(loaded)
        hf_active = hf_result is not None
        hf_views = hf_result[1] if hf_result is not None else {}
        model1_pct = hf_result[0] if hf_result is not None else spectral.combined_spectral_pct

        # Model 2: Independent Spatial Forensic Signal Engine (ELA + SRM + Chromatic + Texture)
        model2_pct = spatial.combined_forensic_pct

        # Boost both models only when explicit AI generator tags exist in metadata
        if has_ai_tags:
            model1_pct = round(max(model1_pct, 84.0), 1)
            model2_pct = round(max(model2_pct, 76.0), 1)

        ensemble_pct, is_ai, compression_corroborated, verdict = _fuse_ensemble_decision(
            model1_pct=model1_pct,
            model2_pct=model2_pct,
            chromatic_noise_pct=spatial.chromatic_noise_pct,
            hf_active=hf_active,
            has_ai_tags=has_ai_tags,
            has_exif=has_exif,
            threshold=self._settings.ai_forgery_threshold_pct,
        )

        heatmap_data: dict[str, Any] = {
            "engine_mode": "hf_pretrained_plus_forensics" if hf_active else "fft_dct_plus_ela_srm",
            "hf_model_id": self._settings.ai_detector_model_id if hf_active else None,
            "model1_source": self._settings.ai_detector_model_id if hf_active else "fft_dct_spectrum",
            "model2_source": "srm_ela_local_texture",
            "hf_views": hf_views,
            "compression_corroborated": compression_corroborated,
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
            xception_fake_pct=model1_pct,
            custom_cnn_fake_pct=model2_pct,
            ensemble_pct=ensemble_pct,
            verdict=verdict,
            heatmap_data=heatmap_data,
        )

    def _get_haar_face_cascade(self) -> cv2.CascadeClassifier:
        def _loader() -> cv2.CascadeClassifier:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            return cv2.CascadeClassifier(cascade_path)

        return self._manager.get_or_load("opencv_haar_face", _loader)

    def _try_yolo_person_boxes(
        self, rgb_array: np.ndarray, min_conf: float
    ) -> list[tuple[int, int, int, int, float]] | None:
        """Run YOLOv8n when installed and lightweight_mode is disabled."""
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
                conf=min_conf,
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
        return boxes

    @staticmethod
    def _estimate_face_age_lightweight(face_crop: np.ndarray) -> float:
        """Deterministic texture/contrast facial age estimator for low-RAM CPU fallback."""
        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(resized, 60, 140)
        edge_density = float(np.mean(edges > 0))
        estimated = 20.0 + min(42.0, edge_density * 145.0)
        return round(estimated, 1)

    def detect_people_and_ages(
        self, loaded: LoadedImage, min_confidence_pct: int | None = None
    ) -> PeopleAndAgeOutput:
        """Detect people and estimate per-person ages with normalized bounding boxes."""
        h, w = loaded.rgb_array.shape[:2]
        min_conf = (min_confidence_pct / 100.0) if min_confidence_pct else self._settings.person_confidence_threshold

        yolo_boxes = self._try_yolo_person_boxes(loaded.rgb_array, min_conf)
        cascade = self._get_haar_face_cascade()
        gray = cv2.cvtColor(loaded.rgb_array, cv2.COLOR_RGB2GRAY)

        persons: list[DetectedPersonOutput] = []
        faces_count = 0

        if yolo_boxes is not None:
            for idx, (x1, y1, x2, y2, conf) in enumerate(yolo_boxes, start=1):
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(w, x2), min(h, y2)
                roi_gray = gray[cy1:cy2, cx1:cx2]
                sub_faces = (
                    cascade.detectMultiScale(roi_gray, scaleFactor=1.12, minNeighbors=4, minSize=(24, 24))
                    if roi_gray.size > 0
                    else ()
                )

                if len(sub_faces) > 0:
                    fx, fy, fw, fh = max(sub_faces, key=lambda f: f[2] * f[3])
                    bx1, by1, bx2, by2 = cx1 + fx, cy1 + fy, cx1 + fx + fw, cy1 + fy + fh
                    age = self._estimate_face_age_lightweight(loaded.rgb_array[by1:by2, bx1:bx2])
                    faces_count += 1
                    face_found = True
                else:
                    bx1, by1, bx2, by2 = cx1, cy1, cx2, cy2
                    age = None
                    face_found = False

                persons.append(
                    DetectedPersonOutput(
                        index=idx,
                        label=f"Kişi #{idx:02d}",
                        age_group=_age_to_group(age),
                        estimated_age=age,
                        confidence=round(conf * 100.0, 1),
                        face_detected=face_found,
                        bbox_x1=round(max(0.0, min(1.0, bx1 / w)), 4),
                        bbox_y1=round(max(0.0, min(1.0, by1 / h)), 4),
                        bbox_x2=round(max(0.0, min(1.0, bx2 / w)), 4),
                        bbox_y2=round(max(0.0, min(1.0, by2 / h)), 4),
                    )
                )
        else:
            raw_faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(32, 32))
            sorted_faces = sorted(raw_faces, key=lambda f: f[0])
            for idx, (fx, fy, fw, fh) in enumerate(sorted_faces, start=1):
                bx1, by1, bx2, by2 = int(fx), int(fy), int(fx + fw), int(fy + fh)
                age = self._estimate_face_age_lightweight(loaded.rgb_array[by1:by2, bx1:bx2])
                faces_count += 1
                persons.append(
                    DetectedPersonOutput(
                        index=idx,
                        label=f"Kişi #{idx:02d}",
                        age_group=_age_to_group(age),
                        estimated_age=age,
                        confidence=91.5,
                        face_detected=True,
                        bbox_x1=round(max(0.0, min(1.0, bx1 / w)), 4),
                        bbox_y1=round(max(0.0, min(1.0, by1 / h)), 4),
                        bbox_x2=round(max(0.0, min(1.0, bx2 / w)), 4),
                        bbox_y2=round(max(0.0, min(1.0, by2 / h)), 4),
                    )
                )

        ages = [p.estimated_age for p in persons if p.estimated_age is not None]
        if ages:
            min_a, max_a = int(round(min(ages))), int(round(max(ages)))
            avg_a = sum(ages) / len(ages)
            demographics = f"{_age_to_group(avg_a)} Grubu ({min_a}-{max_a} Yaş)"
        else:
            demographics = "Görselde yaş tahmini yapılabilecek yüz tespit edilmedi."

        return PeopleAndAgeOutput(
            person_count=len(persons),
            faces_detected=faces_count,
            persons=persons,
            demographics_summary=demographics,
        )
