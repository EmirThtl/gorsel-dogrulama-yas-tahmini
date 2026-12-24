"""6 analiz servisinin tamamını ve Supabase PostgreSQL kalıcılığını koordine eden cephe (facade) katmanı."""

from datetime import datetime, timezone
from decimal import Decimal
import math
import time
import uuid

from backend.core.config import Settings, get_settings
from backend.core.model_manager import AIModelManager
from backend.db.models import Analysis, AnalysisDetail, DetectedAITag, DetectedPerson
from backend.repositories.analysis_repository import AnalysisRepository
from backend.schemas.api_schemas import (
    AIResultSchema,
    AITagItemSchema,
    AnalysisRecordResponse,
    BBoxNormSchema,
    ClassicResultSchema,
    HistoryKpiSchema,
    HistoryListResponse,
    MetadataResultSchema,
    PersonItemSchema,
)
from backend.services.ai_and_people_service import AIForgeryAndPeopleService, compute_age_range
from backend.services.classic_forgery_service import ClassicForgeryService
from backend.services.image_loader_service import ImageLoaderService
from backend.services.metadata_service import MetadataScannerService
from backend.services.storage_service import StorageService


class AnalysisOrchestrator:
    """US-1..US-6 akışlarını koordine eden ve 3NF ORM satırlarını ön yüz DTO'larına dönüştüren cephe sınıfı."""

    def __init__(self, repo: AnalysisRepository, settings: Settings | None = None) -> None:
        self._repo = repo
        self._settings = settings or get_settings()
        self._loader = ImageLoaderService(self._settings)
        self._metadata = MetadataScannerService()
        self._classic = ClassicForgeryService(self._settings)
        self._ai_people = AIForgeryAndPeopleService(self._settings)
        self._storage = StorageService(self._settings)
        self._manager = AIModelManager.get_instance(self._settings)

    def _generate_report_code(self) -> str:
        year = datetime.now(timezone.utc).year
        seq = self._repo.count_all() + 1
        suffix = uuid.uuid4().hex[:4].upper()
        return f"VV-{year}-{seq:04d}-{suffix}"

    @staticmethod
    def _format_date(dt: datetime) -> str:
        local_dt = dt.astimezone(timezone.utc)
        return local_dt.strftime("%d.%m.%Y - %H:%M")

    @staticmethod
    def _days_since(dt: datetime) -> int:
        ref = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - ref
        return max(0, delta.days)

    @staticmethod
    def _build_ai_explanation(
        *,
        classic: ClassicResultSchema,
        ai: AIResultSchema,
        metadata: MetadataResultSchema,
        is_verified: bool,
        file_format: str,
    ) -> tuple[str, list[str]]:
        """Mevcut adli skor ve üst veri bulgularından kural tabanlı karar özeti ve kanıt listesi üretir."""
        if ai.isAi and metadata.hasAiTag:
            summary = (
                "Bu görselde hem üst veri imzası hem de yapay zekâ modelleriyle yüksek düzeyde "
                "yapay zekâ üretim izi tespit edildi."
            )
        elif ai.isAi:
            summary = "Bu görselde yüksek düzeyde yapay zekâ üretim izi tespit edildi."
        elif metadata.hasAiTag:
            summary = "Dosya üst verilerinde yapay zekâ üretici imzası tespit edildi."
        elif classic.isForged:
            summary = "Görselde kopyala-yapıştır (Copy-Move) manipülasyon bulgusu tespit edildi."
        elif not is_verified:
            summary = "Görselde orta düzey sentetik sinyal veya eksik kaynak bilgisi nedeniyle inceleme öneriliyor."
        elif file_format.upper() == "GIF" and not metadata.hasExif:
            summary = (
                "Belirgin AI izi görülmedi; ancak 256 renkli GIF sıkıştırması nedeniyle kesin piksel doğrulaması sınırlıdır."
            )
        else:
            summary = "Görsel doğal fotoğraf karakteristikleriyle uyumlu görünüyor."

        evidence: list[str] = []

        # 1. Üst Veri / Metadata (US-4)
        if metadata.hasAiTag:
            if metadata.tags:
                containers = ", ".join(sorted({t.sourceContainer for t in metadata.tags}))
                tools = ", ".join(sorted({t.matchedTool for t in metadata.tags}))
                evidence.append(
                    f"Üst Veri (US-4): {containers} bloğunda yapay zekâ üretici etiketi yakalandı ({tools})."
                )
            else:
                evidence.append(f"Üst Veri (US-4): {metadata.aiTagDetail or 'AI üretici etiketi tespit edildi.'}")
        elif metadata.hasExif:
            evidence.append(
                f"Üst Veri (US-4): Kamera EXIF kaydı bulundu ({metadata.camera}) ve AI üretici imzasına rastlanmadı."
            )
        else:
            evidence.append("Üst Veri (US-4): EXIF/C2PA kaynak bilgisi bulunmadı; üst veri katmanı nötr değerlendirildi.")

        # 2. Çift AI Modeli (US-3)
        heatmap = ai.heatmapData or {}
        raiw_info = heatmap.get("raiw") if isinstance(heatmap.get("raiw"), dict) else {}
        damped = bool(heatmap.get("disagreement_damped"))
        m1_fake = ai.xceptionFakePct
        m2_fake = ai.cnnFakePct
        m1_nat = round(max(0.0, 100.0 - m1_fake), 1)
        m2_nat = round(max(0.0, 100.0 - m2_fake), 1)

        if ai.isAi:
            provider = str(raiw_info.get("subfamily") or raiw_info.get("provider") or "").strip()
            provider_note = f" (olası üretici: {provider})" if provider and provider != "unknown" else ""
            if m1_fake >= 50.0 and m2_fake >= 50.0:
                evidence.append(
                    f"Çift AI Modeli (US-3): Birincil ONNX modeli %{m1_fake:.1f}, ikincil Swin/adli model "
                    f"%{m2_fake:.1f} sentetik olasılığıyla yapay zekâ yönünde uzlaştı{provider_note}."
                )
            else:
                evidence.append(
                    f"Çift AI Modeli (US-3): Birincil ONNX modeli %{m1_fake:.1f}, ikincil Swin/adli model "
                    f"%{m2_fake:.1f} sentetik skoru üreterek bileşik eşiği aştı{provider_note}."
                )
        elif damped:
            evidence.append(
                f"Çift AI Modeli (US-3): Birincil ONNX modeli %{m1_nat:.1f} doğal (%{m1_fake:.1f} sahte) verirken "
                f"ikincil modeldeki sapma (%{m2_fake:.1f}) sensör gürültüsü kanıtlarıyla dengelendi."
            )
        else:
            evidence.append(
                f"Çift AI Modeli (US-3): Birincil ONNX modeli %{m1_nat:.1f} doğal (%{m1_fake:.1f} sahte), "
                f"ikincil Swin/adli model %{m2_nat:.1f} doğal (%{m2_fake:.1f} sahte) sonucuyla doğal görüntüde uzlaştı."
            )

        # 3. Adli Sinyaller (ELA / SRM / Doku)
        signals = heatmap.get("signals") if isinstance(heatmap.get("signals"), dict) else {}
        if signals:
            srm_pct = float(signals.get("srm_noise_pct", 0.0))
            ela_pct = float(signals.get("ela_uniformity_pct", 0.0))
            tex_pct = float(signals.get("texture_inconsistency_pct", 0.0))
            has_signal_anomaly = (srm_pct >= 50.0 and tex_pct >= 35.0) or (ai.isAi and (srm_pct >= 45.0 or ela_pct >= 55.0))
            if has_signal_anomaly:
                evidence.append(
                    f"Adli Sinyaller (ELA/SRM): Sensör gürültüsü (%{srm_pct:.1f} SRM), sıkıştırma (%{ela_pct:.1f} ELA) "
                    f"ve yerel dokuda (%{tex_pct:.1f}) doğal kamera yapısından sapan anormallik gözlendi."
                )
            else:
                evidence.append(
                    f"Adli Sinyaller (ELA/SRM): Sıkıştırma (%{ela_pct:.1f} ELA), gürültü kalıntısı (%{srm_pct:.1f} SRM) "
                    f"ve doku tutarlılığı (%{tex_pct:.1f}) doğal kamera sensörü aralığında."
                )

        # 4. Klasik Sahtecilik (US-2 — yalnızca eşik üzerindeyse kanıt listesine eklenir)
        if classic.isForged or classic.copyMovePct >= classic.thresholdPct:
            evidence.append(
                f"Klasik Sahtecilik (US-2): ORB/AKAZE kopyala-yapıştır oranı %{classic.copyMovePct:.1f} ile "
                f"%{classic.thresholdPct:.1f} eşiğinin üzerinde ({classic.matches} eşleşen nokta)."
            )

        return summary, evidence

    @classmethod
    def to_response_dto(cls, record: Analysis) -> AnalysisRecordResponse:
        """3NF Analysis ORM grafiğini ön yüzün beklediği kesin JSON sözleşmesine dönüştürür."""
        d = record.details
        short_hash = (
            f"{record.sha256_hash[:8]}...{record.sha256_hash[-8:]}"
            if len(record.sha256_hash) > 16
            else record.sha256_hash
        )

        classic_dto = ClassicResultSchema(
            isForged=bool(d.classic_is_forged) if d else False,
            copyMovePct=float(d.classic_copy_move_pct) if d else 0.0,
            thresholdPct=float(d.classic_threshold_pct) if d else 15.0,
            orbKeypoints=int(d.classic_orb_keypoints) if d else 0,
            akazeKeypoints=int(d.classic_akaze_keypoints) if d else 0,
            matches=int(d.classic_matched_points) if d else 0,
            riskLabel=d.classic_risk_label if d else "Çok Düşük Risk",
            overlayData=dict(d.classic_overlay_data) if d and d.classic_overlay_data else {},
        )

        ai_dto = AIResultSchema(
            isAi=bool(d.ai_is_generated) if d else False,
            xceptionFakePct=float(d.xception_fake_pct) if d else 0.0,
            cnnFakePct=float(d.custom_cnn_fake_pct) if d else 0.0,
            ensemblePct=float(d.ai_ensemble_pct) if d else 0.0,
            verdict=d.ai_verdict if d else "Doğal / AI Üretimi Değil",
            heatmapData=dict(d.heatmap_overlay_data) if d and d.heatmap_overlay_data else {},
        )

        tag_dtos = [
            AITagItemSchema(
                sourceContainer=t.source_container,
                tagKey=t.tag_key,
                tagValue=t.tag_value,
                matchedTool=t.matched_tool,
                severity=t.severity,
            )
            for t in record.ai_tags
        ]

        metadata_dto = MetadataResultSchema(
            hasExif=record.has_exif,
            hasAiTag=record.has_ai_tags,
            shortStatus=record.metadata_short_status,
            camera=d.camera_device if d else "Bilinmiyor",
            software=d.software_traces if d else "Bulunmadı",
            aiTagDetail=d.ai_tag_summary if d else "",
            captureDate=(d.original_capture_date or "Mevcut Değil") if d else "Mevcut Değil",
            tags=tag_dtos,
        )

        person_dtos: list[PersonItemSchema] = []
        for p in record.persons:
            est_age = float(p.estimated_age) if p.estimated_age is not None else None
            age_min, age_max, age_range = compute_age_range(est_age)
            person_dtos.append(
                PersonItemSchema(
                    index=p.person_index,
                    label=p.person_label,
                    group=p.age_group,
                    age=est_age,
                    ageMin=age_min,
                    ageMax=age_max,
                    ageRange=age_range,
                    confidence=float(p.detection_confidence),
                    faceDetected=p.face_detected,
                    bboxNorm=BBoxNormSchema(
                        x1=float(p.bbox_x1),
                        y1=float(p.bbox_y1),
                        x2=float(p.bbox_x2),
                        y2=float(p.bbox_y2),
                    ),
                )
            )

        ai_decision_summary, ai_evidence = cls._build_ai_explanation(
            classic=classic_dto,
            ai=ai_dto,
            metadata=metadata_dto,
            is_verified=record.is_verified,
            file_format=record.file_format,
        )

        return AnalysisRecordResponse(
            id=record.report_code,
            dbId=str(record.id),
            imageUrl=record.image_url,
            filename=record.filename,
            format=record.file_format,
            sizeBytes=record.file_size_bytes,
            width=record.width,
            height=record.height,
            dateLabel=cls._format_date(record.created_at),
            daysAgo=cls._days_since(record.created_at),
            sha256=short_hash,
            verified=record.is_verified,
            trustScore=float(record.trust_score),
            deviceUsed=record.device_used,
            processingTimeMs=record.processing_time_ms,
            classic=classic_dto,
            ai=ai_dto,
            metadata=metadata_dto,
            persons=person_dtos,
            demographics=d.demographics_summary if d else "",
            forensicSummary=d.forensic_summary if d else "",
            ai_decision_summary=ai_decision_summary,
            ai_evidence=ai_evidence,
        )

    def run_and_persist(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        user_id: uuid.UUID | None = None,
        analysis_mode: str = "standard",
        save_to_db: bool = True,
        min_confidence_pct: int | None = None,
    ) -> AnalysisRecordResponse:
        """6 aşamalı doğrulama hattının tamamını çalıştırır ve sonuçları Supabase PostgreSQL veritabanına kaydeder."""
        started = time.perf_counter()

        loaded = self._loader.load(filename, raw_bytes)
        meta = self._metadata.scan(loaded)
        classic = self._classic.analyze(loaded)
        ai = self._ai_people.detect_ai_forgery(
            loaded,
            has_ai_tags=meta.has_ai_tags,
            has_exif=meta.has_exif,
        )
        people = self._ai_people.detect_people_and_ages(loaded, min_confidence_pct=min_confidence_pct)

        elapsed_ms = int(round((time.perf_counter() - started) * 1000))

        # Kalibre edilmiş güven skoru: eksik EXIF nötr/doğrulanmamış kabul edilir (gerçeklik skorunu asla artırmaz)
        ai_penalty = ai.ensemble_pct * 0.85
        classic_penalty = classic.copy_move_pct * 0.45
        tag_penalty = 30.0 if meta.has_ai_tags else 0.0
        missing_provenance_penalty = 10.0 if (not meta.has_exif and not meta.has_ai_tags) else 0.0

        raw_trust = 100.0 - ai_penalty - classic_penalty - tag_penalty - missing_provenance_penalty
        # EXIF/kamera köken bilgisi yoksa maksimum kesinliği %78 ile, 256 renkli GIF'te ise %58 ile sınırla
        is_lossy_gif = loaded.file_format == "GIF" and (not meta.has_exif) and (not meta.has_ai_tags)
        if meta.has_exif:
            max_cap = 99.0
        elif is_lossy_gif:
            max_cap = 58.0
        else:
            max_cap = 78.0
        trust_score = round(max(2.0, min(max_cap, raw_trust)), 1)

        borderline_without_exif = (not meta.has_exif) and (ai.ensemble_pct >= self._settings.ai_forgery_threshold_pct - 10.0)
        is_verified = (
            (not classic.is_forged)
            and (not ai.is_ai_generated)
            and (not meta.has_ai_tags)
            and (not borderline_without_exif)
        )

        if is_verified and meta.has_exif:
            forensic_summary = (
                "Görsel klasik görüntü işleme (ORB/AKAZE), metadata (EXIF) ve yapay zeka modelleri ile taranmıştır. "
                "Kamera metadata izi mevcut olup manipülasyon veya AI üretim bulgusuna rastlanmamıştır."
            )
        elif is_verified and is_lossy_gif:
            forensic_summary = (
                "Belirgin manipülasyon veya AI etiketi tespit edilmedi; ancak GIF formatının 256 renk paleti ve "
                "noktalama (dithering) sıkıştırması 24-bit piksel izlerini sildiği için kesin AI doğrulaması "
                "sınırlıdır. Kesin doğrulama için orijinal JPEG veya PNG dosyasını yüklemeniz önerilir."
            )
        elif is_verified:
            forensic_summary = (
                "Klasik ve AI analizlerinde belirgin sahtecilik tespit edilmedi; ancak dosyada EXIF/C2PA kamera "
                "bilgisi bulunmadığından kesin kaynak doğrulaması nötr olarak değerlendirildi."
            )
        else:
            forensic_summary = (
                "DİKKAT: Yapay zeka tespit modelleri, frekans/ELA analizi, klasik copy-move taraması veya "
                "metadata incelemesinde yüksek sentetik üretim / manipülasyon şüphesi saptandı."
            )

        report_code = self._generate_report_code()
        owner_folder = str(user_id) if user_id is not None else "public"
        storage_url = self._storage.upload_image(
            image_bytes=loaded.preview_jpeg_bytes,
            object_path=f"{owner_folder}/{report_code}.jpg",
            content_type="image/jpeg",
        )

        analysis = Analysis(
            report_code=report_code,
            user_id=user_id,
            filename=loaded.filename,
            file_format=loaded.file_format,
            file_size_bytes=loaded.file_size_bytes,
            width=loaded.width,
            height=loaded.height,
            sha256_hash=loaded.sha256_hash,
            image_url=storage_url,
            is_verified=is_verified,
            trust_score=Decimal(str(trust_score)),
            person_count=people.person_count,
            faces_detected=people.faces_detected,
            has_exif=meta.has_exif,
            has_ai_tags=meta.has_ai_tags,
            metadata_short_status=meta.short_status,
            analysis_mode=analysis_mode,
            device_used=self._manager.device,
            processing_time_ms=elapsed_ms,
        )

        details = AnalysisDetail(
            classic_is_forged=classic.is_forged,
            classic_copy_move_pct=Decimal(str(classic.copy_move_pct)),
            classic_threshold_pct=Decimal(str(classic.threshold_pct)),
            classic_orb_keypoints=classic.orb_keypoints,
            classic_akaze_keypoints=classic.akaze_keypoints,
            classic_matched_points=classic.matched_points,
            classic_risk_label=classic.risk_label,
            classic_overlay_data=classic.overlay_data,
            ai_is_generated=ai.is_ai_generated,
            xception_fake_pct=Decimal(str(ai.xception_fake_pct)),
            custom_cnn_fake_pct=Decimal(str(ai.custom_cnn_fake_pct)),
            ai_ensemble_pct=Decimal(str(ai.ensemble_pct)),
            ai_verdict=ai.verdict,
            heatmap_overlay_data=ai.heatmap_data,
            camera_device=meta.camera_device,
            software_traces=meta.software_traces,
            ai_tag_summary=meta.ai_tag_summary,
            original_capture_date=meta.original_capture_date,
            raw_metadata=meta.raw_metadata,
            demographics_summary=people.demographics_summary,
            forensic_summary=forensic_summary,
        )

        person_rows = [
            DetectedPerson(
                person_index=p.index,
                person_label=p.label,
                age_group=p.age_group,
                estimated_age=Decimal(str(p.estimated_age)) if p.estimated_age is not None else None,
                detection_confidence=Decimal(str(p.confidence)),
                face_detected=p.face_detected,
                bbox_x1=Decimal(str(p.bbox_x1)),
                bbox_y1=Decimal(str(p.bbox_y1)),
                bbox_x2=Decimal(str(p.bbox_x2)),
                bbox_y2=Decimal(str(p.bbox_y2)),
            )
            for p in people.persons
        ]

        tag_rows = [
            DetectedAITag(
                source_container=t.source_container,
                tag_key=t.tag_key,
                tag_value=t.tag_value,
                matched_tool=t.matched_tool,
                severity=t.severity,
            )
            for t in meta.tags
        ]

        if save_to_db:
            persisted = self._repo.create_full_analysis(analysis, details, person_rows, tag_rows)
            return self.to_response_dto(persisted)

        analysis.id = uuid.uuid4()
        analysis.created_at = datetime.now(timezone.utc)
        analysis.details = details
        analysis.persons = person_rows
        analysis.ai_tags = tag_rows
        return self.to_response_dto(analysis)

    def get_history(
        self,
        *,
        user_id: uuid.UUID | None = None,
        query: str = "",
        date_filter: str = "all",
        status_filter: str = "all",
        people_filter: str = "all",
        page: int = 1,
        page_size: int = 5,
    ) -> HistoryListResponse:
        total, verified, risk = self._repo.count_kpis(user_id=user_id)
        records, total_filtered = self._repo.list_filtered(
            user_id=user_id,
            query=query,
            date_filter=date_filter,
            status_filter=status_filter,
            people_filter=people_filter,
            page=page,
            page_size=page_size,
        )
        total_pages = max(1, math.ceil(total_filtered / max(1, page_size)))
        return HistoryListResponse(
            kpi=HistoryKpiSchema(total=total, verified=verified, risk=risk),
            page=page,
            page_size=page_size,
            total_filtered=total_filtered,
            total_pages=total_pages,
            items=[self.to_response_dto(rec) for rec in records],
        )

    def get_detail(self, report_code: str, user_id: uuid.UUID | None = None) -> AnalysisRecordResponse:
        record = self._repo.get_by_report_code(report_code, user_id=user_id)
        return self.to_response_dto(record)
