"""İkili görsel verilerini PostgreSQL dışında tamamen ayrı tutan Supabase Storage yükleyicisi."""

import logging

import httpx

from backend.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class StorageService:
    """Analiz edilen görsel önizlemelerini Supabase Storage'a yükler ve herkese açık URL'leri döndürür."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @property
    def is_configured(self) -> bool:
        """Supabase URL ve service_role/gizli anahtarı yapılandırıldığında True döndürür."""
        return bool(
            self._settings.supabase_url.strip()
            and self._settings.supabase_service_role_key.strip()
        )

    def build_public_url(self, object_path: str) -> str:
        """Depolanan bir nesne için herkese açık HTTPS URL'sini oluşturur."""
        base = self._settings.supabase_url.rstrip("/")
        bucket = self._settings.supabase_storage_bucket.strip("/")
        clean_path = object_path.lstrip("/")
        return f"{base}/storage/v1/object/public/{bucket}/{clean_path}"

    def upload_image(
        self,
        *,
        image_bytes: bytes,
        object_path: str,
        content_type: str = "image/jpeg",
    ) -> str:
        """Görsel baytlarını Supabase Storage'a yükler ve depolanan URL/yolu döndürür."""
        if not self.is_configured:
            logger.warning(
                "SUPABASE_SERVICE_ROLE_KEY yapılandırılmadı; %s için sanal yol döndürülüyor.",
                object_path,
            )
            return f"storage://{self._settings.supabase_storage_bucket}/{object_path}"

        base = self._settings.supabase_url.rstrip("/")
        bucket = self._settings.supabase_storage_bucket.strip("/")
        clean_path = object_path.lstrip("/")
        upload_url = f"{base}/storage/v1/object/{bucket}/{clean_path}"
        service_key = self._settings.supabase_service_role_key.strip()

        headers = {
            "Authorization": f"Bearer {service_key}",
            "apikey": service_key,
            "Content-Type": content_type,
            "x-upsert": "true",
        }

        with httpx.Client(timeout=20.0) as client:
            response = client.post(upload_url, headers=headers, content=image_bytes)
            response.raise_for_status()

        return self.build_public_url(clean_path)
