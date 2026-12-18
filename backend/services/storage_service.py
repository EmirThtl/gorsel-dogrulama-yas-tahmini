"""Supabase Storage uploader keeping binary image data completely out of PostgreSQL."""

import logging

import httpx

from backend.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class StorageService:
    """Uploads analyzed image previews to Supabase Storage and returns public URLs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @property
    def is_configured(self) -> bool:
        """Return True when Supabase URL and service_role/secret key are configured."""
        return bool(
            self._settings.supabase_url.strip()
            and self._settings.supabase_service_role_key.strip()
        )

    def build_public_url(self, object_path: str) -> str:
        """Construct the public HTTPS URL for a stored object."""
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
        """Upload image bytes to Supabase Storage and return the stored URL/path."""
        if not self.is_configured:
            logger.warning(
                "SUPABASE_SERVICE_ROLE_KEY not configured; returning virtual path for %s.",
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
