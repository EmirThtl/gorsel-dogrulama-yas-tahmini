"""Kullanıcı Hikayesi 1: Görsel sihirli bayt (magic bytes) doğrulaması, çözümleme, SHA-256 özetleme ve JPEG sıkıştırma."""

from dataclasses import dataclass
import hashlib
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.core.config import Settings, get_settings
from backend.core.exceptions import ImageTooLargeError, UnsupportedImageError

_MAGIC_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "JPEG"),
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"GIF87a", "GIF"),
    (b"GIF89a", "GIF"),
)


@dataclass(frozen=True)
class LoadedImage:
    """Analiz servisleri arasında aktarılan doğrulanmış ve çözümlenmiş görsel yükü."""

    filename: str
    file_format: str
    file_size_bytes: int
    width: int
    height: int
    sha256_hash: str
    raw_bytes: bytes
    rgb_array: np.ndarray
    pil_image: Image.Image
    preview_jpeg_bytes: bytes


class ImageLoaderService:
    """JPEG/PNG/GIF/WEBP yüklemelerini sihirli baytlarla doğrular ve RGB dizileri çıkarır."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @staticmethod
    def detect_format_by_magic(raw_bytes: bytes) -> str | None:
        """Görsel kapsayıcı formatını yalnızca baştaki sihirli baytlardan belirler."""
        for signature, fmt in _MAGIC_SIGNATURES:
            if raw_bytes.startswith(signature):
                return fmt
        if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
            return "WEBP"
        return None

    @staticmethod
    def _encode_preview_jpeg(rgb_image: Image.Image, max_side: int = 1280) -> bytes:
        """Supabase Storage yüklemesi için kompakt bir RGB JPEG bayt tamponu oluşturur."""
        copy = rgb_image.copy()
        copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        copy.save(buffer, format="JPEG", quality=85, optimize=True)
        return buffer.getvalue()

    def load(self, filename: str, raw_bytes: bytes) -> LoadedImage:
        """Boyut ve sihirli baytları doğrular, ilk kareyi çözümler (GIF güvenli) ve SHA-256 hesaplar."""
        if not raw_bytes:
            raise UnsupportedImageError("Boş dosya gönderildi.")

        if len(raw_bytes) > self._settings.max_upload_bytes:
            raise ImageTooLargeError(self._settings.max_upload_mb)

        detected_format = self.detect_format_by_magic(raw_bytes)
        if detected_format is None:
            raise UnsupportedImageError(
                "Geçersiz dosya imzası. Yalnızca JPEG, PNG, GIF ve WEBP görselleri desteklenir."
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.seek(0)
                # EXIF taraması için raw_bytes verisini koruyarak EXIF yönlendirmesini (örn. iPhone Orientation=6) normalleştir
                oriented = ImageOps.exif_transpose(img)
                rgb_image = oriented.convert("RGB")
                width, height = rgb_image.size
                rgb_array = np.asarray(rgb_image, dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise UnsupportedImageError("Görsel dosyası bozuk veya çözümlenemedi.") from exc

        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        preview_bytes = self._encode_preview_jpeg(rgb_image)

        return LoadedImage(
            filename=filename or f"upload.{detected_format.lower()}",
            file_format=detected_format,
            file_size_bytes=len(raw_bytes),
            width=width,
            height=height,
            sha256_hash=sha256_hex,
            raw_bytes=raw_bytes,
            rgb_array=rgb_array,
            pil_image=rgb_image,
            preview_jpeg_bytes=preview_bytes,
        )
