"""Alan (domain) istisnaları ve standartlaştırılmış FastAPI JSON hata işleyicileri."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse


class AppError(Exception):
    """Temel yapılandırılmış alan (domain) istisnası."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "APPLICATION_ERROR",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class AuthenticationError(AppError):
    """Geçersiz kimlik bilgileri veya süresi dolmuş/eksik belirteç durumunda fırlatılır."""

    def __init__(self, message: str = "Kimlik doğrulama başarısız.") -> None:
        super().__init__(message, status.HTTP_401_UNAUTHORIZED, "AUTHENTICATION_ERROR")


class ConflictError(AppError):
    """Yinelenen kaynaklarda (ör. zaten kayıtlı e-posta) fırlatılır."""

    def __init__(self, message: str = "Bu kayıt zaten mevcut.") -> None:
        super().__init__(message, status.HTTP_409_CONFLICT, "CONFLICT_ERROR")


class NotFoundError(AppError):
    """İstenen kayıt bulunamadığında fırlatılır."""

    def __init__(self, message: str = "İstenen kayıt bulunamadı.") -> None:
        super().__init__(message, status.HTTP_404_NOT_FOUND, "NOT_FOUND")


class UnsupportedImageError(AppError):
    """Yüklenen dosya baytları veya biçimi geçersiz olduğunda fırlatılır."""

    def __init__(self, message: str = "Desteklenmeyen veya bozuk görsel formatı.") -> None:
        super().__init__(message, status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "UNSUPPORTED_IMAGE")


class ImageTooLargeError(AppError):
    """Yüklenen görsel yapılandırılmış MB sınırını aştığında fırlatılır."""

    def __init__(self, max_mb: int) -> None:
        super().__init__(
            f"Dosya boyutu {max_mb} MB sınırını aşıyor.",
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "IMAGE_TOO_LARGE",
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Genel alan (domain) hata işleyicilerini FastAPI uygulamasına bağlar."""

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": exc.error_code, "detail": exc.message},
        )
