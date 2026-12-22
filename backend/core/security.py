"""Parola özetleme (PBKDF2-SHA256) ve imzalı JWT oturum belirteci yardımcıları."""

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import secrets

from backend.core.config import get_settings
from backend.core.exceptions import AuthenticationError

_PBKDF2_ITERATIONS = 310_000


def hash_password(plain_password: str) -> str:
    """Düz metin parolayı tuzlanmış PBKDF2-HMAC-SHA256 ile özetler."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        plain_password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Düz metin parolayı saklanan PBKDF2-SHA256 özetiyle sabit zamanda doğrular."""
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    iterations = int(parts[1])
    salt = parts[2]
    expected = parts[3]
    computed = hashlib.pbkdf2_hmac(
        "sha256",
        plain_password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    ).hex()
    return hmac.compare_digest(computed, expected)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def create_access_token(user_id: str, email: str) -> str:
    """Harici ikili bağımlılık olmadan HS256 imzalı bir JWT erişim belirteci oluşturur."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=settings.jwt_expire_minutes)

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(
        settings.jwt_secret_key.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


def decode_access_token(token: str) -> dict[str, str | int]:
    """HS256 JWT imzasını ve geçerlilik süresini doğrular, yükünü (payload) döndürür."""
    settings = get_settings()
    segments = token.split(".")
    if len(segments) != 3:
        raise AuthenticationError("Geçersiz oturum belirteci.")

    header_b64, payload_b64, sig_b64 = segments
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(
        settings.jwt_secret_key.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()

    try:
        provided_sig = _b64url_decode(sig_b64)
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise AuthenticationError("Oturum belirteci çözümlenemedi.") from exc

    if not hmac.compare_digest(expected_sig, provided_sig):
        raise AuthenticationError("Oturum imzası doğrulanamadı.")

    now_ts = int(datetime.now(timezone.utc).timestamp())
    if int(payload.get("exp", 0)) < now_ts:
        raise AuthenticationError("Oturum süresi doldu; lütfen yeniden giriş yapın.")

    return payload
