"""Kullanıcı Hikayesi 4: Derin EXIF, XMP, C2PA, PNG bloğu (tEXt/iTXt/zTXt) ve GIF yapay zeka etiketi tarayıcısı."""

from dataclasses import dataclass
import io
import re
import struct
import zlib

from PIL import ExifTags, Image

from backend.services.image_loader_service import LoadedImage

_AI_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("stable diffusion", "Stable Diffusion"),
    ("automatic1111", "Stable Diffusion (A1111)"),
    ("comfyui", "ComfyUI"),
    ("midjourney", "Midjourney"),
    ("dall-e", "DALL-E"),
    ("openai", "OpenAI Image"),
    ("adobe firefly", "Adobe Firefly"),
    ("generative fill", "Adobe Firefly"),
    ("trainedalgorithmicmedia", "C2PA / IPTC AI Media"),
    ("compositewithtrainedalgorithmicmedia", "C2PA / IPTC AI Composite"),
    ("novelai", "NovelAI"),
    ("invokeai", "InvokeAI"),
    ("flux", "Flux AI"),
    ("google imagen", "Google Imagen"),
    ("imagen 3", "Google Imagen"),
    ("gemini", "Google Gemini AI"),
    ("chatgpt", "OpenAI ChatGPT / DALL-E"),
    ("leonardo.ai", "Leonardo AI"),
)


@dataclass(frozen=True)
class AITagMatch:
    """Tek bir yapay zeka kaynaklı metadata bulgusu."""

    source_container: str
    tag_key: str
    tag_value: str
    matched_tool: str
    severity: str = "high"


@dataclass(frozen=True)
class MetadataAnalysisOutput:
    """Yapılandırılmış metadata ve yapay zeka etiketi tarama özeti."""

    has_exif: bool
    has_ai_tags: bool
    short_status: str
    camera_device: str
    software_traces: str
    ai_tag_summary: str
    original_capture_date: str | None
    tags: list[AITagMatch]
    raw_metadata: dict[str, str]


class MetadataScannerService:
    """JPEG/PNG/GIF/WEBP ikili yapılarını EXIF, XMP, C2PA ve yapay zeka üretici etiketleri için tarar."""

    @staticmethod
    def _match_ai_tool(text: str) -> str | None:
        lowered = text.lower()
        for keyword, tool_name in _AI_SIGNATURES:
            if keyword in lowered:
                return tool_name
        return None

    @staticmethod
    def _extract_exif(raw_bytes: bytes) -> dict[str, str]:
        exif_map: dict[str, str] = {}
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                exif = img.getexif()
                if not exif:
                    return exif_map
                for tag_id, value in exif.items():
                    tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                    text_val = str(value).strip()
                    if text_val:
                        exif_map[tag_name] = text_val[:400]
        except OSError:
            return exif_map
        return exif_map

    @staticmethod
    def _extract_png_text_chunks(raw_bytes: bytes) -> dict[str, str]:
        chunks: dict[str, str] = {}
        if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return chunks

        offset = 8
        total = len(raw_bytes)
        while offset + 8 <= total:
            length = struct.unpack(">I", raw_bytes[offset : offset + 4])[0]
            chunk_type = raw_bytes[offset + 4 : offset + 8]
            data_start = offset + 8
            data_end = data_start + length
            if data_end > total:
                break
            chunk_data = raw_bytes[data_start:data_end]
            offset = data_end + 4

            if chunk_type == b"tEXt" and b"\x00" in chunk_data:
                key, val = chunk_data.split(b"\x00", 1)
                chunks[key.decode("latin-1", errors="ignore")] = val.decode("utf-8", errors="ignore")[:500]
            elif chunk_type == b"zTXt" and b"\x00" in chunk_data:
                key, rest = chunk_data.split(b"\x00", 1)
                if len(rest) > 1:
                    try:
                        decoded = zlib.decompress(rest[1:]).decode("utf-8", errors="ignore")
                        chunks[key.decode("latin-1", errors="ignore")] = decoded[:500]
                    except zlib.error:
                        continue
            elif chunk_type == b"iTXt" and b"\x00" in chunk_data:
                key, rest = chunk_data.split(b"\x00", 1)
                chunks[key.decode("latin-1", errors="ignore")] = rest.decode("utf-8", errors="ignore")[:500]

        return chunks

    @staticmethod
    def _extract_gif_comments(raw_bytes: bytes) -> dict[str, str]:
        """GIF87a/GIF89a Comment (0x21 0xFE) ve Application (0x21 0xFF) uzantı bloklarını okur."""
        comments: dict[str, str] = {}
        if not (raw_bytes.startswith(b"GIF87a") or raw_bytes.startswith(b"GIF89a")):
            return comments

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                comment = img.info.get("comment")
                if isinstance(comment, bytes):
                    text = comment.decode("utf-8", errors="ignore").strip()
                    if text:
                        comments["comment"] = text[:500]
                elif isinstance(comment, str) and comment.strip():
                    comments["comment"] = comment.strip()[:500]
        except OSError:
            pass

        # Ham bayt akışında ek GIF Comment (0x21 0xFE) ve Application Extension (0x21 0xFF) bloklarını tara
        idx = 0
        total = len(raw_bytes)
        block_num = 0
        while idx < total - 3:
            if raw_bytes[idx] == 0x21 and raw_bytes[idx + 1] in (0xFE, 0xFF):
                ext_type = "comment" if raw_bytes[idx + 1] == 0xFE else "app_ext"
                pos = idx + 2
                parts: list[bytes] = []
                while pos < total:
                    sub_len = raw_bytes[pos]
                    pos += 1
                    if sub_len == 0 or pos + sub_len > total:
                        break
                    parts.append(raw_bytes[pos : pos + sub_len])
                    pos += sub_len
                raw_text = b" ".join(parts)
                cleaned = re.sub(rb"[^\x20-\x7e]+", b" ", raw_text).decode("ascii", errors="ignore").strip()
                if cleaned and cleaned.upper() not in {"NETSCAPE2.0", "ANIMEXTS1.0"}:
                    block_num += 1
                    comments[f"{ext_type}_{block_num}"] = cleaned[:500]
                idx = pos
            else:
                idx += 1

        return comments

    @staticmethod
    def _extract_xmp_and_c2pa(raw_bytes: bytes) -> list[tuple[str, str, str]]:
        findings: list[tuple[str, str, str]] = []
        xmp_match = re.search(rb"<x:xmpmeta[\s\S]*?</x:xmpmeta>", raw_bytes)
        if xmp_match:
            xmp_text = xmp_match.group(0).decode("utf-8", errors="ignore")
            findings.append(("XMP", "xmpmeta", xmp_text[:600]))

        c2pa_idx = raw_bytes.lower().find(b"c2pa")
        if c2pa_idx == -1:
            c2pa_idx = raw_bytes.find(b"jumb")
        if c2pa_idx != -1:
            # X.509 sertifikaları sıkça JSON bildirimlerinden önce geldiği için tam C2PA/JUMBF bölgesini (160 KB'a kadar) tara
            snippet_bytes = raw_bytes[max(0, c2pa_idx - 256) : c2pa_idx + 163840]
            printable = re.sub(rb"[^\x20-\x7e]+", b" ", snippet_bytes).decode("ascii", errors="ignore").strip()
            c2pa_text = printable if printable else "Content Credentials (C2PA) bloğu tespit edildi"
            findings.append(("C2PA", "c2pa_manifest", c2pa_text))

        return findings

    def scan(self, loaded: LoadedImage) -> MetadataAnalysisOutput:
        """Görsel kapsayıcılarını tarar ve normalleştirilmiş metadata ile yapay zeka etiket bulgularını döndürür."""
        exif_data = self._extract_exif(loaded.raw_bytes)
        png_chunks = self._extract_png_text_chunks(loaded.raw_bytes)
        gif_comments = self._extract_gif_comments(loaded.raw_bytes)
        xmp_entries = self._extract_xmp_and_c2pa(loaded.raw_bytes)

        matches: list[AITagMatch] = []
        raw_combined: dict[str, str] = {}

        for key, value in exif_data.items():
            raw_combined[f"EXIF:{key}"] = value
            tool = self._match_ai_tool(f"{key} {value}")
            if tool:
                matches.append(AITagMatch("EXIF", key, value[:240], tool, "high"))

        for key, value in png_chunks.items():
            raw_combined[f"PNG:{key}"] = value
            tool = self._match_ai_tool(f"{key} {value}")
            if tool or key.lower() in {"parameters", "prompt", "workflow"}:
                matches.append(
                    AITagMatch("PNG_CHUNK", key, value[:240], tool or "Stable Diffusion / ComfyUI", "high")
                )

        for key, value in gif_comments.items():
            raw_combined[f"GIF:{key}"] = value
            tool = self._match_ai_tool(f"{key} {value}")
            if tool:
                matches.append(AITagMatch("GIF_COMMENT", key, value[:240], tool, "high"))

        for container, key, value in xmp_entries:
            raw_combined[f"{container}:{key}"] = value[:240]
            tool = self._match_ai_tool(value)
            if tool:
                matches.append(AITagMatch(container, key, value[:240], tool, "high"))

        has_exif = len(exif_data) > 0
        has_ai_tags = len(matches) > 0

        make = exif_data.get("Make", "")
        model = exif_data.get("Model", "")
        camera = f"{make} {model}".strip() or f"Bilinmiyor ({loaded.file_format})"
        software = exif_data.get("Software") or (
            matches[0].matched_tool if has_ai_tags else "Bulunmadı (Düzenleme yazılımı müdahalesi yok)"
        )
        capture_date = exif_data.get("DateTimeOriginal") or exif_data.get("DateTime") or "Mevcut Değil"

        short_exif = "EXIF Var" if has_exif else "EXIF Yok"
        short_ai = "AI Manipülasyon İzi" if has_ai_tags else "AI İzi Yok"
        short_status = f"{short_exif} • {short_ai}"

        if has_ai_tags:
            tools_str = ", ".join(sorted({m.matched_tool for m in matches}))
            ai_summary = f"Tespit Edildi: {tools_str} etiket izleri bulundu."
        elif has_exif:
            ai_summary = "Tarandı, kamera EXIF verisi mevcut ve AI üretici imzası bulunmadı."
        else:
            ai_summary = "EXIF ve C2PA/XMP bilgisi bulunmadı (Belirsiz / Nötr — kaynak doğrulanamadı)."

        return MetadataAnalysisOutput(
            has_exif=has_exif,
            has_ai_tags=has_ai_tags,
            short_status=short_status,
            camera_device=camera,
            software_traces=software,
            ai_tag_summary=ai_summary,
            original_capture_date=capture_date,
            tags=matches,
            raw_metadata=raw_combined,
        )
