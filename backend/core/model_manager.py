"""RTX 3050 4 GB VRAM ve bulut CPU destekli iş parçacığı güvenli Singleton AIModelManager."""

from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
import threading
from typing import Any

from backend.core.config import Settings, get_settings


def _import_torch() -> Any | None:
    """PyTorch kuruluysa gecikmeli (lazy) olarak içe aktarır."""
    try:
        import torch

        return torch
    except ImportError:
        return None


class AIModelManager:
    """İstekler boyunca yapay zekâ modellerini bellekte tek kez tutan iş parçacığı güvenli Singleton."""

    _instance: "AIModelManager | None" = None
    _singleton_lock = threading.RLock()

    def __new__(cls, settings: Settings | None = None) -> "AIModelManager":
        with cls._singleton_lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._initialized = False
                cls._instance = instance
            return cls._instance

    def __init__(self, settings: Settings | None = None) -> None:
        with self._singleton_lock:
            if self._initialized:
                return
            self._settings: Settings = settings or get_settings()
            self._models: dict[str, Any] = {}
            self._load_lock = threading.RLock()
            self._inference_lock = threading.Lock()
            self._device: str = self._resolve_device()
            self._fp16_enabled: bool = self._device == "cuda" and self._settings.use_fp16
            self._configure_runtime()
            self._initialized = True

    @classmethod
    def get_instance(cls, settings: Settings | None = None) -> "AIModelManager":
        """Süreç genelindeki tekil (Singleton) örneği döndürür."""
        return cls(settings=settings)

    @classmethod
    def reset_for_testing(cls) -> None:
        """İzole birim testleri için Singleton durumunu sıfırlar."""
        with cls._singleton_lock:
            if cls._instance is not None:
                cls._instance.release_all()
            cls._instance = None

    def _resolve_device(self) -> str:
        if self._settings.lightweight_mode or self._settings.device_mode == "cpu":
            return "cpu"
        torch = _import_torch()
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _configure_runtime(self) -> None:
        torch = _import_torch()
        if torch is None:
            return
        if self._device == "cpu":
            torch.set_num_threads(self._settings.cpu_num_threads)
        else:
            torch.backends.cudnn.benchmark = False

    @property
    def device(self) -> str:
        """Etkin hesaplama aygıtı ('cuda' veya 'cpu')."""
        return self._device

    @property
    def fp16_enabled(self) -> bool:
        """CUDA FP16 otomatik hassasiyet (autocast) modunun etkin olup olmadığı."""
        return self._fp16_enabled

    @property
    def loaded_models(self) -> list[str]:
        """Şu anda bellekte yüklü olan modellerin sıralı kimlik listesi."""
        with self._load_lock:
            return sorted(self._models.keys())

    def get_or_load(self, key: str, loader: Callable[[], Any]) -> Any:
        """Modeli kilit altında bir kez yükler ve sonraki istekler için önbelleğe alır."""
        if key in self._models:
            return self._models[key]
        with self._load_lock:
            if key not in self._models:
                self._models[key] = loader()
            return self._models[key]

    @contextmanager
    def inference_context(self) -> Generator[None, None, None]:
        """Çıkarımı torch.inference_mode ve isteğe bağlı FP16 autocast ile sıraya koyar."""
        torch = _import_torch()
        with self._inference_lock:
            if torch is None:
                yield
                return
            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.float16)
                if self._fp16_enabled
                else nullcontext()
            )
            with torch.inference_mode(), autocast_ctx:
                yield

    def release_all(self) -> None:
        """Önbellekteki modelleri bellekten temizler ve uygunsa CUDA önbelleğini boşaltır."""
        with self._load_lock:
            self._models.clear()
        torch = _import_torch()
        if torch is not None and self._device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def telemetry(self) -> dict[str, Any]:
        """/api/health uç noktası için donanım ve VRAM kullanım metriklerini döndürür."""
        data: dict[str, Any] = {
            "active_device": self._device,
            "fp16_enabled": self._fp16_enabled,
            "lightweight_mode": self._settings.lightweight_mode,
            "gpu_name": None,
            "vram_total_mb": None,
            "vram_allocated_mb": None,
            "loaded_models": self.loaded_models,
        }
        torch = _import_torch()
        if torch is None or not torch.cuda.is_available():
            return data
        props = torch.cuda.get_device_properties(0)
        mb = 1024.0 * 1024.0
        data["gpu_name"] = props.name
        data["vram_total_mb"] = round(props.total_memory / mb, 1)
        data["vram_allocated_mb"] = round(torch.cuda.memory_allocated(0) / mb, 1)
        return data
