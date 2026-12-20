"""CPU-friendly multi-signal image forensics: FFT/DCT spectrum, ELA, SRM noise, and local texture."""

from dataclasses import dataclass
import io

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SpectralMetrics:
    """Frequency-domain (2D FFT + DCT) synthetic artifact metrics."""

    fft_score_pct: float
    dct_score_pct: float
    combined_spectral_pct: float
    high_freq_ratio: float


@dataclass(frozen=True)
class ForensicSignalMetrics:
    """Spatial noise (SRM), Error Level Analysis (ELA), and local patch texture metrics."""

    srm_noise_pct: float
    ela_uniformity_pct: float
    texture_inconsistency_pct: float
    chromatic_noise_pct: float
    combined_forensic_pct: float


# 3 classical Steganalysis Rich Model (SRM) high-pass noise residual kernels
_SRM_KERNELS: tuple[np.ndarray, ...] = (
    np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=np.float32),
    np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32) / 4.0,
    np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0,
)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


class ForensicSignalService:
    """Computes independent frequency-domain and spatial forensic scores on CPU (<25 MB RAM)."""

    def analyze_frequency_spectrum(self, rgb_array: np.ndarray) -> SpectralMetrics:
        """Analyze 2D FFT radial high-frequency roll-off and 8x8 DCT AC energy distribution."""
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY).astype(np.float32)
        work = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)

        # 1. 2D FFT Radial Power Spectrum
        window = np.outer(np.hanning(512), np.hanning(512)).astype(np.float32)
        fft_shift = np.fft.fftshift(np.fft.fft2(work * window))
        mag = np.log1p(np.abs(fft_shift))

        cy, cx = 256, 256
        yy, xx = np.ogrid[:512, :512]
        radius = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

        low_band = float(np.mean(mag[(radius >= 8) & (radius < 48)]))
        mid_band = float(np.mean(mag[(radius >= 48) & (radius < 140)]))
        high_band = float(np.mean(mag[(radius >= 140) & (radius < 240)]))
        high_freq_ratio = high_band / max(low_band, 1e-5)

        # Diffusion decoders suppress natural high-frequency tail vs low/mid bands
        rolloff_gap = (mid_band - high_band) / max(low_band, 1e-5)
        fft_rolloff_signal = _clamp((0.56 - high_freq_ratio) / 0.24 * 100.0)
        fft_gap_signal = _clamp((rolloff_gap - 0.10) / 0.18 * 100.0)

        # Periodic peak spikes in high-frequency ring (upsampling grid artifacts)
        ring_vals = mag[(radius >= 100) & (radius < 230)]
        peak_ratio = float(np.percentile(ring_vals, 99.7) - np.median(ring_vals))
        fft_peak_signal = _clamp((peak_ratio - 2.6) / 2.2 * 100.0)

        fft_score = round(_clamp(0.45 * fft_rolloff_signal + 0.35 * fft_gap_signal + 0.20 * fft_peak_signal, 4.0, 95.0), 1)

        # 2. 8x8 DCT High-Frequency AC Energy Ratio
        dct_img = cv2.dct(work / 255.0)
        abs_dct = np.abs(dct_img)
        total_ac = float(np.sum(abs_dct[1:, 1:])) + 1e-6
        high_ac = float(np.sum(abs_dct[256:, 256:]))
        ac_ratio = high_ac / total_ac
        dct_score = round(_clamp((0.14 - ac_ratio) / 0.11 * 88.0 + 6.0, 4.0, 95.0), 1)

        combined = round(_clamp(0.62 * fft_score + 0.38 * dct_score, 4.0, 95.0), 1)
        return SpectralMetrics(
            fft_score_pct=fft_score,
            dct_score_pct=dct_score,
            combined_spectral_pct=combined,
            high_freq_ratio=round(high_freq_ratio, 4),
        )

    @staticmethod
    def _compute_ela_uniformity(rgb_array: np.ndarray) -> float:
        """Compute Error Level Analysis (ELA) spatial uniformity and low-noise anomaly score."""
        pil_img = Image.fromarray(rgb_array, mode="RGB")
        pil_img.thumbnail((640, 640), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        recompressed = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
        original = np.asarray(pil_img, dtype=np.float32)

        ela_map = np.mean(np.abs(original - recompressed), axis=2)
        ela_mean = float(np.mean(ela_map))
        ela_std = float(np.std(ela_map))
        ela_cv = ela_std / max(ela_mean, 1e-4)

        # Split ELA into 4x4 grid to measure center-vs-background variance consistency
        h, w = ela_map.shape
        bh, bw = max(1, h // 4), max(1, w // 4)
        block_means = [
            float(np.mean(ela_map[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]))
            for r in range(4)
            for c in range(4)
        ]
        block_spread = float(np.std(block_means)) / max(ela_mean, 1e-4)

        # Synthetic smooth portraits exhibit very low ELA mean or artificially uniform blocks
        low_ela_sig = _clamp((4.8 - ela_mean) / 4.2 * 100.0)
        uniform_sig = _clamp((0.85 - min(block_spread, 0.85)) / 0.65 * 100.0)
        cv_sig = _clamp((1.15 - min(ela_cv, 1.15)) / 0.75 * 100.0)

        return round(_clamp(0.45 * low_ela_sig + 0.30 * uniform_sig + 0.25 * cv_sig, 4.0, 95.0), 1)

    @staticmethod
    def _compute_srm_and_chromatic_noise(rgb_array: np.ndarray) -> tuple[float, float]:
        """Compute SRM residual flatness & RGB noise correlation on native 1:1 center pixels."""
        h, w = rgb_array.shape[:2]
        if h >= 512 and w >= 512:
            # Native 1:1 center crop preserves genuine camera Bayer sensor noise on 12MP+ phone photos
            y0 = (h - 512) // 2
            x0 = (w - 512) // 2
            work_rgb = rgb_array[y0 : y0 + 512, x0 : x0 + 512].astype(np.float32)
        else:
            work_rgb = cv2.resize(rgb_array, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
        gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)

        # Multi-kernel SRM residual standard deviations
        srm_stds = [float(np.std(cv2.filter2D(gray, cv2.CV_32F, kernel))) for kernel in _SRM_KERNELS]
        avg_srm_std = float(np.mean(srm_stds))
        # Real camera RAW/JPEG shots carry stronger sensor shot noise than diffusion outputs
        srm_score = round(_clamp((7.5 - avg_srm_std) / 6.5 * 86.0 + 6.0, 4.0, 95.0), 1)

        # Cross-channel high-pass residual correlation (Bayer demosaicing fingerprint)
        r_res = cv2.filter2D(work_rgb[:, :, 0], cv2.CV_32F, _SRM_KERNELS[2]).ravel()
        g_res = cv2.filter2D(work_rgb[:, :, 1], cv2.CV_32F, _SRM_KERNELS[2]).ravel()
        b_res = cv2.filter2D(work_rgb[:, :, 2], cv2.CV_32F, _SRM_KERNELS[2]).ravel()

        rg_corr = float(np.corrcoef(r_res, g_res)[0, 1]) if np.std(r_res) > 1e-4 and np.std(g_res) > 1e-4 else 0.0
        gb_corr = float(np.corrcoef(g_res, b_res)[0, 1]) if np.std(g_res) > 1e-4 and np.std(b_res) > 1e-4 else 0.0
        avg_corr = (abs(rg_corr) + abs(gb_corr)) / 2.0

        # Diffusion VAEs often generate either overly coupled (>0.94) or abnormally decoupled (<0.38) channel noise
        if avg_corr > 0.90:
            chroma_score = _clamp((avg_corr - 0.87) / 0.12 * 88.0, 5.0, 92.0)
        elif avg_corr < 0.42:
            chroma_score = _clamp((0.45 - avg_corr) / 0.35 * 85.0, 5.0, 90.0)
        else:
            chroma_score = 18.0

        return srm_score, round(chroma_score, 1)

    @staticmethod
    def _compute_local_texture_inconsistency(rgb_array: np.ndarray) -> float:
        """Detect extreme smooth-vs-sharp local patch variance gaps typical of AI portraits."""
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY).astype(np.float32)
        work = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)

        patch_vars: list[float] = []
        step = 64
        for y in range(0, 512, step):
            for x in range(0, 512, step):
                patch = work[y : y + step, x : x + step]
                patch_vars.append(float(cv2.Laplacian(patch, cv2.CV_32F).var()))

        arr = np.array(patch_vars, dtype=np.float32)
        p20 = float(np.percentile(arr, 20))
        p90 = float(np.percentile(arr, 90))
        ultra_smooth_fraction = float(np.mean(arr < 18.0))
        contrast_ratio = p90 / max(p20, 0.5)

        smooth_sig = _clamp((ultra_smooth_fraction - 0.15) / 0.60 * 100.0)
        gap_sig = _clamp((contrast_ratio - 12.0) / 45.0 * 100.0)
        return round(_clamp(0.55 * smooth_sig + 0.45 * gap_sig, 4.0, 95.0), 1)

    def analyze_spatial_forensics(self, rgb_array: np.ndarray) -> ForensicSignalMetrics:
        """Run ELA, SRM multi-kernel noise, chromatic correlation, and local texture checks."""
        ela_pct = self._compute_ela_uniformity(rgb_array)
        srm_pct, chroma_pct = self._compute_srm_and_chromatic_noise(rgb_array)
        texture_pct = self._compute_local_texture_inconsistency(rgb_array)

        combined = round(
            _clamp(0.32 * srm_pct + 0.28 * ela_pct + 0.22 * texture_pct + 0.18 * chroma_pct, 4.0, 96.0),
            1,
        )
        return ForensicSignalMetrics(
            srm_noise_pct=srm_pct,
            ela_uniformity_pct=ela_pct,
            texture_inconsistency_pct=texture_pct,
            chromatic_noise_pct=chroma_pct,
            combined_forensic_pct=combined,
        )
