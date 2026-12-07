from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import periodogram, welch

from data.utils import load_npz
from sleep2stat.analyzers.base import BaseAnalyzer
from sleep2stat.analyzers.yasa import _epoch_base_frame
from sleep2stat.config import ChannelSpec
from sleep2stat.core.artifacts import AnalyzerResult
from sleep2stat.core.context import Sleep2statContext
from sleep2stat.io.records import SleepRecord
from sleep2stat.registry import register_analyzer

# Zero padding only refines the location of the respiration peak.
_RESP_FFT_BINS = 4096
# 1996 HRV Task Force frequency bands (Circulation 93:1043–1065, PMID 8598068).
_LF_BAND_HZ = (0.04, 0.15)
_HF_BAND_HZ = (0.15, 0.40)


@register_analyzer("ibi_resp_features")
class IbiRespFeaturesAnalyzer(BaseAnalyzer):
    """Compute heart-rate, HRV and respiration features from interval and respiration series.

    HRV features from the 4 Hz resampled interval series approximate beat-to-beat HRV.
    """

    def run(
        self,
        records: list[SleepRecord],
        context: Sleep2statContext,
        prior_results: list[AnalyzerResult] | None = None,
    ) -> list[AnalyzerResult]:
        channels = context.config.signals.channels
        specs = {channels[name].kind.lower(): channels[name] for name in self.config.input_channels}
        return [self._analyze_record(record, specs["ibi"], specs["resp"]) for record in records]

    def _analyze_record(self, record: SleepRecord, ibi_spec: ChannelSpec, resp_spec: ChannelSpec) -> AnalyzerResult:
        with load_npz(str(record.path)) as npz:
            ibi = np.asarray(npz[ibi_spec.source], dtype=np.float64).reshape(-1) * ibi_spec.scale
            resp = np.asarray(npz[resp_spec.source], dtype=np.float64).reshape(-1) * resp_spec.scale

        ibi_step = int(record.token_sec * ibi_spec.sfreq)
        resp_step = int(record.token_sec * resp_spec.sfreq)
        n_segments = max(ibi.size // ibi_step, resp.size // resp_step)
        ibi_size = n_segments * ibi_step
        resp_size = n_segments * resp_step
        ibi = np.pad(ibi[:ibi_size], (0, max(0, ibi_size - ibi.size)), constant_values=np.nan).reshape(-1, ibi_step)
        resp = np.pad(resp[:resp_size], (0, max(0, resp_size - resp.size)), constant_values=np.nan).reshape(
            -1, resp_step
        )

        artifact = self.config.artifact
        min_fraction = artifact["min_valid_fraction"]
        ibi_valid = np.isfinite(ibi) & (ibi >= artifact["ibi_valid_min_sec"]) & (ibi <= artifact["ibi_valid_max_sec"])
        resp_valid = np.isfinite(resp)
        ibi_valid_ratio = ibi_valid.mean(axis=1)
        resp_valid_ratio = resp_valid.mean(axis=1)

        hr = np.full(n_segments, np.nan)
        ibi_sd = np.full(n_segments, np.nan)
        for idx in np.flatnonzero(ibi_valid_ratio >= min_fraction):
            valid_ibi = ibi[idx, ibi_valid[idx]]
            hr[idx] = 60 / valid_ibi.mean()
            ibi_sd[idx] = valid_ibi.std()

        rr = np.full(n_segments, np.nan)
        rr_band_hz = (artifact["rr_valid_min_bpm"] / 60, artifact["rr_valid_max_bpm"] / 60)
        for idx in np.flatnonzero(resp_valid_ratio >= min_fraction):
            rr[idx] = _respiration_rate(resp[idx], resp_valid[idx], resp_spec.sfreq, rr_band_hz)

        epoch = _epoch_base_frame(record, n_segments)
        prefix = f"{self.config.name}_"
        epoch[f"{prefix}ibi_valid_ratio"] = ibi_valid_ratio
        epoch[f"{prefix}resp_valid_ratio"] = resp_valid_ratio
        epoch[f"{prefix}hr_bpm"] = hr
        epoch[f"{prefix}ibi_sd_sec"] = ibi_sd
        epoch[f"{prefix}rr_bpm"] = rr

        valid_hr = hr[~np.isnan(hr)]
        valid_rr = rr[~np.isnan(rr)]
        postprocess = self.config.postprocess
        rolling_segments = int(postprocess["hr_rolling_window_sec"] // record.token_sec)
        hrv_segments = int(postprocess["hrv_window_sec"] // record.token_sec)
        welch_samples = int(postprocess["welch_segment_sec"] * ibi_spec.sfreq)
        night = {
            "n_segments": n_segments,
            "ibi_valid_hours": valid_hr.size * record.token_sec / 3600,
            "ibi_coverage_ratio": valid_hr.size / n_segments if n_segments else 0.0,
            "resp_valid_hours": valid_rr.size * record.token_sec / 3600,
            "resp_coverage_ratio": valid_rr.size / n_segments if n_segments else 0.0,
            "hr_mean_bpm": float(valid_hr.mean()) if valid_hr.size else np.nan,
            "hr_median_bpm": float(np.median(valid_hr)) if valid_hr.size else np.nan,
            "hr_p10_bpm": float(np.percentile(valid_hr, 10)) if valid_hr.size else np.nan,
            "hr_min_rolling_mean_bpm": epoch[f"{prefix}hr_bpm"].rolling(rolling_segments).mean().min(),
            **_hrv_features(ibi, ibi_valid, hrv_segments, welch_samples, ibi_spec.sfreq, min_fraction),
            "rr_mean_bpm": float(valid_rr.mean()) if valid_rr.size else np.nan,
            "rr_cv_ratio": float(valid_rr.std() / valid_rr.mean()) if valid_rr.size else np.nan,
        }
        return AnalyzerResult(
            self.config.name, record.record_id, epoch=epoch, night={prefix + k: v for k, v in night.items()}
        )


def _interpolate_invalid(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    indices = np.flatnonzero(valid)
    return np.interp(np.arange(values.size), indices, values[indices])


def _respiration_rate(values: np.ndarray, valid: np.ndarray, sfreq: float, band_hz: tuple[float, float]) -> float:
    if np.ptp(values[valid]) == 0:
        return np.nan
    freq, power = periodogram(
        _interpolate_invalid(values, valid),
        fs=sfreq,
        window="hann",
        nfft=max(values.size, _RESP_FFT_BINS),
        detrend="constant",
    )
    in_band = (freq >= band_hz[0]) & (freq <= band_hz[1])
    return float(60 * freq[in_band][np.argmax(power[in_band])]) if in_band.any() else np.nan


def _band_power(freq: np.ndarray, power: np.ndarray, band_hz: tuple[float, float]) -> float:
    lower, upper = band_hz
    upper = min(upper, freq[-1])
    if upper <= lower:
        return 0.0
    inside = (freq > lower) & (freq < upper)
    band_freq = np.r_[lower, freq[inside], upper]
    return float(trapezoid(np.interp(band_freq, freq, power), band_freq))


def _hrv_features(
    ibi: np.ndarray, valid: np.ndarray, window_segments: int, welch_samples: int, sfreq: float, min_fraction: float
) -> dict[str, int | float]:
    windows = []
    for start in range(0, len(ibi) - window_segments + 1, window_segments):
        values = ibi[start : start + window_segments].ravel()
        mask = valid[start : start + window_segments].ravel()
        if mask.mean() < min_fraction:
            continue
        freq, power = welch(
            _interpolate_invalid(values, mask), fs=sfreq, window="hann", nperseg=welch_samples, detrend="constant"
        )
        windows.append(
            (values[mask].std(), _band_power(freq, power, _LF_BAND_HZ), _band_power(freq, power, _HF_BAND_HZ))
        )

    sdnn, lf, hf = np.mean(windows, axis=0).tolist() if windows else (np.nan, np.nan, np.nan)
    return {
        "hrv_window_count": len(windows),
        "sdnn_index_sec": sdnn,
        "lf_power_sec2": lf,
        "hf_power_sec2": hf,
        "lf_hf_ratio": lf / hf if hf > 0 else np.nan,
    }
