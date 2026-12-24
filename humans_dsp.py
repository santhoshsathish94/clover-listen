#!/usr/bin/env python3
"""
H1: 0B Deterministic Human Voice Prosody DSP (Pitch F0, Energy, Rhythm Bursts).

Pure numpy — 0 ms GPU, zero neural guessing, zero mind-reading.
Reports measured acoustic properties only:
  - F0 pitch contour (65-500 Hz via normalized frame autocorrelation)
  - Voiced ratio & 10th-90th percentile pitch range in semitones
  - Frame energy RMS & dynamic range (p95 - p10)
  - Acoustic onset burst count & burst rate (per second)
"""

from __future__ import annotations

import numpy as np


def extract_human_prosody(
    wav: np.ndarray,
    sr: int = 16000,
    *,
    fmin_hz: float = 65.0,
    fmax_hz: float = 500.0,
    corr_thresh: float = 0.48,
    contour_points: int = 28,
) -> dict:
    """Extract honest 0B pitch, energy, and rhythm descriptors from mono PCM float32."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1 if x.shape[1] <= 8 else 0)
    elif x.ndim > 2:
        x = x.reshape(-1)
    x = x.squeeze()
    dur_s = float(x.size) / max(1, sr)
    if x.size < max(512, sr // 10) or not np.all(np.isfinite(x)):
        return {
            "enabled": True,
            "duration_s": round(dur_s, 2),
            "voiced_ratio": 0.0,
            "f0_median_hz": None,
            "f0_p10_hz": None,
            "f0_p90_hz": None,
            "f0_range_st": 0.0,
            "pitch_band": "Quiet / unvoiced",
            "rms_db": -90.0,
            "dynamic_range_db": 0.0,
            "crest_db": 0.0,
            "dynamics_label": "Quiet",
            "burst_count": 0,
            "burst_rate_hz": 0.0,
            "active_ratio": 0.0,
            "contour_hz": [],
        }

    # Remove DC offset
    x = x - float(np.mean(x))
    overall_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_db = 20.0 * float(np.log10(overall_rms + 1e-12))
    peak_abs = float(np.max(np.abs(x)) + 1e-12)
    crest_db = 20.0 * float(np.log10(peak_abs / (overall_rms + 1e-12)))

    # 45 ms frame, 15 ms hop + Boersma (1993) Hann-window autocorrelation normalization
    # so low male voices (65-100 Hz) remain fully reachable without attenuation bias.
    frame_len = max(512, int(sr * 0.045))
    hop_len = max(128, int(sr * 0.015))
    lag_min = max(2, int(sr / fmax_hz))
    lag_max = min(frame_len - 3, int(sr / fmin_hz))
    n_frames = 1 + max(0, x.size - frame_len) // hop_len

    frame_rms = np.empty(n_frames, dtype=np.float32)
    f0_raw = np.full(n_frames, np.nan, dtype=np.float32)
    win = np.hanning(frame_len).astype(np.float32)
    nfft = 1 << int(np.ceil(np.log2(frame_len * 2)))
    win_spec = np.fft.rfft(win, n=nfft)
    win_ac = np.fft.irfft(win_spec * np.conj(win_spec), n=nfft)[: lag_max + 2]
    win_ac_norm = np.maximum(win_ac / max(float(win_ac[0]), 1e-12), 1e-4)
    # Energy gate adapts relative to clip peak, bounded above noise floor
    clip_floor_rms = max(0.008, overall_rms * 0.25)

    for i in range(n_frames):
        seg = x[i * hop_len : i * hop_len + frame_len]
        if seg.size < frame_len:
            seg = np.pad(seg, (0, frame_len - seg.size))
        r = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        frame_rms[i] = r
        if r < clip_floor_rms or lag_max <= lag_min:
            continue

        xw = seg * win
        spec = np.fft.rfft(xw, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: lag_max + 2]
        e0 = float(ac[0])
        if e0 <= 1e-12:
            continue
        ac_norm = (ac / e0) / win_ac_norm
        # Clamp numerical overshoot near tail lags before peak picking
        ac_norm = np.clip(ac_norm, -1.0, 1.0)
        # Pick FIRST strong peak above corr_thresh (reduces octave-halving errors)
        region = ac_norm[lag_min : lag_max + 1]
        best_lag = -1
        best_val = 0.0
        for k in range(1, region.size - 1):
            v = float(region[k])
            if v >= corr_thresh and v >= region[k - 1] and v >= region[k + 1]:
                best_lag = lag_min + k
                best_val = v
                break
        if best_lag < 0:
            pk = int(np.argmax(region))
            if float(region[pk]) >= corr_thresh:
                best_lag = lag_min + pk
                best_val = float(region[pk])
        if 0 < best_lag < ac_norm.size - 1 and best_val >= corr_thresh:
            # Parabolic interpolation around best_lag for sub-sample Hz precision
            denom = float(ac_norm[best_lag - 1] - 2.0 * ac_norm[best_lag] + ac_norm[best_lag + 1])
            delta = 0.0
            if abs(denom) > 1e-6:
                delta = 0.5 * float(ac_norm[best_lag - 1] - ac_norm[best_lag + 1]) / denom
                delta = max(-0.5, min(0.5, delta))
            hz = float(sr) / (best_lag + delta)
            if fmin_hz <= hz <= fmax_hz:
                f0_raw[i] = hz

    # Median-smooth isolated single-frame spikes
    f0_smooth = f0_raw.copy()
    for i in range(1, n_frames - 1):
        if np.isfinite(f0_raw[i]):
            nbrs = [v for v in (f0_raw[i - 1], f0_raw[i], f0_raw[i + 1]) if np.isfinite(v)]
            if len(nbrs) >= 2:
                f0_smooth[i] = float(np.median(nbrs))
            else:
                f0_smooth[i] = np.nan

    voiced = f0_smooth[np.isfinite(f0_smooth)]
    voiced_ratio = float(voiced.size) / max(1, n_frames)

    if voiced.size >= 3 and voiced_ratio >= 0.20:
        f0_med = float(np.median(voiced))
        f0_p10 = float(np.percentile(voiced, 10))
        f0_p90 = float(np.percentile(voiced, 90))
        f0_range_st = float(12.0 * np.log2(max(f0_p90, 1.0) / max(f0_p10, 1.0)))
        if f0_med < 140.0:
            pitch_band = "Low (<140 Hz)"
        elif f0_med <= 240.0:
            pitch_band = "Mid (140–240 Hz)"
        else:
            pitch_band = "High (>240 Hz)"
    elif voiced.size >= 3:
        f0_med = float(np.median(voiced))
        f0_p10 = float(np.percentile(voiced, 10))
        f0_p90 = float(np.percentile(voiced, 90))
        f0_range_st = float(12.0 * np.log2(max(f0_p90, 1.0) / max(f0_p10, 1.0)))
        pitch_band = "Mostly unvoiced"
    else:
        f0_med = f0_p10 = f0_p90 = None
        f0_range_st = 0.0
        pitch_band = "Quiet / unvoiced"

    # Dynamic range over active frames (avoids dead silence skewing result)
    frame_db = 20.0 * np.log10(frame_rms + 1e-12)
    act_mask = frame_rms >= max(0.008, float(np.max(frame_rms)) * 0.12)
    active_ratio = float(np.sum(act_mask)) / max(1, n_frames)
    if int(np.sum(act_mask)) >= 3:
        act_db = frame_db[act_mask]
        dyn_db = float(np.percentile(act_db, 95) - np.percentile(act_db, 10))
    else:
        dyn_db = 0.0

    if rms_db < -42.0 or active_ratio < 0.03:
        dyn_label = "Quiet"
    elif dyn_db < 8.0:
        dyn_label = "Steady"
    elif dyn_db < 16.0:
        dyn_label = "Moderate variation"
    else:
        dyn_label = "Wide / expressive"

    # Syllable-like energy onset bursts with >= 90 ms minimum spacing
    min_gap = max(2, int(0.090 / (hop_len / sr)))
    burst_count = 0
    last_on = -min_gap
    above = act_mask.astype(np.int8)
    if n_frames > 0 and above[0] == 1:
        burst_count = 1
        last_on = 0
    for i in range(1, n_frames):
        if above[i] == 1 and above[i - 1] == 0 and (i - last_on) >= min_gap:
            burst_count += 1
            last_on = i
    active_s = max(0.25, active_ratio * dur_s)
    burst_rate_hz = float(burst_count) / active_s if active_ratio >= 0.05 else 0.0

    # Downsample F0 contour for compact SVG sparkline (None = unvoiced gap)
    contour: list[float | None] = []
    if n_frames > 0 and contour_points > 0:
        step = n_frames / float(contour_points)
        for b in range(contour_points):
            lo = int(round(b * step))
            hi = max(lo + 1, min(n_frames, int(round((b + 1) * step))))
            seg_f0 = f0_smooth[lo:hi]
            v = seg_f0[np.isfinite(seg_f0)]
            contour.append(round(float(np.median(v)), 1) if v.size else None)

    return {
        "enabled": True,
        "duration_s": round(dur_s, 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "f0_median_hz": round(f0_med, 1) if f0_med is not None else None,
        "f0_p10_hz": round(f0_p10, 1) if f0_p10 is not None else None,
        "f0_p90_hz": round(f0_p90, 1) if f0_p90 is not None else None,
        "f0_range_st": round(f0_range_st, 1),
        "pitch_band": pitch_band,
        "rms_db": round(rms_db, 1),
        "dynamic_range_db": round(dyn_db, 1),
        "crest_db": round(crest_db, 1),
        "dynamics_label": dyn_label,
        "burst_count": burst_count,
        "burst_rate_hz": round(burst_rate_hz, 2),
        "active_ratio": round(active_ratio, 3),
        "contour_hz": contour,
    }
