#!/usr/bin/env python3
"""0B unit tests for H1 human voice prosody DSP."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from humans_dsp import extract_human_prosody


def _tone(hz: float, dur_s: float = 1.0, sr: int = 16000, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
    # Include 2nd/3rd harmonics to resemble human voice glottal waveform
    y = 0.6 * np.sin(2 * np.pi * hz * t) + 0.25 * np.sin(4 * np.pi * hz * t) + 0.15 * np.sin(6 * np.pi * hz * t)
    return (amp * y).astype(np.float32)


class TestHumansDSP(unittest.TestCase):
    def test_low_male_pitch_90_vs_265_hz(self):
        bass = extract_human_prosody(_tone(90.0), 16000)
        lo = extract_human_prosody(_tone(110.0), 16000)
        hi = extract_human_prosody(_tone(265.0), 16000)
        self.assertIsNotNone(bass["f0_median_hz"])
        self.assertAlmostEqual(bass["f0_median_hz"], 90.0, delta=3.0)
        self.assertEqual(bass["pitch_band"], "Low (<140 Hz)")
        self.assertGreater(bass["voiced_ratio"], 0.85)
        self.assertIsNotNone(lo["f0_median_hz"])
        self.assertAlmostEqual(lo["f0_median_hz"], 110.0, delta=3.0)
        self.assertEqual(lo["pitch_band"], "Low (<140 Hz)")
        self.assertAlmostEqual(hi["f0_median_hz"], 265.0, delta=4.0)
        self.assertEqual(hi["pitch_band"], "High (>240 Hz)")
        self.assertGreater(lo["voiced_ratio"], 0.85)

    def test_sub_65_hz_no_index_error_and_stereo(self):
        stereo = np.stack([_tone(55.0, 0.5), _tone(55.0, 0.5)], axis=1)
        r = extract_human_prosody(stereo, 16000)
        self.assertIn("pitch_band", r)

    def test_frame0_burst_not_double_counted(self):
        sr = 16000
        # Active at t=0, brief 20ms dip (< 90ms), then active again -> must count as 1 burst
        y = np.concatenate([_tone(180.0, 0.05, sr), np.zeros(int(0.02 * sr), dtype=np.float32), _tone(180.0, 0.25, sr)])
        r = extract_human_prosody(y, sr)
        self.assertEqual(r["burst_count"], 1)

    def test_silence_and_white_noise_unvoiced(self):
        s = extract_human_prosody(np.zeros(16000, dtype=np.float32), 16000)
        self.assertIsNone(s["f0_median_hz"])
        self.assertEqual(s["dynamics_label"], "Quiet")

        rng = np.random.default_rng(7)
        wn = (0.15 * rng.standard_normal(16000)).astype(np.float32)
        n = extract_human_prosody(wn, 16000)
        self.assertLess(n["voiced_ratio"], 0.1)

    def test_burst_count_and_pitch_sweep_range(self):
        sr = 16000
        parts = [_tone(150.0, 0.25, sr), np.zeros(int(0.15 * sr), dtype=np.float32),
                 _tone(300.0, 0.25, sr), np.zeros(int(0.15 * sr), dtype=np.float32),
                 _tone(200.0, 0.25, sr)]
        y = np.concatenate(parts)
        r = extract_human_prosody(y, sr)
        self.assertEqual(r["burst_count"], 3)
        self.assertGreater(r["f0_range_st"], 8.0)  # ~1 octave sweep (150->300 Hz = 12 st)
        self.assertEqual(len(r["contour_hz"]), 28)

    def test_nan_rejected_cleanly(self):
        y = np.zeros(4000, dtype=np.float32)
        y[100] = np.nan
        r = extract_human_prosody(y, 16000)
        self.assertIsNone(r["f0_median_hz"])
        self.assertEqual(r["burst_count"], 0)


if __name__ == "__main__":
    unittest.main()
