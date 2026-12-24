#!/usr/bin/env python3
"""0B unit tests for DEMO_CLIPS allowlist, /api/demo_clips, and /api/demo_audio/{demo_id}."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

import squirrel_live_app as sla

SAFE_ID_RE = re.compile(r"^[a-z0-9_]{1,32}$")
VALID_SUBDIRS = {"test_clips", "e2e_clips"}
VALID_FOCUSES = {"animals", "babies", "humans"}


def _minimal_wav_bytes() -> bytes:
    """Return a valid 44-byte RIFF/WAVE header with 4 zero PCM16 samples."""
    import struct

    data = b"\x00\x00" * 4
    riff_size = 36 + len(data)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        len(data),
    ) + data


class TestDemoClips(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.test_dir = self.root / "test_clips"
        self.e2e_dir = self.root / "e2e_clips"
        self.test_dir.mkdir(parents=True)
        self.e2e_dir.mkdir(parents=True)
        self.wav_bytes = _minimal_wav_bytes()

        # Populate only a subset — deliberately omit cat_meow.wav and human_tamil_sentence.wav
        for rel in (
            self.test_dir / "house_crow.wav",
            self.test_dir / "green_treefrog.wav",
            self.e2e_dir / "esc_wind.wav",
            self.e2e_dir / "esc_baby_cry_2.wav",
            self.e2e_dir / "human_speech.wav",
        ):
            rel.write_bytes(self.wav_bytes)

        self._p1 = patch.object(sla, "TEST_CLIPS_DIR", self.test_dir)
        self._p2 = patch.object(sla, "E2E_CLIPS_DIR", self.e2e_dir)
        self._p1.start()
        self._p2.start()
        sla._rate_limiter._hits.clear()
        self.client = TestClient(sla.app)

    def tearDown(self):
        self._p1.stop()
        self._p2.stop()
        self._tmp.cleanup()

    def test_allowlist_integrity(self):
        self.assertGreater(len(sla.DEMO_CLIPS), 0)
        expected_ids = {
            "crow", "frog", "cat", "wind",
            "baby_cry", "baby_laugh", "baby_speech",
            "en_speech", "singing", "laugh", "whistle", "ta_speech",
        }
        self.assertTrue(expected_ids.issubset(sla.DEMO_CLIPS.keys()))

        for demo_id, entry in sla.DEMO_CLIPS.items():
            self.assertRegex(demo_id, SAFE_ID_RE, f"Unsafe demo_id: {demo_id!r}")
            self.assertIsInstance(entry, tuple)
            self.assertEqual(len(entry), 4, f"Expected 4-tuple for {demo_id!r}")
            subdir, filename, label, focus = entry
            self.assertIn(subdir, VALID_SUBDIRS)
            self.assertIn(focus, VALID_FOCUSES)
            self.assertTrue(filename.endswith(".wav"), f"Non-wav file: {filename!r}")
            self.assertEqual(Path(filename).name, filename, f"Non-basename filename: {filename!r}")
            self.assertNotIn("..", filename)
            self.assertNotIn("/", filename)
            self.assertNotIn("\\", filename)
            self.assertIsInstance(label, str)
            self.assertTrue(label.strip(), f"Empty label for {demo_id!r}")

    def test_demo_clips_filters_to_existing_files_only(self):
        r = self.client.get("/api/demo_clips")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(set(data.keys()), VALID_FOCUSES)

        ids_by_focus = {k: [x["id"] for x in v] for k, v in data.items()}
        self.assertEqual(ids_by_focus["animals"], ["crow", "frog", "wind"])
        self.assertEqual(ids_by_focus["babies"], ["baby_cry", "baby_speech"])
        self.assertEqual(ids_by_focus["humans"], ["en_speech"])
        self.assertNotIn("ta_speech", ids_by_focus["humans"])
        self.assertNotIn("cat", ids_by_focus["animals"])

        # Ensure only {id, label} keys are exposed (no server paths)
        for group in data.values():
            for item in group:
                self.assertEqual(set(item.keys()), {"id", "label"})

        # Creating human_tamil_sentence.wav makes ta_speech appear automatically
        (self.e2e_dir / "human_tamil_sentence.wav").write_bytes(self.wav_bytes)
        r2 = self.client.get("/api/demo_clips")
        self.assertEqual(r2.status_code, 200)
        self.assertIn("ta_speech", [x["id"] for x in r2.json()["humans"]])

    def test_demo_audio_serves_valid_wav_and_blocks_unknown_or_traversal(self):
        r_ok = self.client.get("/api/demo_audio/crow")
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.headers["content-type"], "audio/wav")
        self.assertEqual(r_ok.content, self.wav_bytes)

        # Allowlisted ID whose file is missing on disk -> 404
        r_missing = self.client.get("/api/demo_audio/ta_speech")
        self.assertEqual(r_missing.status_code, 404)

        # Unknown & traversal IDs -> 404
        for bad_id in (
            "unknown_clip",
            "house_crow.wav",
            "../squirrel_live_app.py",
            "..%2fsquirrel_live_app.py",
            "..%5ccrow",
            "crow%00.wav",
            "__init__",
        ):
            r_bad = self.client.get(f"/api/demo_audio/{bad_id}")
            self.assertEqual(r_bad.status_code, 404, f"Expected 404 for {bad_id!r}, got {r_bad.status_code}")
            self.assertIsNone(sla._resolve_demo_path(bad_id))

    def test_resolve_demo_path_blocks_symlink_escape(self):
        outside = self.root / "secret.wav"
        outside.write_bytes(self.wav_bytes)
        link = self.test_dir / "cat_meow.wav"
        try:
            os.symlink(outside, link)
        except (OSError, NotImplementedError):
            self.skipTest("OS does not permit creating symlinks without elevated privilege")
        self.assertIsNone(sla._resolve_demo_path("cat"))

    def test_demo_audio_rate_limit_40_per_minute(self):
        hdrs = {"x-forwarded-for": "198.51.100.7"}
        for i in range(40):
            r = self.client.get("/api/demo_audio/crow", headers=hdrs)
            self.assertEqual(r.status_code, 200, f"Request {i + 1} unexpectedly failed: {r.status_code}")
        r_limited = self.client.get("/api/demo_audio/crow", headers=hdrs)
        self.assertEqual(r_limited.status_code, 429)


if __name__ == "__main__":
    unittest.main()
