#!/usr/bin/env python3
"""
Clover Stack Awareness Check (0B, zero secrets/hostnames hardcoded).

Checks every active layer of the Clover Listen stack:
  - Audio Perception Node (AUDIO_URL, default http://127.0.0.1:8080):
      /health (4 models + device VRAM), /static/clover-gates.wasm (91 KB), /v1/metrics (queue)
  - Reasoning Node (QWEN4_URL, default http://127.0.0.1:8081):
      /health (gpu_resident, slots, prefix_cache, memory_db)
  - Local git worktree inventory
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path


def _get_json(url: str, headers: dict | None = None, timeout: int = 8) -> dict | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Clover-Stack-Check/1.0", **(headers or {})})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def _head_status(url: str, timeout: int = 8) -> tuple[int, int]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Clover-Stack-Check/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, len(r.read())
    except Exception:
        return 0, 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clover Stack Awareness Check")
    parser.add_argument("--json", action="store_true", help="Print valid JSON status instead of text output")
    args = parser.parse_args(argv)

    audio_url = os.environ.get("AUDIO_URL", "http://127.0.0.1:8080").rstrip("/")
    qwen_url = os.environ.get("QWEN4_URL", "http://127.0.0.1:8081").rstrip("/")
    key = os.environ.get("CLOVER_AGENT_KEY", "")
    hdrs = {"X-Clover-Key": key} if key else {}

    if not args.json:
        print("=== CLOVER FULL STACK STATUS ===")

    ah = _get_json(f"{audio_url}/health")
    if ah and not args.json:
        print(f"[Audio Node]  OK | models=(naturelm={ah.get('model_loaded')}, whisper={ah.get('whisper_loaded')}, ser={ah.get('ser_loaded')}) | vram={ah.get('vram_device_used_mb')}/{ah.get('vram_device_total_mb')} MB | saved={ah.get('saved_clips')}")
    elif not ah and not args.json:
        print(f"[Audio Node]  OFFLINE ({audio_url})")

    wc, wb = _head_status(f"{audio_url}/static/clover-gates.wasm")
    if not args.json:
        print(f"[WASM Edge]   {'OK' if wc == 200 else 'MISSING'} | HTTP {wc} | {wb} bytes")

    qm = _get_json(f"{audio_url}/v1/metrics", headers=hdrs)
    if qm and not args.json:
        print(f"[Audio Queue] OK | depth={qm.get('queue_depth')} (p0={qm.get('p0_queued')}/{qm.get('p0_cap')}, p1={qm.get('p1_queued')}/{qm.get('p1_cap')}) | done={qm.get('jobs_done')} err={qm.get('jobs_error')} | exec_p50={qm.get('exec_p50_ms')} ms")
    elif not qm and not args.json:
        print("[Audio Queue] UNAVAILABLE (loopback or CLOVER_AGENT_KEY required)")

    qh = _get_json(f"{qwen_url}/health")
    if qh and not args.json:
        print(f"[Reason Node] OK | gpu_resident={qh.get('gpu_resident')} slots={qh.get('slots')} prefix_cache={qh.get('prefix_cache')} memory_db={qh.get('memory_db', 'check_server_args')}")
    elif not qh and not args.json:
        print(f"[Reason Node] OFFLINE ({qwen_url})")

    repo = Path(__file__).resolve().parent
    wt_text = None
    try:
        wt_text = subprocess.check_output(["git", "-C", str(repo), "worktree", "list"], text=True).strip()
        if not args.json:
            print("[Worktrees]\n  " + wt_text.replace("\n", "\n  "))
    except Exception:
        if not args.json:
            print("[Worktrees]   unavailable")

    if args.json:
        out = {
            "audio_node": ah,
            "wasm_edge": {"status": wc, "bytes": wb},
            "audio_queue": qm,
            "reason_node": qh,
            "worktrees": wt_text,
        }
        print(json.dumps(out))

    return 0 if (ah and wc == 200 and qh) else 1


if __name__ == "__main__":
    raise SystemExit(main())
