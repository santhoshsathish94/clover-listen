#!/usr/bin/env python3
"""
Multi-Agent Bridge: Qwen4-35B-HG4 (Node B) <-> Queued NatureLM-audio + MIT/AST (Node A)

Runs on any CPU host (zero GPU needed locally). Each isolated Qwen4 agent gets:
  - Distinct X-HG4-Session header (clean Host-RAM KV/GDN parking, zero context bleed)
  - Distinct X-Caller-Id header (isolated /v1/jobs queue ledger, zero cross-agent reads)
  - Byte-static system prompt (messages[0]) for high prefix-cache hit rate
  - Full abstention-preserving audio evidence (decision, abstain_reason, label, raw_guess, ast, timing)

Usage (via SSH port-forwards or private URLs):
  python3 agent_bridge.py \
    --qwen-url http://127.0.0.1:8081/v1/chat/completions \
    --audio-url http://127.0.0.1:8080 \
    --clips house_crow,green_treefrog,lazuli_bunting,jazz_music,wind_gust \
    --n-agents 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
import urllib.request
import uuid
from typing import Any

_CLIP_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_VALID_ACTIONS = {"ACCEPT", "ABSTAIN_UNSURE", "REJECT_NON_ANIMAL"}
_REQ_KEYS = {"clip_id", "action", "final_label", "ast_top", "raw_guess_kept", "reason"}


def _validate_reply(raw_text: str, evidence: dict[str, Any]) -> tuple[bool, dict[str, Any] | None, str]:
    txt = raw_text.strip()
    if txt.startswith("```"):
        parts = txt.split("\n", 1)
        txt = parts[1].rsplit("```", 1)[0].strip() if len(parts) > 1 else txt
    try:
        obj = json.loads(txt)
    except Exception as e:
        return False, None, f"invalid_json:{e}"
    if not isinstance(obj, dict):
        return False, None, "not_object"
    # Normalize minor alias if emitted
    if "raw_guess_kept" not in obj and "raw_guess" in obj:
        obj["raw_guess_kept"] = obj.pop("raw_guess")
    missing = _REQ_KEYS - set(obj.keys())
    if missing:
        return False, None, f"missing_keys:{sorted(missing)}"
    if obj.get("action") not in _VALID_ACTIONS:
        return False, None, f"bad_action:{obj.get('action')}"
    if obj.get("clip_id") != evidence.get("clip_id"):
        return False, None, "clip_id_mismatch"
    fl = obj.get("final_label")
    if obj["action"] == "ACCEPT":
        allowed = {str(evidence.get("label") or "").lower()}
        allowed.update(str(t.get("label") or "").lower() for t in (evidence.get("ast_top3") or []))
        if not fl or str(fl).lower() not in allowed:
            return False, obj, f"ungrounded_label:{fl}"
    return True, obj, "ok"

# Byte-static system prompt shared across every agent for maximum KV prefix reuse
SYSTEM_PROMPT = (
    "You are an honest bioacoustics triage engineer working inside the Clover team. "
    "You receive structured JSON output from a queued audio perception organ (0B DSP gate + "
    "MIT/AST AudioSet-527 + NatureLM-audio with weakest-token min_prob >= 0.80 gate). "
    "NEVER invent species names that are absent from the evidence. "
    "Respond strictly as compact JSON with keys: "
    '{"clip_id": str, "action": "ACCEPT"|"ABSTAIN_UNSURE"|"REJECT_NON_ANIMAL", '
    '"final_label": str|null, "ast_top": str, "raw_guess_kept": str|null, "reason": str}.'
)


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None, headers: dict | None = None, timeout: int = 90) -> dict[str, Any]:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def call_audio_queue(
    audio_url: str,
    clip_id: str | None,
    caller_id: str,
    *,
    pcm_f32_b64: str | None = None,
    sample_rate: int = 16000,
    focus: str = "animals",
    agent_key: str = "",
    idem_tag: str = "",
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    hdrs = {"X-Caller-Id": caller_id}
    if agent_key:
        hdrs["X-Clover-Key"] = agent_key
    body: dict[str, Any] = {
        "focus": focus,
        "priority": 1,
        "idempotency_key": f"{caller_id}:{idem_tag or clip_id}:{focus}",
        "timeout_ms": int(timeout_s * 1000),
    }
    if pcm_f32_b64 is not None:
        body["pcm_f32_b64"] = pcm_f32_b64
        body["sample_rate"] = sample_rate
    else:
        body["clip_id"] = clip_id
    sub = _http_json(
        f"{audio_url.rstrip('/')}/v1/jobs",
        method="POST",
        payload=body,
        headers=hdrs,
        timeout=15,
    )
    jid = sub["job_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = _http_json(f"{audio_url.rstrip('/')}/v1/jobs/{jid}", headers=hdrs, timeout=15)
        if st["status"] in ("done", "error", "cancelled", "expired"):
            return st
        time.sleep(0.08)
    try:
        _http_json(f"{audio_url.rstrip('/')}/v1/jobs/{jid}", method="DELETE", headers=hdrs, timeout=5)
    except Exception:
        pass
    raise TimeoutError(f"Audio job {jid} timed out after {timeout_s}s")


def call_qwen4(qwen_url: str, session_id: str, user_text: str, *, max_tokens: int = 260, temperature: float = 0.0) -> dict[str, Any]:
    return _http_json(
        qwen_url,
        method="POST",
        payload={
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        headers={"X-HG4-Session": session_id},
        timeout=120,
    )


def _wav_to_b64_f32(path: str) -> tuple[str, int]:
    import base64, struct, wave
    try:
        import soundfile as sf
        import numpy as np
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = y.mean(axis=1).astype(np.float32)
        if mono.size > sr * 25:
            mono = mono[: sr * 25]
        return base64.b64encode(mono.tobytes()).decode("ascii"), int(sr)
    except ImportError:
        pass
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        vals = struct.unpack(f"<{len(raw)//2}h", raw)
        if nch > 1:
            mono_vals = [sum(vals[i : i + nch]) / (nch * 32768.0) for i in range(0, len(vals) - nch + 1, nch)]
        else:
            mono_vals = [v / 32768.0 for v in vals]
    elif sw == 4:
        vals = struct.unpack(f"<{len(raw)//4}i", raw)
        if nch > 1:
            mono_vals = [sum(vals[i : i + nch]) / (nch * 2147483648.0) for i in range(0, len(vals) - nch + 1, nch)]
        else:
            mono_vals = [v / 2147483648.0 for v in vals]
    else:
        raise ValueError(f"Unsupported sample width: {sw}")
    if len(mono_vals) > sr * 25:
        mono_vals = mono_vals[: sr * 25]
    f32 = struct.pack(f"<{len(mono_vals)}f", *mono_vals)
    return base64.b64encode(f32).decode("ascii"), sr


def run_one_agent(agent_idx: int, clip_id: str, focus: str, args: argparse.Namespace, run_uid: str) -> dict[str, Any]:
    opaque_id = f"clip_{agent_idx + 1:03d}"
    idem_tag = f"{run_uid}_{opaque_id}"
    caller_id = f"qwen4-agent-{agent_idx:02d}"
    session_id = f"audio-triage-{run_uid}-{agent_idx:02d}-{opaque_id}"
    t0 = time.perf_counter()

    # Step 1: Call Node A (queued NatureLM + AST organ) — opaque ID prevents label leakage
    if args.wav_dir:
        if not _CLIP_ID_RE.match(clip_id):
            raise ValueError(f"Invalid clip_id for --wav-dir: {clip_id!r}")
        wav_path = os.path.join(args.wav_dir, f"{clip_id}.wav")
        pcm_b64, sr = _wav_to_b64_f32(wav_path)
        job = call_audio_queue(args.audio_url, None, caller_id, pcm_f32_b64=pcm_b64, sample_rate=sr, focus=focus, agent_key=args.agent_key, idem_tag=idem_tag)
    else:
        job = call_audio_queue(args.audio_url, clip_id, caller_id, focus=focus, agent_key=args.agent_key, idem_tag=idem_tag)
    if job.get("status") != "done":
        return {
            "agent": caller_id, "session_id": session_id, "opaque_id": opaque_id, "clip_id": clip_id,
            "audio_status": job.get("status"), "audio_decision": "error", "audio_label": None,
            "audio_timing": {}, "qwen_reply": "", "schema_ok": False, "schema_note": f"audio_{job.get('status')}",
            "parsed": None, "hg4_metrics": {}, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    res = job.get("result") or {}
    evidence = {
        "clip_id": opaque_id,
        "focus": focus,
        "decision": res.get("decision"),
        "abstain_reason": res.get("abstain_reason"),
        "id_source": res.get("id_source"),
        "label": res.get("label"),
        "min_prob": (res.get("confidence") or {}).get("min_prob"),
        "raw_guess": res.get("raw_guess"),
        "ast_top3": ((res.get("ast") or {}).get("tags") or [])[:3],
        "call_type": res.get("call_type_label"),
        "timing": res.get("timing"),
    }

    # Step 2: Call Node B (Qwen4-35B-HG4 reasoning organ with isolated X-HG4-Session!)
    prompt = f"Triage this queued audio tool result strictly from the JSON evidence:\n{json.dumps(evidence)}"
    llm = call_qwen4(args.qwen_url, session_id, prompt, max_tokens=args.max_tokens)
    content = ""
    choices = llm.get("choices") or []
    if choices:
        content = (choices[0].get("message") or {}).get("content", "")
    hg4_m = llm.get("hg4_metrics") or {}
    schema_ok, parsed, schema_note = _validate_reply(content, evidence)

    return {
        "agent": caller_id,
        "session_id": session_id,
        "opaque_id": opaque_id,
        "clip_id": clip_id,
        "audio_status": job.get("status"),
        "audio_decision": evidence["decision"],
        "audio_label": evidence["label"],
        "audio_timing": evidence["timing"],
        "qwen_reply": content.strip(),
        "schema_ok": schema_ok,
        "schema_note": schema_note,
        "parsed": parsed,
        "hg4_metrics": {k: hg4_m.get(k) for k in ("slot_id", "prefix_hit", "prefill_ms", "decode_ms", "decode_tok_s", "gen_tokens")},
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-url", default=os.environ.get("QWEN4_URL", "http://127.0.0.1:8081/v1/chat/completions"))
    ap.add_argument("--audio-url", default=os.environ.get("AUDIO_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--clips", default="house_crow,green_treefrog,lazuli_bunting,jazz_music,wind_gust")
    ap.add_argument("--wav-dir", default="")
    ap.add_argument("--focus", default="animals")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=260)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    args.agent_key = os.environ.get("CLOVER_AGENT_KEY", "")

    run_uid = uuid.uuid4().hex[:8]
    clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    t0 = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one_agent, i, cid, args.focus, args, run_uid): cid for i, cid in enumerate(clips)}
        for f, cid in futs.items():
            try:
                rows.append(f.result())
            except Exception as e:
                rows.append({"agent": "err", "opaque_id": "?", "clip_id": cid, "audio_decision": "error", "audio_label": None, "qwen_reply": "", "schema_ok": False, "schema_note": str(e)[:120], "hg4_metrics": {}, "wall_ms": 0.0})

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"run_uid": run_uid, "wall_s": round(time.perf_counter() - t0, 2), "rows": rows}, f, indent=2)

    valid = sum(1 for r in rows if r.get("schema_ok"))
    print(f"\n=== QWEN4 <-> NATURELM BRIDGE ({len(rows)} agents, schema_ok={valid}/{len(rows)}, workers={args.workers}, {time.perf_counter()-t0:.2f}s wall) ===")
    for r in rows:
        print(f"[{r['agent']}] {r['opaque_id']} ({r['clip_id']:20s}) | audio={str(r['audio_decision']):10s} label={str(r['audio_label']):22s} | schema={r.get('schema_note')} | slot={r['hg4_metrics'].get('slot_id')} hit={r['hg4_metrics'].get('prefix_hit')} tok/s={r['hg4_metrics'].get('decode_tok_s')} | wall={r['wall_ms']:6.0f}ms")
        if r["qwen_reply"]:
            print(f"   QWEN4: {r['qwen_reply']}")


if __name__ == "__main__":
    main()
