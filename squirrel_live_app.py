#!/usr/bin/env python3
"""
Clover Wildlife Bioacoustic Server (NatureLM-audio + 0B Wind Gate + Token Confidence Gate)

Pipeline:
  1. 0B deterministic DSP gate (SNR >= +6 dB, tonality >= 94%, peak ratio >= 1,500x)
     rejects silence, steady wind, traffic rumble, and NaN/corrupt payloads at 0 ms GPU.
  2. EarthSpeciesProject/NatureLM-audio (BEATs + Q-Former + Llama-3.1-8B-Instruct LoRA)
     runs only when the 0B gate passes; exact weakest-token softmax probability (min_prob)
     suppresses uncertain guesses instead of hallucinating a species.
  3. Curated 13-clip benchmark + live iNaturalist random sampler (allowlisted HTTPS only)
     + streamed audio upload with per-request UUID isolation and automatic TTL cleanup.
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
try:
    import fcntl
except ImportError:  # Windows syntax/dev compatibility
    fcntl = None
import hmac
import io
import ipaddress
import json
import math
import os
import random
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
import zipfile
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.background import BackgroundTask
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_queue import AudioJob, PriorityAudioQueue, QueueFullError, SessionTrackerStore
from humans_dsp import extract_human_prosody

NLM_REPO = os.environ.get("NLM_REPO", "/root/NatureLM-audio")
sys.path.insert(0, NLM_REPO)

ESP_DIR = os.environ.get("ESP_DIR", "/dev/shm/naturelm_models/esp")
LLAMA_DIR = os.environ.get("LLAMA_DIR", "/dev/shm/naturelm_models/llama31")
DATA_DIR = Path(os.environ.get("DATA_DIR", "/root/squirrel_dataset"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
TEST_CLIPS_DIR = Path(os.environ.get("TEST_CLIPS_DIR", str(Path(__file__).with_name("test_clips"))))
TEST_TMP_DIR = TEST_CLIPS_DIR / "tmp"
TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
TEST_MANIFEST = TEST_CLIPS_DIR / "manifest.json"
E2E_CLIPS_DIR = Path(os.environ.get("E2E_CLIPS_DIR", str(Path(__file__).with_name("e2e_clips"))))

# Strict server-side allowlist for "Try a real sample" pills (subdir, filename, label, focus)
DEMO_CLIPS: dict[str, tuple[str, str, str, str]] = {
    # Animals
    "crow": ("test_clips", "house_crow.wav", "House Crow", "animals"),
    "frog": ("test_clips", "green_treefrog.wav", "Green Treefrog", "animals"),
    "cat": ("test_clips", "cat_meow.wav", "Cat Meow", "animals"),
    "wind": ("e2e_clips", "esc_wind.wav", "Wind (Blocked)", "animals"),
    # Babies
    "baby_cry": ("e2e_clips", "esc_baby_cry_2.wav", "Baby Cry", "babies"),
    "baby_laugh": ("e2e_clips", "esc_laugh.wav", "Laugh", "babies"),
    "baby_speech": ("e2e_clips", "human_speech.wav", "Adult Speech", "babies"),
    # Humans
    "en_speech": ("e2e_clips", "human_speech.wav", "English Speech", "humans"),
    "singing": ("e2e_clips", "human_singing.wav", "Singing", "humans"),
    "laugh": ("e2e_clips", "human_laugh.wav", "Laughter", "humans"),
    "whistle": ("e2e_clips", "human_whistle.wav", "Whistle", "humans"),
    "ta_speech": ("e2e_clips", "human_tamil_sentence.wav", "Tamil Chant", "humans"),
}
META_LOG = DATA_DIR / "clips.jsonl"
UI_HTML = Path(__file__).with_name("index.html").read_text(encoding="utf-8")

ALLOWED_AUDIO_HOSTS = (
    "static.inaturalist.org",
    "inaturalist-open-data.s3.amazonaws.com",
    "inaturalist-open-data.s3.us-east-1.amazonaws.com",
)
ALLOWED_EXTS = {".wav", ".mp3", ".ogg", ".oga", ".m4a", ".flac", ".webm"}
MAX_UPLOAD_BYTES = 15_000_000
MAX_ANALYZE_PCM_BYTES = 1_600_000  # ~25s @ 16 kHz float32
MAX_SAVED_CLIPS = 500
MAX_SAVED_BYTES = 100_000_000  # 100 MB disk cap
MAX_WIKI_CACHE = 512
DEFAULT_MIN_PROB = 0.80  # Empirically calibrated: 8/8 right + woodcock >=0.910, 3/3 wrong <=0.471
PUBLIC_DATASET_ENABLED = os.environ.get("CLOVER_PUBLIC_DATASET", "0") == "1"

PROMPT_SPECIES = "What is the common name for the focal species in the audio? Answer:"
PROMPT_CALL_TYPE = (
    "What type of vocalization is heard from the focal species in the audio? "
    "Choose one from the following options: call, alarm call, flight call, begging call, song, drumming."
)
PROMPT_CAPTION = "Caption the audio, using the common name for any animal species."

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    yield
    if _audio_queue is not None:
        _audio_queue.stop()


app = FastAPI(lifespan=_lifespan)
_model_lock = threading.Lock()
_nature_model = None
_nature_cfg = None
_ast_fe = None
_ast_model = None
_whisper_model = None
_ser_fe = None
_ser_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

AST_MODEL_ID = os.environ.get("AST_MODEL_ID", "MIT/ast-finetuned-audioset-10-10-0.4593")
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "small")
SER_MODEL_ID = os.environ.get("SER_MODEL_ID", "superb/wav2vec2-base-superb-er")
SER_LABELS = {"neu": "Neutral", "hap": "Happy", "ang": "Angry", "sad": "Sad"}

# Exact word-boundary AudioSet-527 regex patterns (eliminates "crow"->"Crowd", "cat"->"Cattle", "coo"->"Coo" dove, "car"->"Cartoon"!)
_ANIMAL_RE = re.compile(
    r"\b(animal|animals|wild animals|domestic animals|pets|bird|birds|crow|caw|raven|fowl|chicken|rooster|duck|goose|owl|"
    r"pigeon|dove|chirp|tweet|squawk|frog|croak|toad|amphibian|reptile|snake|lizard|cricket|insect|bee|wasp|buzz|"
    r"cicada|cat|meow|purr|dog|bark|howl|growl|wolf|whale|dolphin|horse|cow|cattle|sheep|goat|pig|monkey|rodent|"
    r"squirrel|mouse|rat|mammal|squeak|chatter|hiss|wildlife|crowing)\b"
)
_NON_ANIMAL_RE = re.compile(
    r"\b(music|musical instrument|guitar|piano|drum|marimba|jazz|rock|pop music|hip hop|electronic music|singing|choir|"
    r"vehicle|car|traffic|truck|motorcycle|siren|alarm|horn|airplane|helicopter|train|subway|gunshot|explosion|"
    r"artillery|stream|waterfall|rain|wind|white noise|pink noise|static|television|radio|applause|clapping|buzzer)\b"
)
_MIMIC_RE = re.compile(
    r"\b(meow|cat|bark|dog|howl|crow|caw|chirp|tweet|bird|rooster|moo|frog|croak|animal|domestic animals|wild animals)\b"
)
_HUMAN_ADULT_SPEECH_RE = re.compile(r"\b(speech|conversation|narration|monologue|whispering|whisper)\b")
_HUMAN_NON_SPEECH_CONFLICT_RE = re.compile(
    r"\b(child speech|singing|choir|humming|laughter|giggle|chuckle|snicker|chortle|baby cry|infant cry|crying|sobbing|wail|whimper|screaming|shout|yell|crowd|babbling|baby laughter)\b"
)
_BABY_PLAY_RE = re.compile(r"\b(babbling|baby laughter|giggle)\b")
_BABY_LAUGH_RE = re.compile(r"\b(laughter|chuckle|snicker|chortle)\b")
_BABY_CRY_RE = re.compile(r"\b(baby cry|infant cry|crying|sobbing|wail|whimper)\b")
_BABY_BODY_RE = re.compile(r"\b(breathing|snort|cough|sneeze|yawn|hiccup)\b")
_BABY_SPEECH_RE = re.compile(r"\b(speech|child speech|conversation|narration)\b")
_BIO_WIKI_RE = re.compile(
    r"\b(species|genus|family|bird|songbird|passerine|owl|crow|corvid|raven|grackle|sparrow|robin|finch|thrush|"
    r"frog|treefrog|toad|amphibian|reptile|snake|lizard|turtle|insect|cicada|cricket|beetle|moth|butterfly|bee|wasp|"
    r"mammal|rodent|squirrel|mouse|rat|bat|whale|dolphin|canid|wolf|fox|dog|feline|cat|wildcat|lynx|primate|monkey|"
    r"chicken|rooster|junglefowl|fowl|duck|goose|woodpecker|woodcock|koel|bunting|fauna|wildlife|native to|endemic to)\b"
)
_GENERIC_NAME_WORDS = {
    "common", "american", "european", "asian", "african", "indian", "northern", "southern", "eastern", "western",
    "great", "greater", "lesser", "little", "small", "large", "giant", "green", "brown", "black", "white", "grey",
    "gray", "blue", "red", "yellow", "golden", "silver", "spotted", "striped", "tailed", "billed", "winged", "headed",
    "throated", "bellied", "backed", "footed", "crested", "crowned", "domestic", "wild", "house", "tree", "field",
    "forest", "marsh", "rock", "sand", "snow", "water", "wood", "grass", "meadow", "river", "mountain", "sound", "music",
}

# Lightweight per-IP sliding-window rate limiter (0B DoS shield)
class _RateLimiter:
    def __init__(self):
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        now = time.monotonic()
        with self._lock:
            dq = self._hits.setdefault(key, deque())
            while dq and now - dq[0] > window_s:
                dq.popleft()
            if len(dq) >= limit:
                return False
            dq.append(now)
            if len(self._hits) > 2048:
                stale = [k for k, v in self._hits.items() if not v or now - v[-1] > window_s]
                for k in stale[:512]:
                    self._hits.pop(k, None)
            return True


_rate_limiter = _RateLimiter()


def _client_ip(req: Request) -> str:
    return (req.headers.get("cf-connecting-ip") or (req.headers.get("x-forwarded-for") or "").split(",")[0].strip() or (req.client.host if req.client else "unknown"))[:64]


def _check_rate(req: Request, bucket: str, limit: int, window_s: float = 60.0):
    if not _rate_limiter.allow(f"{bucket}:{_client_ip(req)}", limit, window_s):
        raise HTTPException(429, "Too many requests — slow down a moment.", headers={"Retry-After": "10"})


def _bounded_float(val, default: float, lo: float, hi: float, name: str) -> float:
    try:
        x = float(val if val is not None else default)
    except Exception:
        raise HTTPException(400, f"Invalid {name}")
    if not math.isfinite(x):
        raise HTTPException(400, f"{name} must be finite")
    return max(lo, min(hi, x))


async def _read_json_dict(req: Request) -> dict:
    try:
        body = await req.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON body must be an object")
    return body


class AmbientFloorTracker:
    """Adaptive ambient noise floor tracker (follows noise down quickly, up slowly)."""

    def __init__(self, floor_db: float = -50.0, initialized: bool = False):
        self.floor_db = floor_db
        self.initialized = initialized

    def update_and_snr(self, rms_db: float, is_tonal: bool) -> tuple[float, float]:
        if not self.initialized:
            self.floor_db = rms_db
            self.initialized = True
            return self.floor_db, 0.0
        snr_db = rms_db - self.floor_db
        if rms_db < self.floor_db:
            self.floor_db = 0.65 * self.floor_db + 0.35 * rms_db
        elif not is_tonal and snr_db < 12.0:
            self.floor_db = 0.92 * self.floor_db + 0.08 * rms_db
        return self.floor_db, snr_db

    def reset(self):
        self.floor_db = -50.0
        self.initialized = False


class OnlineCallerTracker:
    """Lightweight pitch+loudness caller grouping (not NatureLM individual ID)."""

    def __init__(self):
        self.centers: list[np.ndarray] = []
        self.counts: list[int] = []

    def assign(self, peak_hz: float, rms_db: float, active: bool) -> str:
        if not active:
            return "Background"
        feat = np.array([peak_hz / 4000.0, (rms_db + 60.0) / 40.0], dtype=np.float64)
        if not self.centers:
            self.centers.append(feat)
            self.counts.append(1)
            return "Caller A"
        dists = [float(np.linalg.norm(feat - c)) for c in self.centers]
        if len(self.centers) == 1:
            if dists[0] > 0.30:
                self.centers.append(feat)
                self.counts.append(1)
                return "Caller B"
            self.counts[0] += 1
            self.centers[0] = self.centers[0] * 0.85 + feat * 0.15
            return "Caller A"
        best = int(np.argmin(dists))
        self.counts[best] += 1
        self.centers[best] = self.centers[best] * 0.85 + feat * 0.15
        return "Caller A" if best == 0 else "Caller B"

    def reset(self):
        self.centers.clear()
        self.counts.clear()


_floor_store = SessionTrackerStore(lambda: AmbientFloorTracker(), max_sessions=64, ttl_s=1800.0)
_caller_store = SessionTrackerStore(lambda: OnlineCallerTracker(), max_sessions=64, ttl_s=1800.0)
_wiki_cache: OrderedDict[str, dict] = OrderedDict()
_wiki_lock = threading.Lock()
_audio_queue: PriorityAudioQueue | None = None
_AGENT_KEY = os.environ.get("CLOVER_AGENT_KEY", "")
_CLIP_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_TMP_UID_RE = re.compile(r"^[a-f0-9]{12}$")
_LOCK_FILE = None


def _acquire_single_worker_lock():
    """0B guard ensuring exactly one queue worker process owns GPU 1."""
    global _LOCK_FILE
    if fcntl is None:
        return
    lock_path = os.environ.get("CLOVER_LOCK_FILE", "/tmp/clover_listen.lock")
    f = open(lock_path, "a+")
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise RuntimeError(f"Another clover-listen worker already holds {lock_path} (use --workers 1)")
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    _LOCK_FILE = f


def _require_private_or_key(req: Request) -> str:
    """Protect /v1/* and dataset exports: fail closed over any proxy without CLOVER_AGENT_KEY."""
    supplied = req.headers.get("x-clover-key", "")
    if _AGENT_KEY:
        if not hmac.compare_digest(supplied, _AGENT_KEY):
            raise HTTPException(401, "Missing or invalid X-Clover-Key")
        return req.headers.get("x-caller-id", "agent")[:64] or "agent"
    if req.headers.get("cf-connecting-ip") or req.headers.get("x-forwarded-for") or req.headers.get("x-real-ip"):
        raise HTTPException(403, "Private endpoint requires X-Clover-Key over public proxy")
    host = req.client.host if req.client else ""
    if host not in ("127.0.0.1", "::1"):
        raise HTTPException(403, "Private endpoint is loopback-only without CLOVER_AGENT_KEY")
    return req.headers.get("x-caller-id", "local-agent")[:64] or "local-agent"


def _resolve_clip_path(clip_id: str) -> Path:
    if not _CLIP_ID_RE.match(clip_id or ""):
        raise HTTPException(400, "Invalid clip_id")
    root = TEST_CLIPS_DIR.resolve()
    cand = (TEST_CLIPS_DIR / f"{clip_id}.wav").resolve()
    if not cand.is_relative_to(root) or not cand.exists():
        raise HTTPException(404, "Clip not found")
    return cand


def _resolve_demo_path(demo_id: str) -> Path | None:
    entry = DEMO_CLIPS.get(demo_id)
    if entry is None:
        return None
    subdir, filename, _label, _focus = entry
    if Path(filename).name != filename or not filename.endswith(".wav"):
        return None
    if subdir == "test_clips":
        root_dir = TEST_CLIPS_DIR
    elif subdir == "e2e_clips":
        root_dir = E2E_CLIPS_DIR
    else:
        return None
    root = root_dir.resolve()
    cand = (root_dir / filename).resolve()
    if not cand.is_relative_to(root) or not cand.is_file():
        return None
    return cand


def _execute_audio_job(job: AudioJob) -> dict:
    """Runs STRICTLY on the single GPU worker thread — zero locks/races across callers!"""
    if job.cancelled:
        return {"decision": "cancelled"}
    p = job.payload
    wav = p["wav"]
    sr = int(p["sample_rate"])
    focus = p.get("focus", "animals")
    mode = p.get("mode", "full")
    thresh_db = float(p.get("thresh_db", -42.0))
    min_snr_db = float(p.get("min_snr_db", 6.0))
    min_tonality = float(p.get("min_tonality", 0.94))
    min_peak_ratio = float(p.get("min_peak_ratio", 1500.0))
    min_conf = float(p.get("min_conf", DEFAULT_MIN_PROB))
    save_active = bool(p.get("save_active", False))
    stateless = bool(p.get("stateless", False))
    item = p.get("item")

    local_floor = AmbientFloorTracker(floor_db=-48.0, initialized=True) if stateless else _floor_store.get(job.caller_id, job.session_id)
    local_caller = OnlineCallerTracker() if stateless else _caller_store.get(job.caller_id, job.session_id)

    dsp = extract_dsp_features(wav, sr, floor_tracker=local_floor)
    is_audible = dsp["peak_rms_db"] >= thresh_db
    ast_info = (
        run_ast_mode(wav, sr, focus=focus)
        if is_audible
        else {"enabled": _ast_model is not None, "focus": focus, "tags": [], "category": "silent", "label": "Too quiet", "groups": {}, "should_run_naturelm": False, "ast_ms": 0.0}
    )
    passed, reason = apply_gate(dsp, thresh_db=thresh_db, min_snr_db=min_snr_db, min_tonality=min_tonality, min_peak_ratio=min_peak_ratio)
    dsp["active"] = passed
    dsp["gate_reason"] = reason

    species, raw_guess, call_type_key, call_type_label, caption = "", "", "", "", ""
    id_source = "none"
    wiki = {"title": "", "image": None, "summary": "", "url": None}
    conf_info = {"conf": 0.0, "min_prob": 0.0, "first_prob": 0.0}
    nlm_conf = dict(conf_info)
    naturelm_ms = 0.0
    is_animal = False
    low_conf = False
    decision = "no_signal"
    abstain_reason = None

    human_prosody = None
    human_speech = None
    human_emotion = None
    prosody_ms = 0.0
    if focus in ("babies", "humans"):
        caption = ast_info["label"] if is_audible else "Too quiet"
        decision = "accepted" if is_audible else "no_signal"
        if focus == "humans" and is_audible and not job.cancelled:
            tp0 = time.perf_counter()
            human_prosody = extract_human_prosody(wav, sr)
            prosody_ms = round((time.perf_counter() - tp0) * 1000.0, 1)
            gates = ast_info.get("human_gates") or {}
            adult_sp_p = float(gates.get("adult_speech_prob", 0.0))
            bg_prob = float(gates.get("bg_prob", 0.0))
            mimic_p = float(gates.get("mimic_prob", 0.0))
            conflict_p = float(gates.get("non_speech_conflict_prob", 0.0))
            if not job.cancelled and adult_sp_p >= 0.25 and bg_prob < 0.45 and mimic_p < 0.25 and conflict_p < 0.35:
                human_speech = run_whisper_human(wav, sr)
            else:
                human_speech = {"enabled": _whisper_model is not None, "status": "non_speech", "language": None, "language_prob": 0.0, "text": "", "no_speech_prob": 1.0, "whisper_ms": 0.0}
            speech_ok = (
                not job.cancelled
                and human_speech.get("status") == "ok"
                and adult_sp_p >= 0.35
                and bg_prob < 0.45
                and mimic_p < 0.20
                and conflict_p < 0.25
            )
            if speech_ok:
                human_emotion = run_ser_human(wav, sr)
            else:
                human_emotion = {"enabled": _ser_model is not None, "status": "skipped_non_speech", "label": "Not run (needs clear speech)", "scores": [], "ser_ms": 0.0}
    elif ast_info["enabled"] and ast_info["category"] == "non_animal":
        caption = ast_info["label"]
        decision = "no_signal"
        abstain_reason = "ast_non_animal"
    elif _nature_model is not None and passed and ast_info.get("should_run_naturelm", True) and not job.cancelled:
        t1 = time.perf_counter()
        raw_guess, conf_info = run_naturelm_inference(wav, sr, PROMPT_SPECIES, max_new_tokens=24, return_conf=True)
        nlm_conf = dict(conf_info)
        is_animal, species, low_conf, note, id_source = reconcile_animal_id(raw_guess, conf_info, ast_info, min_conf)
        if is_animal:
            decision = "accepted"
            if id_source == "audioset_fallback":
                # Never pair a rejected NatureLM probability with an AudioSet broad label!
                conf_info = {"conf": 0.0, "min_prob": 0.0, "first_prob": 0.0}
                caption = note
            elif mode == "full" and not job.cancelled:
                raw_ct = run_naturelm_inference(wav, sr, PROMPT_CALL_TYPE, max_new_tokens=16)
                call_type_key, call_type_label = normalize_call_type(raw_ct)
                if not job.cancelled:
                    caption = run_naturelm_inference(wav, sr, PROMPT_CAPTION, max_new_tokens=64)
                else:
                    caption = species
            else:
                caption = species
        else:
            caption = note
            decision = "abstained" if low_conf else "no_signal"
            abstain_reason = "below_min_conf" if low_conf else "no_animal_text"
        naturelm_ms = (time.perf_counter() - t1) * 1000.0
    else:
        caption = reason
        decision = "no_signal"
        abstain_reason = "silent_or_broadband"

    caller = local_caller.assign(dsp["peak_hz"], dsp["peak_rms_db"], active=is_animal)
    ts_str = time.strftime("%H:%M:%S")
    saved_file = None
    if save_active and passed and is_animal:
        try:
            saved_file = save_clip_wav(
                wav,
                sr,
                {"ts": ts_str, "caller": caller, "species": species, "id_source": id_source, "confidence": conf_info, "ast": ast_info["tags"], "call_type": call_type_label, "caption": caption, "dsp": dsp},
            )
        except Exception:
            saved_file = None

    out = {
        "focus": focus,
        "decision": decision,
        "abstain_reason": abstain_reason,
        "id_source": id_source,
        "label": species if is_animal else None,
        "caller": caller,
        "detected": is_animal,
        "low_conf": low_conf,
        "raw_guess": {"label": raw_guess, "min_prob": nlm_conf["min_prob"], "conf": nlm_conf["conf"]} if raw_guess else None,
        "confidence": conf_info,
        "min_conf_used": min_conf,
        "ast": ast_info,
        "prosody": human_prosody,
        "speech": human_speech,
        "emotion": human_emotion,
        "skipped": not (passed and ast_info.get("should_run_naturelm", True)) if focus == "animals" else (not is_audible),
        "species": species,
        "call_type_key": call_type_key,
        "call_type_label": call_type_label,
        "caption": caption,
        "wiki": wiki,
        "dsp": dsp,
        "infer_ms": round(naturelm_ms, 1),
        "timing": {
            "ast_ms": ast_info.get("ast_ms", 0.0),
            "naturelm_ms": round(naturelm_ms, 1),
            "prosody_ms": prosody_ms,
            "whisper_ms": (human_speech or {}).get("whisper_ms", 0.0),
            "ser_ms": (human_emotion or {}).get("ser_ms", 0.0),
        },
        "ts": ts_str,
        "saved_file": saved_file,
        "saved_clips": count_saved_clips(),
    }
    if item is not None:
        all_passed = passed and ast_info.get("should_run_naturelm", True)
        verdict = _score_test(item, is_animal, not all_passed, species, caption) if item.get("label") else ("detected" if is_animal else "blocked")
        if item.get("label") and low_conf:
            verdict = "abstained_noise" if item.get("category") == "Noise Control" else "abstained_unsure"
        out["item"] = item
        out["audio_url"] = p.get("audio_url", "")
        out["verdict"] = verdict
    return out


def _get_queue() -> PriorityAudioQueue:
    global _audio_queue
    if _audio_queue is None:
        _audio_queue = PriorityAudioQueue(
            _execute_audio_job,
            p0_max=16,
            p1_max=48,
            max_consecutive_p0=3,
            max_ledger=500,
            default_timeout_s=30.0,
            start_worker=True,
        )
    return _audio_queue


def _run_queued_sync(caller_id: str, payload: dict, *, priority: int = 1, session_id: str | None = None, timeout_s: float = 30.0) -> dict:
    q = _get_queue()
    try:
        job, _, _ = q.submit(caller_id, payload, priority=priority, session_id=session_id, timeout_s=timeout_s)
    except QueueFullError as e:
        raise HTTPException(429, str(e), headers={"Retry-After": str(e.retry_after_s)})
    done = job.event.wait(timeout=timeout_s)
    if not done:
        q.cancel_job(job.job_id, caller_id)
        raise HTTPException(504, "Audio job timed out")
    if job.status == "error":
        raise HTTPException(500, (job.error or {}).get("message", "Audio worker failed"))
    if job.status == "cancelled":
        raise HTTPException(409, "Superseded by newer frame")
    if job.status == "expired":
        raise HTTPException(504, "Job expired in queue")
    res = dict(job.result or {})
    # Fetch Wikipedia card OFF the single GPU worker thread so HTTP never blocks other users!
    if res.get("detected") and res.get("species") and not (res.get("wiki") or {}).get("image"):
        res["wiki"] = lookup_species_card(res["species"])
    return res


def _is_safe_https_url(url: str, allowed_hosts: tuple[str, ...] | None = None) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if allowed_hosts is not None:
        if not any(host == h or host.endswith("." + h) for h in allowed_hosts):
            return False
    try:
        for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
                return False
    except Exception:
        return False
    return True


def _safe_download_bytes(url: str, allowed_hosts: tuple[str, ...], max_bytes: int, timeout: int = 12) -> bytes:
    if not _is_safe_https_url(url, allowed_hosts):
        raise ValueError("Blocked audio host")
    req = urllib.request.Request(url, headers={"User-Agent": "Clover-Wildlife-Listener/1.0"})
    class _SafeRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req_, fp, code, msg, headers, newurl):
            if not _is_safe_https_url(newurl, allowed_hosts):
                raise ValueError("Blocked redirect host")
            return super().redirect_request(req_, fp, code, msg, headers, newurl)
    opener = urllib.request.build_opener(_SafeRedirect)
    with opener.open(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Remote audio too large")
    return data


def _cleanup_old_tmp(ttl_s: int = 1800):
    now = time.time()
    for p in TEST_TMP_DIR.glob("*.wav"):
        try:
            if now - p.stat().st_mtime > ttl_s:
                p.unlink()
        except Exception:
            pass


def _pick_loudest_window(y: np.ndarray, sr: int = 16000, max_s: int = 6) -> np.ndarray:
    win = sr * max_s
    if y.size <= win:
        return y
    best_i, best_e = 0, -1.0
    for st in range(0, y.size - win + 1, sr):
        e = float(np.mean(y[st : st + win] ** 2))
        if e > best_e:
            best_e, best_i = e, st
    return y[best_i : best_i + win]


def _cap_normalize(wav: np.ndarray, max_gain: float = 6.0, min_peak: float = 0.015, target: float = 0.75) -> np.ndarray:
    mx = float(np.max(np.abs(wav))) if wav.size else 0.0
    if mx > min_peak:
        return wav * min(max_gain, target / mx)
    return wav


def extract_dsp_features(wav: np.ndarray, sr: int = 16000, floor_tracker: AmbientFloorTracker | None = None) -> dict:
    """0B acoustic gate: separates tonal wildlife calls from broadband wind/traffic/silence."""
    ft = floor_tracker if floor_tracker is not None else AmbientFloorTracker()
    if wav.size < 512 or not np.all(np.isfinite(wav)):
        return {
            "rms_db": -90.0,
            "peak_rms_db": -90.0,
            "floor_db": round(ft.floor_db, 1),
            "snr_db": 0.0,
            "peak_hz": 0.0,
            "centroid_hz": 0.0,
            "flatness": 1.0,
            "tonality": 0.0,
            "peak_ratio": 1.0,
            "chirps": 0,
            "active": False,
            "gate_reason": "invalid or too short",
        }

    frame_len = max(256, sr // 4)
    hop_len = max(128, frame_len // 2)
    n_frames = max(1, 1 + max(0, wav.size - frame_len) // hop_len)

    frame_rms_db, frame_tonality, frame_peak_hz, frame_centroid, frame_peak_ratio, frame_flatness = [], [], [], [], [], []
    win = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sr)
    band_mask = (freqs >= 250.0) & (freqs <= 7800.0)
    f_band = freqs[band_mask]

    for i in range(n_frames):
        seg = wav[i * hop_len : i * hop_len + frame_len]
        if seg.size < frame_len:
            seg = np.pad(seg, (0, frame_len - seg.size))
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        frame_rms_db.append(20.0 * float(np.log10(rms + 1e-12)))

        power = (np.abs(np.fft.rfft(seg * win)) ** 2) + 1e-12
        pb = power[band_mask]
        if pb.size < 4:
            continue
        flat = float(np.exp(np.mean(np.log(pb)))) / (float(np.mean(pb)) + 1e-12)
        tonal = max(0.0, min(1.0, 1.0 - flat))
        pk_ratio = float(np.max(pb)) / (float(np.median(pb)) + 1e-12)
        pk_idx = int(np.argmax(pb))

        frame_flatness.append(flat)
        frame_tonality.append(tonal)
        frame_peak_ratio.append(pk_ratio)
        frame_peak_hz.append(float(f_band[pk_idx]))
        frame_centroid.append(float(np.sum(f_band * pb) / (np.sum(pb) + 1e-12)))

    rms_arr = np.array(frame_rms_db, dtype=np.float32)
    overall_rms_db = 20.0 * float(np.log10(float(np.sqrt(np.mean(wav * wav) + 1e-12)) + 1e-12))
    peak_rms_db = float(np.max(rms_arr))

    if frame_tonality:
        pr_arr = np.array(frame_peak_ratio, dtype=np.float32)
        ton_arr = np.array(frame_tonality, dtype=np.float32)
        score = ton_arr * np.log1p(np.maximum(pr_arr, 0.0)) * np.maximum(0.0, rms_arr[: len(ton_arr)] + 70.0)
        best_i = int(np.argmax(score))
        best_tonal = float(ton_arr[best_i])
        best_flat = float(frame_flatness[best_i])
        best_pr = float(pr_arr[best_i])
        best_peak_hz = float(frame_peak_hz[best_i])
        best_centroid = float(frame_centroid[best_i])
    else:
        best_tonal, best_flat, best_pr, best_peak_hz, best_centroid = 0.0, 1.0, 1.0, 0.0, 0.0

    f20 = max(1, sr // 50)
    nf = wav.size // f20
    chirps = 0
    if nf >= 6:
        fr = wav[: nf * f20].reshape(nf, f20)
        env = np.sqrt(np.mean(fr * fr, axis=1) + 1e-12)
        thresh = max(float(np.median(env)) * 3.0, 0.015)
        above = env > thresh
        chirps = int(np.sum(above[1:] & (~above[:-1])))

    # Align tonal check with gate threshold so steady noise adapts cleanly into floor
    floor_db, snr_db = ft.update_and_snr(overall_rms_db, is_tonal=(best_tonal >= 0.94 and best_pr >= 1500.0))
    peak_snr_db = peak_rms_db - floor_db

    return {
        "rms_db": round(overall_rms_db, 1),
        "peak_rms_db": round(peak_rms_db, 1),
        "floor_db": round(floor_db, 1),
        "snr_db": round(max(snr_db, peak_snr_db), 1),
        "peak_hz": round(best_peak_hz, 0),
        "centroid_hz": round(best_centroid, 0),
        "flatness": round(best_flat, 3),
        "tonality": round(best_tonal, 3),
        "peak_ratio": round(best_pr, 1),
        "chirps": chirps,
        "active": False,
        "gate_reason": "pending",
    }


def apply_gate(
    dsp: dict,
    thresh_db: float,
    min_snr_db: float,
    min_tonality: float,
    min_peak_ratio: float = 1500.0,
) -> tuple[bool, str]:
    if not np.isfinite(dsp.get("peak_rms_db", float("nan"))):
        return False, "Invalid audio signal"
    if dsp["peak_rms_db"] < thresh_db:
        return False, f"Too quiet ({dsp['peak_rms_db']:.0f} dB < {thresh_db:.0f} dB)"
    if dsp["snr_db"] < min_snr_db:
        return False, f"Blends into background (+{dsp['snr_db']:.1f} dB < +{min_snr_db:.0f} dB SNR)"
    if dsp["tonality"] < min_tonality or dsp["peak_ratio"] < min_peak_ratio:
        return False, f"Wind/broadband noise (clarity {dsp['tonality']*100:.1f}%, peak {dsp['peak_ratio']:.0f}x)"
    return True, "Clear tonal call detected"


def is_noise_caption(caption: str) -> bool:
    low = caption.lower().strip()
    if not low:
        return True
    noise_phrases = ("background noise only", "no animal", "only wind", "only silence", "silence", "white noise", "static", "traffic", "ambient noise")
    return any(p in low for p in noise_phrases)


def _is_bio_wiki(d: dict) -> bool:
    txt = f"{d.get('description') or ''} {d.get('extract') or ''}".lower()
    return bool(_BIO_WIKI_RE.search(txt))


def lookup_species_card(species_name: str) -> dict:
    """Bio-disambiguated Wikipedia card lookup (never returns 'greengrocer' shops for cicadas!)."""
    key = species_name.strip().lower()
    if not key or len(key) > 80:
        return {"title": species_name, "image": None, "summary": "", "url": None}
    with _wiki_lock:
        if key in _wiki_cache:
            _wiki_cache.move_to_end(key)
            return _wiki_cache[key]

    headers = {"User-Agent": "Clover-Listen/1.0"}
    result = {"title": species_name.strip(), "image": None, "summary": "", "url": None}
    saw_network_error = False

    def _try_summary(title_str: str) -> dict | None:
        nonlocal saw_network_error
        try:
            slug = urllib.parse.quote(title_str.strip().replace(" ", "_"), safe="")
            with urllib.request.urlopen(urllib.request.Request(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}", headers=headers), timeout=4) as r:
                d = json.loads(r.read().decode("utf-8"))
            if d.get("type") == "standard" and _is_bio_wiki(d):
                page_url = ((d.get("content_urls") or {}).get("desktop") or {}).get("page")
                return {
                    "title": d.get("title") or title_str.strip(),
                    "image": (d.get("thumbnail") or {}).get("source") if ((d.get("thumbnail") or {}).get("source") or "").startswith("https://") else None,
                    "summary": (d.get("description") or (d.get("extract") or "").split(". ")[0]).strip()[:160],
                    "url": page_url if (page_url and page_url.startswith("https://")) else None,
                }
        except urllib.error.HTTPError:
            return None
        except Exception:
            saw_network_error = True
        return None

    hit = _try_summary(species_name)
    if hit is None:
        for query_str in (f"{species_name.strip()} species", f"{species_name.strip()} animal OR insect OR bird OR frog"):
            try:
                q = urllib.parse.quote(query_str)
                with urllib.request.urlopen(urllib.request.Request(f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={q}&srlimit=3&format=json", headers=headers), timeout=4) as sr_resp:
                    sd = json.loads(sr_resp.read().decode("utf-8"))
                for h in ((sd.get("query") or {}).get("search") or []):
                    cand = _try_summary(h["title"])
                    if cand is not None:
                        hit = cand
                        break
                if hit is not None:
                    break
            except Exception:
                saw_network_error = True

    if hit is not None:
        result = hit
    if not saw_network_error:
        with _wiki_lock:
            _wiki_cache[key] = result
            while len(_wiki_cache) > MAX_WIKI_CACHE:
                _wiki_cache.popitem(last=False)
    return result


def normalize_call_type(raw: str) -> tuple[str, str]:
    low = raw.lower().strip()
    if "alarm" in low:
        return "alarm", "Alarm / Threat"
    if "begging" in low:
        return "begging", "Begging / Food"
    if "flight" in low:
        return "flight", "Flight / Moving"
    if "drum" in low:
        return "drumming", "Drumming / Signal"
    if "song" in low:
        return "song", "Song / Territory"
    if "call" in low:
        return "call", "Normal / Contact Call"
    return "unknown", raw.strip()[:28] or "Call"


def load_ast():
    global _ast_fe, _ast_model
    if _ast_model is not None:
        return
    try:
        from transformers import AutoFeatureExtractor, ASTForAudioClassification
        t0 = time.time()
        print(f"[AST] Loading calibrated AudioSet-527 pre-gate ({AST_MODEL_ID}) ...", flush=True)
        _ast_fe = AutoFeatureExtractor.from_pretrained(AST_MODEL_ID)
        _ast_model = ASTForAudioClassification.from_pretrained(AST_MODEL_ID).to(_device).eval()
        print(f"[AST] READY in {time.time()-t0:.1f}s | {len(_ast_model.config.id2label)} labels", flush=True)
    except Exception as e:
        print(f"[AST] Skipped (load failed: {e})", flush=True)


def load_human_specialists():
    """Load H2 (faster-whisper multilingual) + H3 (SUPERB wav2vec2 SER) on Node A."""
    global _whisper_model, _ser_fe, _ser_model
    if _whisper_model is None:
        try:
            from faster_whisper import WhisperModel
            t0 = time.time()
            print(f"[H2] Loading faster-whisper '{WHISPER_MODEL_SIZE}' on {_device} ...", flush=True)
            _whisper_model = WhisperModel(
                WHISPER_MODEL_SIZE,
                device=_device if _device == "cuda" else "cpu",
                compute_type="float16" if _device == "cuda" else "int8",
            )
            print(f"[H2] READY in {time.time()-t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[H2] Skipped (load failed: {e})", flush=True)
    if _ser_model is None:
        try:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            t0 = time.time()
            print(f"[H3] Loading speech emotion model ({SER_MODEL_ID}) ...", flush=True)
            _ser_fe = AutoFeatureExtractor.from_pretrained(SER_MODEL_ID)
            _ser_model = AutoModelForAudioClassification.from_pretrained(SER_MODEL_ID).to(_device).eval()
            print(f"[H3] READY in {time.time()-t0:.1f}s | labels={_ser_model.config.id2label}", flush=True)
        except Exception as e:
            print(f"[H3] Skipped (load failed: {e})", flush=True)


def run_whisper_human(wav: np.ndarray, sr: int = 16000) -> dict:
    """H2: Multilingual ASR (Tamil, English, 90+ langs) via numpy input (avoids PyAV metadata_errors)."""
    if _whisper_model is None:
        return {"enabled": False, "status": "unavailable", "language": None, "language_prob": 0.0, "text": "", "no_speech_prob": 1.0, "whisper_ms": 0.0}
    y = np.asarray(wav, dtype=np.float32).squeeze()
    if y.size > sr * 10:
        y = y[: sr * 10]
    if sr != 16000:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    if y.size < 8000:
        return {"enabled": True, "status": "uncertain", "language": None, "language_prob": 0.0, "text": "", "no_speech_prob": 1.0, "whisper_ms": 0.0}
    y = _cap_normalize(y)
    t0 = time.perf_counter()
    try:
        with _model_lock:
            segs, info = _whisper_model.transcribe(y, beam_size=1, vad_filter=True)
            segs = list(segs)
    except Exception:
        return {"enabled": True, "status": "error", "language": None, "language_prob": 0.0, "text": "", "no_speech_prob": 1.0, "whisper_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    ms = (time.perf_counter() - t0) * 1000.0
    # Drop hallucinated/repetitive segments via avg_logprob & compression_ratio too
    good_segs = [
        s for s in segs
        if float(getattr(s, "no_speech_prob", 1.0)) <= 0.60
        and float(getattr(s, "avg_logprob", -9.0)) >= -1.0
        and float(getattr(s, "compression_ratio", 9.0)) <= 2.4
        and s.text.strip()
    ]
    txt = " ".join(s.text.strip() for s in good_segs).strip()
    nsp = float(max([s.no_speech_prob for s in segs], default=1.0))
    lp = float(getattr(info, "language_probability", 0.0) or 0.0)
    lang = getattr(info, "language", None)
    if not txt or lp < 0.55:
        return {"enabled": True, "status": "uncertain", "language": lang if lp >= 0.55 else None, "language_prob": round(lp, 3), "text": "", "no_speech_prob": round(nsp, 3), "whisper_ms": round(ms, 1)}
    return {"enabled": True, "status": "ok", "language": lang, "language_prob": round(lp, 3), "text": txt[:280], "no_speech_prob": round(nsp, 3), "whisper_ms": round(ms, 1)}


def run_ser_human(wav: np.ndarray, sr: int = 16000) -> dict:
    """H3: Ranked acted-speech emotion probabilities with honest 'Uncertain' abstention."""
    if _ser_model is None or _ser_fe is None:
        return {"enabled": False, "status": "unavailable", "label": "Unavailable", "scores": [], "ser_ms": 0.0}
    y = np.asarray(wav, dtype=np.float32).squeeze()
    if y.size > sr * 8:
        y = y[: sr * 8]
    if sr != 16000:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    if y.size < 8000:
        return {"enabled": True, "status": "skipped_non_speech", "label": "Not run (clip too short)", "scores": [], "ser_ms": 0.0}
    y = _cap_normalize(y)
    t0 = time.perf_counter()
    try:
        with _model_lock, torch.inference_mode():
            inp = _ser_fe(y, sampling_rate=16000, return_tensors="pt").to(_device)
            probs = torch.softmax(_ser_model(**inp).logits[0], dim=-1).detach().cpu().numpy()
    except Exception:
        return {"enabled": True, "status": "error", "label": "Unavailable (model error)", "scores": [], "ser_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    ms = (time.perf_counter() - t0) * 1000.0
    id2l = _ser_model.config.id2label
    ranked = sorted(
        [{"code": id2l[i], "label": SER_LABELS.get(id2l[i], id2l[i]), "prob": round(float(probs[i]), 3)} for i in range(len(probs))],
        key=lambda x: -x["prob"],
    )
    top1 = ranked[0]["prob"] if ranked else 0.0
    top2 = ranked[1]["prob"] if len(ranked) > 1 else 0.0
    if top1 < 0.60 or (top1 - top2) < 0.18:
        return {"enabled": True, "status": "uncertain", "label": "Uncertain (close scores)", "scores": ranked, "ser_ms": round(ms, 1)}
    return {"enabled": True, "status": "ok", "label": f"{ranked[0]['label']} ({int(top1 * 100)}%)", "scores": ranked, "ser_ms": round(ms, 1)}


def run_ast_mode(wav: np.ndarray, sr: int = 16000, focus: str = "animals") -> dict:
    """Isolated 15 ms AudioSet-527 analyzer tailored per tab so Babies, Animals, and Humans never collide."""
    if _ast_model is None or _ast_fe is None:
        return {"enabled": False, "focus": focus, "tags": [], "category": "unknown", "label": "", "groups": {}, "should_run_naturelm": focus == "animals", "ast_ms": 0.0}
    y_in = np.asarray(wav, dtype=np.float32).squeeze()
    if y_in.size > sr * 10:
        y_in = y_in[: sr * 10]
    if sr != 16000:
        import librosa
        y_in = librosa.resample(y_in, orig_sr=sr, target_sr=16000)
    y = _cap_normalize(y_in)
    if y.size > 16000 * 10:
        y = y[: 16000 * 10]
    t0 = time.perf_counter()
    with _model_lock, torch.inference_mode():
        inp = _ast_fe(y, sampling_rate=16000, return_tensors="pt").to(_device)
        all_probs = torch.sigmoid(_ast_model(**inp).logits[0]).detach().cpu().numpy()
    ast_ms = (time.perf_counter() - t0) * 1000.0
    id2l = _ast_model.config.id2label

    top_idx = np.argsort(all_probs)[::-1][:6]
    tags = [{"label": id2l[int(i)], "prob": round(float(all_probs[int(i)]), 3)} for i in top_idx]

    def _group_max_re(pat: re.Pattern) -> tuple[str, float]:
        best_l, best_p = "", 0.0
        for idx, name in id2l.items():
            if pat.search(name.lower()):
                p = float(all_probs[int(idx)])
                if p > best_p:
                    best_l, best_p = name, p
        return best_l, round(best_p, 3)

    if focus == "babies":
        play_l, play_p = _group_max_re(_BABY_PLAY_RE)
        laugh_l, laugh_p = _group_max_re(_BABY_LAUGH_RE)
        cry_l, cry_p = _group_max_re(_BABY_CRY_RE)
        calm_l, calm_p = _group_max_re(_BABY_BODY_RE)
        speech_l, speech_p = _group_max_re(_BABY_SPEECH_RE)
        groups = {
            "Crying / Distress": {"label": cry_l or "Baby cry / wail", "prob": cry_p},
            "Playful / Baby Laugh": {"label": play_l or "Babbling / Baby laugh", "prob": play_p},
            "General Laughter": {"label": laugh_l or "Laughter / Chuckle", "prob": laugh_p},
            "Body / Breath": {"label": calm_l or "Breathing / Cough", "prob": calm_p},
            "Speech / Talk": {"label": speech_l or "Speech", "prob": speech_p},
        }
        if cry_p >= 0.25 and cry_p >= play_p:
            cat, label = "Crying / Distress", f"Possible crying / distress ({int(cry_p*100)}%)"
        elif play_p >= 0.25:
            cat, label = "Playful / Baby Laugh", f"Playful / {play_l} ({int(play_p*100)}%)"
        elif laugh_p >= 0.30:
            cat, label = "General Laughter", f"Laughter ({laugh_l} {int(laugh_p*100)}%)"
        else:
            top_group = max(groups.items(), key=lambda kv: kv[1]["prob"])
            cat = "baby_quiet" if top_group[1]["prob"] < 0.15 else top_group[0]
            label = "Quiet / unclear infant sound" if top_group[1]["prob"] < 0.15 else f"{top_group[0]} ({top_group[1]['label']})"
        return {"enabled": True, "focus": "babies", "tags": tags, "category": cat, "label": label, "groups": groups, "should_run_naturelm": False, "ast_ms": round(ast_ms, 1)}

    if focus == "humans":
        sp_l, sp_p = _group_max_re(re.compile(r"\b(speech|conversation|narration|monologue|whisper|whispering|shout|yell|screaming)\b"))
        adult_sp_l, adult_sp_p = _group_max_re(_HUMAN_ADULT_SPEECH_RE)
        _, conflict_p = _group_max_re(_HUMAN_NON_SPEECH_CONFLICT_RE)
        ex_l, ex_p = _group_max_re(re.compile(r"\b(laughter|giggle|chuckle|snicker|chortle|singing|humming|whistling|cough|sneeze|snort)\b"))
        mimic_l, mimic_p = _group_max_re(_MIMIC_RE)
        bg_l, bg_p = _group_max_re(_NON_ANIMAL_RE)
        groups = {
            "Voice / Speech": {"label": sp_l or "Speech", "prob": sp_p},
            "Expression": {"label": ex_l or "Laugh / Sing / Whistle", "prob": ex_p},
            "Animal-Like Sound": {"label": mimic_l or "Meow / Bark / Bird", "prob": mimic_p},
            "Music / Background": {"label": bg_l or "Music / Noise", "prob": bg_p},
        }
        label = f"{tags[0]['label']} ({int(tags[0]['prob']*100)}%)" if tags and tags[0]["prob"] >= 0.12 else "Quiet / unclear"
        return {
            "enabled": True,
            "focus": "humans",
            "tags": tags,
            "category": "human_mode",
            "label": label,
            "groups": groups,
            "human_gates": {
                "adult_speech_prob": adult_sp_p,
                "bg_prob": bg_p,
                "mimic_prob": mimic_p,
                "non_speech_conflict_prob": conflict_p,
            },
            "should_run_naturelm": False,
            "ast_ms": round(ast_ms, 1),
        }

    # focus == "animals": word-boundary AudioSet cross-check (never matches "Crowd" as "crow"!)
    animal_l, animal_p = _group_max_re(_ANIMAL_RE)
    non_l, non_p = _group_max_re(_NON_ANIMAL_RE)
    strong_human_l, strong_human_p = _group_max_re(re.compile(r"\b(speech|narration|monologue|crowd|baby cry|infant cry)\b"))
    groups = {
        "Wildlife / Animal": {"label": animal_l or "Animal", "prob": animal_p},
        "Non-Animal Noise": {"label": non_l or "Music / Vehicle / Wind", "prob": non_p},
    }
    if strong_human_p >= 0.40 and animal_p < 0.15:
        return {"enabled": True, "focus": "animals", "tags": tags, "category": "non_animal", "label": f"Human sound: {strong_human_l}", "groups": groups, "should_run_naturelm": False, "ast_ms": round(ast_ms, 1)}
    if non_p >= 0.25 and animal_p < 0.20:
        return {"enabled": True, "focus": "animals", "tags": tags, "category": "non_animal", "label": f"Non-animal: {non_l}", "groups": groups, "should_run_naturelm": False, "ast_ms": round(ast_ms, 1)}
    return {
        "enabled": True,
        "focus": "animals",
        "tags": tags,
        "category": "animal" if animal_p >= 0.20 else "uncertain",
        "label": animal_l if animal_p >= 0.20 else (tags[0]["label"] if tags else ""),
        "animal_prob": animal_p,
        "groups": groups,
        "should_run_naturelm": True,
        "ast_ms": round(ast_ms, 1),
    }


# Broad family cross-check: if AST strongly identifies a specific family (e.g. Crow 84%, Frog 95%, Cat 73%),
# reject wildly contradicting NatureLM guesses (e.g. Crow -> Hummingbird!) or fall back cleanly to AST!
AST_FAMILY_COMPAT = {
    "crow": ("crow", "raven", "corvus", "jackdaw", "magpie", "rook"),
    "caw": ("crow", "raven", "corvus", "jackdaw", "magpie", "rook"),
    "frog": ("frog", "treefrog", "toad", "peeper", "bullfrog"),
    "croak": ("frog", "treefrog", "toad", "peeper", "bullfrog"),
    "cat": ("cat", "kitten", "felis"),
    "meow": ("cat", "kitten", "felis"),
    "dog": ("dog", "wolf", "coyote", "fox", "jackal", "canis", "pup"),
    "bark": ("dog", "wolf", "coyote", "fox", "jackal", "canis", "pup"),
    "rooster": ("rooster", "chicken", "junglefowl", "fowl"),
    "crowing": ("rooster", "chicken", "junglefowl", "fowl"),
}


def reconcile_animal_id(raw_sp: str, conf_info: dict, ast_info: dict, min_conf: float) -> tuple[bool, str, bool, str, str]:
    """Return (detected, species, low_conf, note, id_source) using word-boundary AST family cross-check."""
    strong_ast = None
    for t in (ast_info.get("tags") or []):
        tl = t["label"].lower()
        if t["prob"] >= 0.65:
            for key, compat in AST_FAMILY_COMPAT.items():
                if re.search(rf"\b{re.escape(key)}\b", tl):
                    display = {"caw": "Crow", "croak": "Frog", "meow": "Cat", "bark": "Dog", "crowing": "Rooster"}.get(key, key.title())
                    strong_ast = (display, t["prob"], compat)
                    break
        if strong_ast:
            break

    low_sp = raw_sp.lower()
    if strong_ast:
        ast_name, ast_prob, compat = strong_ast
        # Word-boundary match prevents "crow" matching "crowned sparrow" or "cat" matching "catbird"!
        if conf_info["min_prob"] >= min_conf and any(re.search(rf"\b{re.escape(c)}\b", low_sp) for c in compat):
            return True, raw_sp, False, "", "naturelm"
        # Disagreed or unsure -> honest AudioSet broad family fallback
        return True, ast_name, False, f"Broad ID from AudioSet ({int(ast_prob*100)}%)", "audioset_fallback"

    if is_noise_caption(raw_sp):
        return False, "", False, "No animal detected", "none"
    if conf_info["min_prob"] < min_conf:
        return False, "", True, f"Unsure ({int(conf_info['min_prob']*100)}% < {int(min_conf*100)}% min score) — stayed silent", "none"
    return True, raw_sp, False, "", "naturelm"


def load_naturelm():
    global _nature_model, _nature_cfg
    if _nature_model is not None:
        return
    import transformers
    from NatureLM.models import NatureLM
    from safetensors.torch import load_file

    # unsloth/Meta-Llama-3.1-8B-Instruct ships tokenizer.json (fast) without tokenizer.model
    _orig_auto_tok = transformers.AutoTokenizer.from_pretrained
    def _fast_auto_tok(pretrained_model_name_or_path, *args, **kwargs):
        kwargs["use_fast"] = True
        return _orig_auto_tok(pretrained_model_name_or_path, *args, **kwargs)
    transformers.AutoTokenizer.from_pretrained = _fast_auto_tok

    # Skip slow 4096x4096 CPU covariance computation (safely overwritten by safetensors)
    _orig_resize = transformers.PreTrainedModel.resize_token_embeddings
    def _fast_resize(self, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
        return _orig_resize(self, new_num_tokens=new_num_tokens, pad_to_multiple_of=pad_to_multiple_of, mean_resizing=False)
    transformers.PreTrainedModel.resize_token_embeddings = _fast_resize

    with open(f"{ESP_DIR}/config.json", "r") as f:
        cfg = json.load(f)

    t0 = time.time()
    print(f"[NatureLM] Initializing with local Llama-3.1-8B on {_device} ...", flush=True)
    model = NatureLM(
        llama_path=LLAMA_DIR,
        beats_path=None,
        beats_cfg=cfg["beats_cfg"],
        freeze_beats=cfg.get("freeze_beats", True),
        use_audio_Qformer=cfg.get("use_audio_Qformer", True),
        max_pooling=cfg.get("max_pooling", False),
        num_audio_query_token=cfg.get("num_audio_query_token", 1),
        freeze_audio_QFormer=cfg.get("freeze_audio_QFormer", False),
        window_level_Qformer=cfg.get("window_level_Qformer", True),
        second_per_window=cfg.get("second_per_window", 0.333333),
        second_stride=cfg.get("second_stride", 0.333333),
        downsample_factor=cfg.get("downsample_factor", 8),
        audio_llama_proj_model=None,
        freeze_audio_llama_proj=cfg.get("freeze_audio_llama_proj", False),
        lora=cfg.get("lora", True),
        lora_rank=cfg.get("lora_rank", 32),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.1),
        flash_attn="eager",
        prompt_template=cfg.get("prompt_template", "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
        max_txt_len=cfg.get("max_txt_len", 160),
        end_sym=cfg.get("end_sym", "<|end_of_text|>"),
        device=_device,
    )
    state = load_file(f"{ESP_DIR}/model.safetensors", device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[NatureLM] Weights loaded: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)

    model.llama_tokenizer.pad_token_id = model.llama_tokenizer.eos_token_id
    model.llama_model.generation_config.pad_token_id = model.llama_tokenizer.pad_token_id
    model = model.to(_device).eval()
    _nature_model = model
    _nature_cfg = cfg
    vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
    print(f"[NatureLM] READY in {time.time()-t0:.1f}s | VRAM={vram_mb:.0f} MiB", flush=True)


def run_naturelm_inference(wav: np.ndarray, sr: int, prompt: str, max_new_tokens: int = 80, return_conf: bool = False):
    global _nature_model, _nature_cfg
    from types import SimpleNamespace

    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)

    wav = _cap_normalize(np.asarray(wav, dtype=np.float32).squeeze())
    max_len = 16000 * 10
    if wav.size > max_len:
        wav = wav[:max_len]
    if wav.size < max_len:
        wav = np.pad(wav, (0, max_len - wav.size))
    wav = np.clip(wav, -1.0, 1.0)

    tpl = _nature_cfg.get("prompt_template", "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    full_prompt = tpl.format(f"<Audio><AudioHere></Audio> {prompt}")

    raw_wav = torch.from_numpy(wav).unsqueeze(0).to(_device, dtype=torch.float32)
    samples = {
        "raw_wav": raw_wav,
        "padding_mask": torch.zeros_like(raw_wav, dtype=torch.bool, device=_device),
        "audio_chunk_sizes": 1,
        "prompt": full_prompt,
    }
    if not return_conf:
        gen_cfg = SimpleNamespace(
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            min_length=1,
            temperature=0.1,
            repetition_penalty=1.0,
            length_penalty=1.0,
            merging_alpha=1.0,
        )
        with _model_lock, torch.inference_mode():
            text = _nature_model.generate(samples, generate_cfg=gen_cfg, prompts=[full_prompt])
        out = str(text[0]).strip() if isinstance(text, (list, tuple)) else str(text).strip()
        for stop_tok in ("<|eot_id|>", "<|end_of_text|>"):
            if stop_tok in out:
                out = out.split(stop_tok, 1)[0].strip()
        return out

    # Exact weakest-token softmax score from Llama-3.1-8B logits (Llama-3.1 stop IDs: 128001, 128009)
    from transformers import StoppingCriteriaList
    from NatureLM.models.utils import StoppingCriteriaSub

    with _model_lock, torch.inference_mode():
        audio_embeds, audio_atts = _nature_model.encode_audio(raw_wav, audio_padding_mask=samples["padding_mask"])
        audio_embeds, audio_atts = _nature_model.prompt_wrap(
            list(torch.split(audio_embeds, 1, dim=0)),
            list(torch.split(audio_atts, 1, dim=0)),
            [full_prompt],
        )
        bos = torch.ones([1, 1], dtype=torch.int32, device=audio_embeds.device) * _nature_model.llama_tokenizer.bos_token_id
        embeds = torch.cat([_nature_model.llama_embed_tokens(bos), audio_embeds], dim=1)
        attns = torch.cat([audio_atts[:, :1], audio_atts], dim=1).long()
        eos_id = _nature_model.llama_tokenizer.eos_token_id
        stop_ids = [torch.tensor([128001], device=audio_embeds.device), torch.tensor([128009], device=audio_embeds.device)]
        if eos_id not in (128001, 128009):
            stop_ids.append(torch.tensor([eos_id], device=audio_embeds.device))
        stopping = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_ids)])
        with torch.autocast(_nature_model.device.type, dtype=torch.bfloat16):
            gen_out = _nature_model.llama_model.generate(
                inputs_embeds=embeds.bfloat16(),
                max_new_tokens=max_new_tokens,
                stopping_criteria=stopping,
                num_beams=1,
                do_sample=False,
                min_length=1,
                repetition_penalty=1.0,
                length_penalty=1.0,
                attention_mask=attns,
                return_dict_in_generate=True,
                output_scores=True,
            )
        seq = gen_out.sequences[0]
        scores = gen_out.scores
        gen_toks = seq[-len(scores) :] if scores else seq[:0]
        probs = []
        valid_ids = []
        for step_idx, sc in enumerate(scores):
            tok_id = int(gen_toks[step_idx].item())
            if tok_id in (eos_id, 128001, 128009):
                break
            tok_str = _nature_model.llama_tokenizer.decode([tok_id], skip_special_tokens=True)
            lp = torch.log_softmax(sc[0].float(), dim=-1)
            valid_ids.append(tok_id)
            if tok_str.strip(" ."):
                probs.append(float(torch.exp(lp[tok_id]).item()))
        raw_text = _nature_model.llama_tokenizer.decode(valid_ids, skip_special_tokens=True).strip(" .")
        for stop_tok in ("<|eot_id|>", "<|end_of_text|>"):
            if stop_tok in raw_text:
                raw_text = raw_text.split(stop_tok, 1)[0].strip(" .")
        if probs:
            geo_mean = float(np.exp(np.mean(np.log(np.maximum(probs, 1e-8)))))
            min_p = float(np.min(probs))
            first_p = float(probs[0])
        else:
            geo_mean, min_p, first_p = 0.0, 0.0, 0.0
    return raw_text, {"conf": round(geo_mean, 3), "min_prob": round(min_p, 3), "first_prob": round(first_p, 3)}


def _saved_bytes() -> int:
    return sum(p.stat().st_size for p in DATA_DIR.glob("call_*.wav") if p.exists())


def save_clip_wav(wav: np.ndarray, sr: int, meta: dict) -> str | None:
    if count_saved_clips() >= MAX_SAVED_CLIPS or _saved_bytes() >= MAX_SAVED_BYTES:
        return None
    y = np.asarray(wav, dtype=np.float32).squeeze()
    if sr != 16000:
        import librosa
        y = librosa.resample(y[: sr * 10], orig_sr=sr, target_sr=16000)
        sr = 16000
    y = y[: sr * 10]
    fname = f"call_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.wav"
    fpath = DATA_DIR / fname
    pcm16 = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(fpath), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    row = {"file": fname, "sr": sr, "dur_s": round(y.size / sr, 2), **meta}
    with open(META_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return fname


def count_saved_clips() -> int:
    return sum(1 for _ in DATA_DIR.glob("call_*.wav"))


def _load_test_manifest() -> list[dict]:
    if not TEST_MANIFEST.exists():
        return []
    return json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))


def _read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
        sw = wf.getsampwidth()
    if sw == 2:
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, sr
    return np.frombuffer(raw, dtype=np.float32).copy(), sr


def _score_test(item: dict, detected: bool, skipped: bool, species: str, caption: str) -> str:
    if item.get("category") == "Noise Control":
        return "blocked_correctly" if (skipped or not detected) else "false_positive"
    if skipped or not detected:
        return "missed_gate"
    sp_low = species.lower().strip()
    if not sp_low:
        return "wrong_species"
    label_low = (item.get("label") or "").lower().strip()
    if label_low and (sp_low in label_low or label_low in sp_low):
        return "correct"
    for kw in item.get("match_keywords", []):
        kwl = kw.lower().strip()
        if not kwl or kwl in _GENERIC_NAME_WORDS:
            continue
        if re.search(rf"\b{re.escape(kwl)}\b", sp_low):
            return "correct"
    return "wrong_species"


def _run_eval_on_wav(wav: np.ndarray, sr: int, item: dict, audio_url: str, min_conf: float = DEFAULT_MIN_PROB) -> dict:
    return _run_queued_sync(
        "test-lab",
        {"wav": wav, "sample_rate": sr, "focus": "animals", "mode": "full", "min_conf": min_conf, "stateless": True, "item": item, "audio_url": audio_url},
        priority=1,
        timeout_s=45.0,
    )


def _fetch_random_inaturalist(taxon: str, min_conf: float) -> dict:
    import librosa, soundfile as sf
    _cleanup_old_tmp()
    headers = {"User-Agent": "Clover-Wildlife-Listener/1.0"}
    params = {"sounds": "true", "quality_grade": "research", "per_page": "12", "order": "desc"}
    # Sample across both popular and recent pages to broaden species coverage
    if taxon in ("Aves", "Mammalia", "Amphibia", "Insecta", "Reptilia"):
        params["iconic_taxa"] = taxon
        params["order_by"] = random.choice(["created_at", "votes"])
        params["page"] = str(random.randint(1, 60))
    elif taxon == "india":
        params["place_id"] = "6681"
        params["order_by"] = "created_at"
        params["page"] = str(random.randint(1, 50))
    else:
        params["order_by"] = random.choice(["created_at", "votes"])
        params["page"] = str(random.randint(1, 300))

    api_url = f"https://api.inaturalist.org/v1/observations?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(urllib.request.Request(api_url, headers=headers), timeout=12) as r:
        obs_list = json.loads(r.read().decode("utf-8")).get("results", [])

    random.shuffle(obs_list)
    deadline = time.monotonic() + 20.0
    for obs in obs_list:
        if time.monotonic() > deadline:
            break
        tx = obs.get("taxon") or {}
        cname = tx.get("preferred_common_name") or tx.get("name")
        sounds = obs.get("sounds") or []
        if not cname or not sounds:
            continue
        furl = sounds[0].get("file_url") or ""
        if not _is_safe_https_url(furl, ALLOWED_AUDIO_HOSTS):
            continue
        ext = os.path.splitext(urllib.parse.urlparse(furl).path)[1].lower()
        if ext not in ALLOWED_EXTS:
            ext = ".mp3"
        tmp_path = None
        try:
            raw_bytes = _safe_download_bytes(furl, ALLOWED_AUDIO_HOSTS, max_bytes=8_000_000, timeout=12)
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tmp_path = tf.name
                tf.write(raw_bytes)
            y, _ = librosa.load(tmp_path, sr=16000, mono=True, duration=12.0)
            if y.size < 16000 * 1.2:
                continue
            y = _pick_loudest_window(y, sr=16000, max_s=6)
            y = _cap_normalize(y)
            clip_uid = uuid.uuid4().hex[:12]
            sf.write(str(TEST_TMP_DIR / f"{clip_uid}.wav"), y, 16000, subtype="PCM_16")
            photos = obs.get("photos") or []
            photo_url = photos[0].get("url", "").replace("square", "medium") if photos else None
            if photo_url and not photo_url.startswith("https://"):
                photo_url = None
            distinctive = [w for w in cname.lower().split() if len(w) >= 4 and w not in _GENERIC_NAME_WORDS]
            item = {
                "id": clip_uid,
                "label": cname,
                "scientific": tx.get("name") or "",
                "category": tx.get("iconic_taxon_name") or "Wildlife",
                "place": (obs.get("place_guess") or "Unknown location")[:60],
                "source": f"iNaturalist #{obs.get('id')}",
                "truth_photo": photo_url,
                "obs_url": f"https://www.inaturalist.org/observations/{obs.get('id')}",
                "match_keywords": [cname.lower()] + distinctive,
            }
            return _run_eval_on_wav(y, 16000, item, f"/api/test_tmp/{clip_uid}", min_conf=min_conf)
        except Exception:
            continue
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
    raise HTTPException(502, "No playable recording found on this try — tap again.")


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(UI_HTML)


@app.get("/static/clover-gates.wasm")
async def serve_clover_wasm():
    wpath = Path(__file__).with_name("static") / "clover-gates.wasm"
    if not wpath.exists():
        raise HTTPException(404, "WASM edge gate not installed")
    return FileResponse(str(wpath), media_type="application/wasm", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/health")
async def health():
    vram = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
    dev_used, dev_total = 0.0, 0.0
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        dev_used = (total_b - free_b) / 1e6
        dev_total = total_b / 1e6
    return {
        "ok": True,
        "model_loaded": _nature_model is not None,
        "whisper_loaded": _whisper_model is not None,
        "ser_loaded": _ser_model is not None,
        "device": _device,
        "vram_mb": round(vram, 1),
        "vram_device_used_mb": round(dev_used, 1),
        "vram_device_total_mb": round(dev_total, 1),
        "saved_clips": count_saved_clips(),
    }


def _unlink_quiet(path: str):
    try:
        if path and os.path.exists(path):
            os.unlink(path)
    except Exception:
        pass


@app.get("/dataset.zip")
def download_dataset(req: Request):
    # Protect raw saved recordings from public scraping unless explicitly opted in; always unlink temp ZIP!
    if not PUBLIC_DATASET_ENABLED:
        _require_private_or_key(req)
    tf = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    zpath = tf.name
    tf.close()
    try:
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
            if META_LOG.exists():
                zf.write(META_LOG, arcname="clips.jsonl")
            for p in sorted(DATA_DIR.glob("call_*.wav")):
                zf.write(p, arcname=p.name)
    except Exception:
        _unlink_quiet(zpath)
        raise HTTPException(500, "Failed to package dataset")
    return FileResponse(
        zpath,
        media_type="application/zip",
        filename="wildlife_dataset.zip",
        headers={"Cache-Control": "no-store, private"},
        background=BackgroundTask(_unlink_quiet, zpath),
    )


@app.post("/reset_callers")
async def reset_callers(req: Request):
    _check_rate(req, "reset", 15)
    body = await _read_json_dict(req)
    sid = body.get("session_id")
    if not isinstance(sid, str) or not sid.strip():
        raise HTTPException(400, "session_id required")
    sid = sid.strip()[:64]
    _floor_store.reset_key("ui", sid)
    _caller_store.reset_key("ui", sid)
    return {"ok": True}


# --- PRIVATE AGENT QUEUE API (loopback/SSH or X-Clover-Key only!) ---
@app.post("/v1/jobs", status_code=202)
async def v1_submit_job(req: Request):
    caller_id = _require_private_or_key(req)
    body = await _read_json_dict(req)
    has_pcm = bool(body.get("pcm_f32_b64"))
    has_clip = bool(body.get("clip_id"))
    if has_pcm == has_clip:
        raise HTTPException(400, {"code": "INVALID_AUDIO", "message": "Provide exactly one of pcm_f32_b64 or clip_id", "retryable": False})

    focus = body.get("focus", "animals")
    if focus not in ("animals", "babies", "humans"):
        raise HTTPException(400, {"code": "INVALID_AUDIO", "message": "Invalid focus", "retryable": False})

    if has_clip:
        fpath = _resolve_clip_path(str(body["clip_id"]))
        wav, sr = _read_wav_f32(fpath)
    else:
        pcm_b64 = body["pcm_f32_b64"]
        if not isinstance(pcm_b64, str) or len(pcm_b64) > (MAX_ANALYZE_PCM_BYTES * 4 // 3 + 16):
            raise HTTPException(413, {"code": "CLIP_TOO_LONG", "message": "Audio payload too large", "retryable": False})
        sr = int(body.get("sample_rate", 16000))
        if not (8000 <= sr <= 96000):
            raise HTTPException(400, {"code": "INVALID_AUDIO", "message": "sample_rate out of bounds", "retryable": False})
        try:
            raw = base64.b64decode(pcm_b64, validate=True)
        except Exception:
            raise HTTPException(400, {"code": "INVALID_AUDIO", "message": "Invalid base64 audio", "retryable": False})
        if len(raw) == 0 or len(raw) > MAX_ANALYZE_PCM_BYTES or (len(raw) % 4 != 0):
            raise HTTPException(400, {"code": "INVALID_AUDIO", "message": "Invalid PCM length", "retryable": False})
        wav = np.frombuffer(raw, dtype=np.float32).copy()
        if not np.all(np.isfinite(wav)):
            raise HTTPException(400, {"code": "INVALID_AUDIO", "message": "Audio contains NaN/Inf", "retryable": False})

    if wav.size / max(1, sr) > 25.0:
        raise HTTPException(413, {"code": "CLIP_TOO_LONG", "message": "Audio duration exceeds 25s", "retryable": False})

    prio = int(body.get("priority", 1))
    if prio not in (0, 1):
        raise HTTPException(400, {"code": "PRIORITY_FORBIDDEN", "message": "priority must be 0 or 1", "retryable": False})

    q = _get_queue()
    try:
        job, pos, deduped = q.submit(
            caller_id,
            {
                "wav": wav,
                "sample_rate": sr,
                "focus": focus,
                "mode": "species" if body.get("mode") == "species" else "full",
                "min_conf": _bounded_float(body.get("min_conf"), DEFAULT_MIN_PROB, 0.0, 0.99, "min_conf"),
                "stateless": not bool(body.get("session_id")),
                "save_active": False,
            },
            priority=prio,
            session_id=body.get("session_id"),
            idempotency_key=body.get("idempotency_key"),
            timeout_s=_bounded_float(body.get("timeout_ms"), 30000.0, 1000.0, 60000.0, "timeout_ms") / 1000.0,
        )
    except QueueFullError as e:
        raise HTTPException(429, {"code": "QUEUE_FULL", "message": str(e), "retryable": True}, headers={"Retry-After": str(e.retry_after_s)})

    return {"job_id": job.job_id, "status": job.status, "priority": job.priority, "position": pos, "deduped": deduped}


@app.get("/v1/jobs/{job_id}")
async def v1_get_job(job_id: str, req: Request):
    caller_id = _require_private_or_key(req)
    j = _get_queue().get_job(job_id, caller_id)
    if j is None:
        raise HTTPException(404, "Job not found")
    return j.to_public_dict()


@app.get("/v1/jobs")
async def v1_list_jobs(req: Request, status: str | None = None):
    caller_id = _require_private_or_key(req)
    return {"jobs": _get_queue().list_jobs(caller_id, status=status)}


@app.delete("/v1/jobs/{job_id}")
async def v1_cancel_job(job_id: str, req: Request):
    caller_id = _require_private_or_key(req)
    j = _get_queue().cancel_job(job_id, caller_id)
    if j is None:
        raise HTTPException(404, "Job not found")
    return j.to_public_dict()


@app.get("/v1/metrics")
async def v1_metrics(req: Request):
    _require_private_or_key(req)
    m = _get_queue().metrics()
    m["vram_allocated_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    m["vram_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        m["vram_device_used_mb"] = round((total_b - free_b) / 1e6, 1)
        m["vram_device_total_mb"] = round(total_b / 1e6, 1)
    m["active_sessions"] = len(_floor_store)
    return m


@app.get("/api/demo_clips")
async def demo_clips(req: Request):
    _check_rate(req, "demo_list", 60)
    out: dict[str, list[dict[str, str]]] = {"animals": [], "babies": [], "humans": []}
    for demo_id, (_subdir, _filename, label, focus) in DEMO_CLIPS.items():
        if focus not in out:
            continue
        if _resolve_demo_path(demo_id) is not None:
            out[focus].append({"id": demo_id, "label": label})
    return out


@app.get("/api/demo_audio/{demo_id}")
async def demo_audio(demo_id: str, req: Request):
    _check_rate(req, "demo", 40)
    if demo_id not in DEMO_CLIPS:
        raise HTTPException(404, "Unknown demo clip")
    fpath = _resolve_demo_path(demo_id)
    if fpath is None:
        raise HTTPException(404, "Demo clip not available")
    return FileResponse(str(fpath), media_type="audio/wav", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/test_samples")
async def test_samples():
    items = _load_test_manifest()
    return {"samples": items, "count": len(items)}


@app.get("/api/test_audio/{clip_id}")
async def test_audio(clip_id: str):
    fpath = _resolve_clip_path(clip_id)
    return FileResponse(str(fpath), media_type="audio/wav")


@app.get("/api/test_tmp/{clip_uid}")
async def test_tmp_audio(clip_uid: str):
    if not _TMP_UID_RE.match(clip_uid or ""):
        raise HTTPException(400, "Invalid clip id")
    root = TEST_TMP_DIR.resolve()
    fpath = (TEST_TMP_DIR / f"{clip_uid}.wav").resolve()
    if not fpath.is_relative_to(root) or not fpath.exists():
        raise HTTPException(404, "Clip expired")
    return FileResponse(str(fpath), media_type="audio/wav")


@app.post("/api/test_random_web")
async def test_random_web(req: Request):
    _check_rate(req, "random_web", 12)
    body = await _read_json_dict(req)
    taxon = str(body.get("taxon", "any"))
    min_conf = _bounded_float(body.get("min_conf"), DEFAULT_MIN_PROB, 0.30, 0.99, "min_conf")
    try:
        res = await asyncio.to_thread(_fetch_random_inaturalist, taxon, min_conf)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(502, "Failed to fetch live wildlife recording.")
    return JSONResponse(res)


@app.post("/api/test_upload")
async def test_upload(req: Request, file: UploadFile = File(...), min_conf: float = Form(DEFAULT_MIN_PROB)):
    _check_rate(req, "upload", 10)
    import librosa, soundfile as sf
    _cleanup_old_tmp()
    ext = os.path.splitext(file.filename or "clip.wav")[1].lower()
    if ext not in ALLOWED_EXTS:
        ext = ".wav"
    buf = bytearray()
    while True:
        chunk = await file.read(1024 * 512)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File too large (max 15 MB)")
    if not buf:
        raise HTTPException(400, "Empty audio file")
    min_conf = _bounded_float(min_conf, DEFAULT_MIN_PROB, 0.30, 0.99, "min_conf")

    def _process():
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tmp_path = tf.name
                tf.write(buf)
            try:
                y, _ = librosa.load(tmp_path, sr=16000, mono=True, duration=12.0)
            except Exception:
                raise HTTPException(400, "Could not decode audio file (unsupported or corrupted)")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
        if y.size < 16000 * 0.5 or not np.all(np.isfinite(y)):
            raise HTTPException(400, "Audio clip is too short (< 0.5s) or invalid")
        y = y[: 16000 * 10]
        clip_uid = uuid.uuid4().hex[:12]
        sf.write(str(TEST_TMP_DIR / f"{clip_uid}.wav"), y, 16000, subtype="PCM_16")
        item = {"id": clip_uid, "label": "", "category": "Uploaded Audio", "source": "Local file", "match_keywords": []}
        return _run_eval_on_wav(y, 16000, item, f"/api/test_tmp/{clip_uid}", min_conf=min_conf)

    return JSONResponse(await asyncio.to_thread(_process))


@app.post("/api/test_run")
async def test_run(req: Request):
    _check_rate(req, "test_run", 30)
    body = await _read_json_dict(req)
    items = _load_test_manifest()
    if not items:
        raise HTTPException(404, "No test clips installed")
    clip_id = body.get("id")
    item = random.choice(items) if (body.get("random") or not clip_id) else next((x for x in items if x["id"] == clip_id), None)
    if item is None:
        raise HTTPException(404, "Unknown clip")
    min_conf = _bounded_float(body.get("min_conf"), DEFAULT_MIN_PROB, 0.30, 0.99, "min_conf")
    fpath = _resolve_clip_path(str(item["id"]))
    wav, sr = _read_wav_f32(fpath)
    res = await asyncio.to_thread(_run_eval_on_wav, wav, sr, item, f"/api/test_audio/{item['id']}", min_conf)
    return JSONResponse(res)


@app.post("/analyze")
async def analyze(req: Request):
    _check_rate(req, "analyze", 36)
    body = await _read_json_dict(req)
    pcm_b64 = body.get("pcm_f32_b64", "")
    if not isinstance(pcm_b64, str) or len(pcm_b64) > (MAX_ANALYZE_PCM_BYTES * 4 // 3 + 16):
        raise HTTPException(413, "Audio chunk too large")
    try:
        sr = int(body.get("sample_rate", 16000))
    except Exception:
        raise HTTPException(400, "Invalid sample_rate")
    if not (8000 <= sr <= 96000):
        raise HTTPException(400, "sample_rate out of bounds")

    focus = body.get("focus", "animals")
    if focus not in ("animals", "babies", "humans"):
        focus = "animals"
    mode = "species" if body.get("mode") == "species" else "full"
    thresh_db = _bounded_float(body.get("thresh_db"), -42.0, -80.0, -5.0, "thresh_db")
    min_snr_db = _bounded_float(body.get("min_snr_db"), 6.0, 0.0, 30.0, "min_snr_db")
    min_tonality = _bounded_float(body.get("min_tonality"), 0.94, 0.0, 0.999, "min_tonality")
    min_peak_ratio = _bounded_float(body.get("min_peak_ratio"), 1500.0, 10.0, 100000.0, "min_peak_ratio")
    min_conf = _bounded_float(body.get("min_conf"), DEFAULT_MIN_PROB, 0.30, 0.99, "min_conf")
    save_active = bool(body.get("save_active", False))

    try:
        raw = base64.b64decode(pcm_b64, validate=True)
    except Exception:
        raise HTTPException(400, "Invalid base64 audio")
    if len(raw) == 0 or len(raw) > MAX_ANALYZE_PCM_BYTES or (len(raw) % 4 != 0):
        raise HTTPException(400, "Invalid PCM length")
    wav = np.frombuffer(raw, dtype=np.float32).copy()
    if not np.all(np.isfinite(wav)):
        raise HTTPException(400, "Audio contains NaN/Inf")
    if wav.size / max(1, sr) > 25.0:
        raise HTTPException(413, "Audio duration exceeds 25s")

    # Public /analyze is ALWAYS server-forced P0 (ignores any client priority field!)
    session_id = str(body.get("session_id", "default"))[:64]
    payload = {
        "wav": wav,
        "sample_rate": sr,
        "focus": focus,
        "mode": mode,
        "thresh_db": thresh_db,
        "min_snr_db": min_snr_db,
        "min_tonality": min_tonality,
        "min_peak_ratio": min_peak_ratio,
        "min_conf": min_conf,
        "save_active": save_active,
        "stateless": False,
    }
    return JSONResponse(await asyncio.to_thread(_run_queued_sync, "ui", payload, priority=0, session_id=session_id, timeout_s=30.0))


if __name__ == "__main__":
    _acquire_single_worker_lock()
    load_ast()
    load_human_specialists()
    load_naturelm()
    _get_queue()
    uvicorn.run(app, host=os.environ.get("CLOVER_BIND_HOST", "127.0.0.1"), port=int(os.environ.get("CLOVER_PORT", "8080")), workers=1, log_level="warning")
