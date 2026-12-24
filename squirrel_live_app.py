#!/usr/bin/env python3
"""
Live Wildlife Bioacoustic Server (NatureLM-audio + 0B Wind/Noise Gate)

Fixes real-world field false positives:
  1. Adaptive ambient noise floor + SNR gate (no single-blip wind bypass!)
  2. Spectral flatness / tonality check (wind/hiss/rain is broadband flat;
     bird, squirrel, frog, and mammal calls are tonal peaks)
  3. Capped normalization (never amplifies quiet wind hiss to full volume)
  4. Non-leading default prompt allowing honest "Background noise only" answers
  5. Optional Caller A / B grouping (purely pitch + loudness clustering)

Loads EarthSpeciesProject/NatureLM-audio + local ungated Llama-3.1-8B-Instruct
on RTX 3090.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave
import zipfile
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
import uvicorn

sys.path.insert(0, "/root/NatureLM-audio")

ESP_DIR = "/dev/shm/naturelm_models/esp"
LLAMA_DIR = "/dev/shm/naturelm_models/llama31"
DATA_DIR = Path("/root/squirrel_dataset")
DATA_DIR.mkdir(parents=True, exist_ok=True)
TEST_CLIPS_DIR = Path("/root/squirrel-live/test_clips")
TEST_MANIFEST = TEST_CLIPS_DIR / "manifest.json"
META_LOG = DATA_DIR / "clips.jsonl"
UI_HTML = Path(__file__).with_name("index.html").read_text(encoding="utf-8")

DEFAULT_PROMPT = "What is the common name for the focal species in the audio? Answer:"

app = FastAPI()
_model_lock = threading.Lock()
_nature_model = None
_nature_cfg = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


# Adaptive ambient noise floor tracker (learns wind/traffic level automatically!)
class AmbientFloorTracker:
    def __init__(self):
        self.floor_db = -50.0
        self.initialized = False

    def update_and_snr(self, rms_db: float, is_tonal: bool) -> tuple[float, float]:
        if not self.initialized:
            self.floor_db = rms_db
            self.initialized = True
            return self.floor_db, 0.0
        snr_db = rms_db - self.floor_db
        # Follow noise DOWN quickly, UP slowly — and never absorb loud tonal calls into the floor
        if rms_db < self.floor_db:
            self.floor_db = 0.65 * self.floor_db + 0.35 * rms_db
        elif not is_tonal and snr_db < 12.0:
            self.floor_db = 0.92 * self.floor_db + 0.08 * rms_db
        return self.floor_db, snr_db

    def reset(self):
        self.floor_db = -50.0
        self.initialized = False


# Lightweight online 2-caller pitch/loudness tracker (not individual ID by NatureLM)
class OnlineCallerTracker:
    def __init__(self):
        self.centers = []
        self.counts = []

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


_floor = AmbientFloorTracker()
_tracker = OnlineCallerTracker()
_wiki_cache: dict[str, dict] = {}


def lookup_species_card(species_name: str) -> dict:
    """Fast cached Wikipedia thumbnail + 1-line description for the detected species."""
    key = species_name.strip().lower()
    if not key or len(key) > 80:
        return {"title": species_name, "image": None, "summary": "", "url": None}
    if key in _wiki_cache:
        return _wiki_cache[key]

    headers = {"User-Agent": "NatureLM-Live-Listener/1.0 (https://listen.cloverframework.com)"}
    result = {"title": species_name.strip(), "image": None, "summary": "", "url": None}
    try:
        # 1. Try direct Wikipedia REST page summary
        slug = urllib.parse.quote(species_name.strip().replace(" ", "_"), safe="")
        req = urllib.request.Request(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}", headers=headers)
        with urllib.request.urlopen(req, timeout=4) as r:
            d = json.loads(r.read().decode("utf-8"))
        if d.get("type") == "standard" and (d.get("thumbnail") or {}).get("source"):
            result = {
                "title": d.get("title") or species_name.strip(),
                "image": (d.get("thumbnail") or {}).get("source"),
                "summary": (d.get("description") or (d.get("extract") or "").split(". ")[0]).strip()[:160],
                "url": ((d.get("content_urls") or {}).get("desktop") or {}).get("page"),
            }
            _wiki_cache[key] = result
            return result
    except Exception:
        pass
    # 2. Fallback: Wikipedia search API -> top hit summary (handles redirects like "Green Treefrog" -> "American green tree frog")
    try:
        q = urllib.parse.quote(species_name.strip())
        sreq = urllib.request.Request(
            f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={q}&srlimit=1&format=json",
            headers=headers,
        )
        with urllib.request.urlopen(sreq, timeout=4) as sr_resp:
            sd = json.loads(sr_resp.read().decode("utf-8"))
        hits = ((sd.get("query") or {}).get("search") or [])
        if hits:
            title = hits[0]["title"]
            slug = urllib.parse.quote(title.replace(" ", "_"), safe="")
            req = urllib.request.Request(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}", headers=headers)
            with urllib.request.urlopen(req, timeout=4) as r:
                d = json.loads(r.read().decode("utf-8"))
            result = {
                "title": d.get("title") or title,
                "image": (d.get("thumbnail") or {}).get("source"),
                "summary": (d.get("description") or (d.get("extract") or "").split(". ")[0]).strip()[:160],
                "url": ((d.get("content_urls") or {}).get("desktop") or {}).get("page"),
            }
    except Exception:
        pass
    _wiki_cache[key] = result
    return result


PROMPT_SPECIES = "What is the common name for the focal species in the audio? Answer:"
PROMPT_CALL_TYPE = (
    "What type of vocalization is heard from the focal species in the audio? "
    "Choose one from the following options: call, alarm call, flight call, begging call, song, drumming."
)
PROMPT_CAPTION = "Caption the audio, using the common name for any animal species."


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


def extract_dsp_features(wav: np.ndarray, sr: int = 16000) -> dict:
    """0B acoustic gate: separates tonal wildlife calls from broadband wind/traffic/silence."""
    if wav.size < 512:
        return {
            "rms_db": -90.0,
            "floor_db": -50.0,
            "snr_db": 0.0,
            "peak_hz": 0.0,
            "centroid_hz": 0.0,
            "flatness": 1.0,
            "tonality": 0.0,
            "peak_ratio": 1.0,
            "chirps": 0,
            "active": False,
            "gate_reason": "too short",
        }

    # Analyze over 0.25s frames so a single short bird chirp inside a 4s window still stands out!
    frame_len = max(256, sr // 4)
    hop_len = max(128, frame_len // 2)
    n_frames = max(1, 1 + (wav.size - frame_len) // hop_len)

    frame_rms_db = []
    frame_tonality = []
    frame_peak_hz = []
    frame_centroid = []
    frame_peak_ratio = []
    frame_flatness = []

    win = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sr)
    band_mask = (freqs >= 250.0) & (freqs <= 7800.0)
    f_band = freqs[band_mask]

    for i in range(n_frames):
        seg = wav[i * hop_len : i * hop_len + frame_len]
        if seg.size < frame_len:
            seg = np.pad(seg, (0, frame_len - seg.size))
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        db = 20.0 * float(np.log10(rms + 1e-12))
        frame_rms_db.append(db)

        power = (np.abs(np.fft.rfft(seg * win)) ** 2) + 1e-12
        pb = power[band_mask]
        if pb.size < 4:
            continue
        geo_mean = float(np.exp(np.mean(np.log(pb))))
        arith_mean = float(np.mean(pb))
        flat = geo_mean / (arith_mean + 1e-12)  # 0 = pure tone/chirp, 1 = pure white/wind noise
        tonal = max(0.0, min(1.0, 1.0 - flat))

        # Narrow-band peak dominance (top 5% of bins / median bin) — wind stays low (~2-4x), calls spike (>10x)
        med = float(np.median(pb)) + 1e-12
        pk_ratio = float(np.max(pb)) / med
        pk_idx = int(np.argmax(pb))

        frame_flatness.append(flat)
        frame_tonality.append(tonal)
        frame_peak_ratio.append(pk_ratio)
        frame_peak_hz.append(float(f_band[pk_idx]))
        frame_centroid.append(float(np.sum(f_band * pb) / (np.sum(pb) + 1e-12)))

    # Pick the most call-like (highest peak_ratio * energy) frame to represent this chunk
    rms_arr = np.array(frame_rms_db, dtype=np.float32)
    overall_rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    overall_rms_db = 20.0 * float(np.log10(overall_rms + 1e-12))
    peak_rms_db = float(np.max(rms_arr))

    if frame_tonality:
        pr_arr = np.array(frame_peak_ratio, dtype=np.float32)
        ton_arr = np.array(frame_tonality, dtype=np.float32)
        # Rank frames where energy is meaningfully present AND narrowband tonal peak exists
        score = ton_arr * np.log1p(np.maximum(pr_arr, 0.0)) * np.maximum(0.0, rms_arr[: len(ton_arr)] + 70.0)
        best_i = int(np.argmax(score))
        best_tonal = float(ton_arr[best_i])
        best_flat = float(frame_flatness[best_i])
        best_pr = float(pr_arr[best_i])
        best_peak_hz = float(frame_peak_hz[best_i])
        best_centroid = float(frame_centroid[best_i])
    else:
        best_tonal, best_flat, best_pr, best_peak_hz, best_centroid = 0.0, 1.0, 1.0, 0.0, 0.0

    # Syllable / burst count strictly requiring strong local contrast
    f20 = max(1, sr // 50)
    nf = wav.size // f20
    chirps = 0
    if nf >= 6:
        fr = wav[: nf * f20].reshape(nf, f20)
        env = np.sqrt(np.mean(fr * fr, axis=1) + 1e-12)
        thresh = max(float(np.median(env)) * 3.0, 0.015)
        above = env > thresh
        chirps = int(np.sum(above[1:] & (~above[:-1])))

    # Adaptive wind/noise floor uses overall chunk RMS when quiet/broadband
    floor_db, snr_db = _floor.update_and_snr(overall_rms_db, is_tonal=(best_tonal >= 0.78 and best_pr >= 18.0))
    # Peak-to-floor SNR catches short sharp chirps even inside a quiet 4s window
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
    """Strict 0B filter: rejects silence, steady wind, traffic rumble, and single-bump rustles."""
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
    noise_phrases = (
        "background noise only",
        "no animal",
        "only wind",
        "only silence",
        "silence",
        "white noise",
        "static",
        "traffic",
        "just noise",
        "ambient noise",
        "wind blowing",
    )
    return any(p in low for p in noise_phrases)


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

    # Skip slow 4096x4096 CPU covariance computation during resize_token_embeddings
    # (esp/model.safetensors immediately overwrites llama_embed_tokens.weight anyway!)
    _orig_resize = transformers.PreTrainedModel.resize_token_embeddings
    def _fast_resize(self, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
        return _orig_resize(self, new_num_tokens=new_num_tokens, pad_to_multiple_of=pad_to_multiple_of, mean_resizing=False)
    transformers.PreTrainedModel.resize_token_embeddings = _fast_resize

    print(f"[NatureLM] Loading config from {ESP_DIR}/config.json ...", flush=True)
    with open(f"{ESP_DIR}/config.json", "r") as f:
        cfg = json.load(f)

    t0 = time.time()
    print(f"[NatureLM] Initializing model with local Llama-3.1-8B ({LLAMA_DIR}) on {_device} ...", flush=True)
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
        prompt_template=cfg.get(
            "prompt_template",
            "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        ),
        max_txt_len=cfg.get("max_txt_len", 160),
        end_sym=cfg.get("end_sym", "<|end_of_text|>"),
        device=_device,
    )
    print(f"[NatureLM] Loading ESP NatureLM-audio weights ({ESP_DIR}/model.safetensors) ...", flush=True)
    state = load_file(f"{ESP_DIR}/model.safetensors", device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[NatureLM] Weights loaded: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)

    model.llama_tokenizer.pad_token_id = model.llama_tokenizer.eos_token_id
    model.llama_model.generation_config.pad_token_id = model.llama_tokenizer.pad_token_id
    model = model.to(_device).eval()
    _nature_model = model
    _nature_cfg = cfg
    vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
    print(f"[NatureLM] READY in {time.time()-t0:.1f}s | VRAM allocated={vram_mb:.0f} MiB", flush=True)


def run_naturelm_inference(
    wav: np.ndarray,
    sr: int,
    prompt: str,
    max_new_tokens: int = 80,
    return_conf: bool = False,
):
    global _nature_model, _nature_cfg
    from types import SimpleNamespace

    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)

    wav = np.asarray(wav, dtype=np.float32).squeeze()
    # Gentle capped normalization: boost real distant calls at most 6x (+15 dB), NEVER amplify silence to full scale!
    mx = float(np.max(np.abs(wav)))
    if mx > 0.015:
        gain = min(6.0, 0.75 / mx)
        wav = wav * gain

    # Match NatureLMAudioProcessor: clamp [-1, 1] and pad/trim to exact 10s (160000 samples)
    max_len = 16000 * 10
    if wav.size > max_len:
        wav = wav[-max_len:]
    if wav.size < max_len:
        wav = np.pad(wav, (0, max_len - wav.size))
    wav = np.clip(wav, -1.0, 1.0)

    tpl = _nature_cfg.get(
        "prompt_template",
        "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    )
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
            repetition_penalty=1.05,
            length_penalty=1.0,
            merging_alpha=1.0,
        )
        with _model_lock, torch.inference_mode():
            text = _nature_model.generate(
                samples,
                generate_cfg=gen_cfg,
                prompts=[full_prompt],
            )
        out = str(text[0]).strip() if isinstance(text, (list, tuple)) else str(text).strip()
        for stop_tok in ("<|eot_id|>", "<|end_of_text|>"):
            if stop_tok in out:
                out = out.split(stop_tok, 1)[0].strip()
        return out

    # Exact token-probability confidence score directly from Llama-3.1-8B logits (zero extra model!)
    from transformers import StoppingCriteriaList
    from NatureLM.models.utils import StoppingCriteriaSub

    with _model_lock, torch.inference_mode():
        audio_embeds, audio_atts = _nature_model.encode_audio(raw_wav, audio_padding_mask=samples["padding_mask"])
        split_e = list(torch.split(audio_embeds, 1, dim=0))
        split_a = list(torch.split(audio_atts, 1, dim=0))
        audio_embeds, audio_atts = _nature_model.prompt_wrap(split_e, split_a, [full_prompt])
        bos = torch.ones([1, 1], dtype=torch.int32, device=audio_embeds.device) * _nature_model.llama_tokenizer.bos_token_id
        bos_embeds = _nature_model.llama_embed_tokens(bos)
        embeds = torch.cat([bos_embeds, audio_embeds], dim=1)
        attns = torch.cat([audio_atts[:, :1], audio_atts], dim=1)
        stop_ids = [
            torch.tensor([2], device=audio_embeds.device),
            torch.tensor([_nature_model.llama_tokenizer.eos_token_id], device=audio_embeds.device),
        ]
        stopping = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_ids)])
        with torch.autocast(_nature_model.device.type, dtype=torch.bfloat16):
            gen_out = _nature_model.llama_model.generate(
                inputs_embeds=embeds.bfloat16(),
                max_new_tokens=max_new_tokens,
                stopping_criteria=stopping,
                num_beams=1,
                do_sample=False,
                min_length=1,
                repetition_penalty=1.05,
                length_penalty=1.0,
                attention_mask=attns.bfloat16(),
                return_dict_in_generate=True,
                output_scores=True,
            )
        seq = gen_out.sequences[0]
        scores = gen_out.scores  # tuple of [1, vocab] tensors for each generated step
        gen_toks = seq[-len(scores):] if scores else seq[:0]
        eos_id = _nature_model.llama_tokenizer.eos_token_id
        probs = []
        valid_ids = []
        for step_idx, sc in enumerate(scores):
            tok_id = int(gen_toks[step_idx].item())
            if tok_id in (eos_id, 2, 128001, 128009):
                break
            lp = torch.log_softmax(sc[0].float(), dim=-1)
            probs.append(float(torch.exp(lp[tok_id]).item()))
            valid_ids.append(tok_id)
        raw_text = _nature_model.llama_tokenizer.decode(valid_ids, skip_special_tokens=True).strip()
        for stop_tok in ("<|eot_id|>", "<|end_of_text|>"):
            if stop_tok in raw_text:
                raw_text = raw_text.split(stop_tok, 1)[0].strip()
        if probs:
            geo_mean = float(np.exp(np.mean(np.log(np.maximum(probs, 1e-8)))))
            min_p = float(np.min(probs))
            first_p = float(probs[0])
        else:
            geo_mean, min_p, first_p = 0.0, 0.0, 0.0
    return raw_text, {"conf": round(geo_mean, 3), "min_prob": round(min_p, 3), "first_prob": round(first_p, 3)}


def save_clip_wav(wav: np.ndarray, sr: int, meta: dict) -> str:
    fname = f"call_{time.strftime('%Y%m%d_%H%M%S')}_{int((time.time()%1)*1000):03d}.wav"
    fpath = DATA_DIR / fname
    pcm16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(fpath), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    row = {"file": fname, "sr": sr, "dur_s": round(wav.size / sr, 2), **meta}
    with open(META_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return fname


def count_saved_clips() -> int:
    return sum(1 for _ in DATA_DIR.glob("call_*.wav"))


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(UI_HTML)


@app.get("/health")
async def health():
    vram = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
    return {
        "ok": True,
        "model_loaded": _nature_model is not None,
        "device": _device,
        "vram_mb": round(vram, 1),
        "saved_clips": count_saved_clips(),
    }


@app.get("/dataset.zip")
async def download_dataset():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if META_LOG.exists():
            zf.write(META_LOG, arcname="clips.jsonl")
        for p in sorted(DATA_DIR.glob("call_*.wav")):
            zf.write(p, arcname=p.name)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=wildlife_dataset.zip"},
    )


@app.post("/reset_callers")
async def reset_callers():
    _tracker.reset()
    _floor.reset()
    return {"ok": True}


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
    is_noise_ctrl = item.get("category") == "Noise Control"
    if is_noise_ctrl:
        if skipped or not detected:
            return "blocked_correctly"
        return "false_positive"
    if skipped or not detected:
        return "missed_gate"
    hay = f"{species} {caption}".lower()
    if any(kw in hay for kw in item.get("match_keywords", [])):
        return "correct"
    return "wrong_species"


@app.get("/api/test_samples")
async def test_samples():
    items = _load_test_manifest()
    return {"samples": items, "count": len(items)}


@app.get("/api/test_audio/{clip_id}")
async def test_audio(clip_id: str):
    if "/" in clip_id or "\\" in clip_id or ".." in clip_id:
        raise HTTPException(400, "Invalid clip id")
    fpath = TEST_CLIPS_DIR / f"{clip_id}.wav"
    if not fpath.exists():
        raise HTTPException(404, "Clip not found")
    return FileResponse(str(fpath), media_type="audio/wav")


def _run_eval_on_wav(wav: np.ndarray, sr: int, item: dict, audio_url: str, min_conf: float = 0.70) -> dict:
    # Evaluate DSP gate using a fresh quiet outdoor floor (-48 dB) so tests don't mutate live mic state!
    old_floor, old_init = _floor.floor_db, _floor.initialized
    _floor.floor_db, _floor.initialized = -48.0, True
    try:
        dsp = extract_dsp_features(wav, sr)
    finally:
        _floor.floor_db, _floor.initialized = old_floor, old_init

    passed, reason = apply_gate(dsp, thresh_db=-42.0, min_snr_db=6.0, min_tonality=0.94, min_peak_ratio=1500.0)
    dsp["active"] = passed
    dsp["gate_reason"] = reason

    species = ""
    raw_guess = ""
    conf_info = {"conf": 0.0, "min_prob": 0.0, "first_prob": 0.0}
    call_type_key = ""
    call_type_label = ""
    caption = ""
    wiki = {"title": "", "image": None, "summary": "", "url": None}
    infer_ms = 0.0
    is_animal = False
    low_conf = False

    if _nature_model is not None and passed:
        t1 = time.perf_counter()
        raw_guess, conf_info = run_naturelm_inference(wav, sr, PROMPT_SPECIES, max_new_tokens=24, return_conf=True)
        raw_guess = raw_guess.strip(" .")
        if is_noise_caption(raw_guess):
            is_animal = False
            caption = "No animal detected"
        elif conf_info["conf"] < min_conf:
            is_animal = False
            low_conf = True
            caption = f"Low confidence ({int(conf_info['conf']*100)}% < {int(min_conf*100)}%) — stayed silent instead of guessing"
        else:
            is_animal = True
            species = raw_guess
            raw_ct = run_naturelm_inference(wav, sr, PROMPT_CALL_TYPE, max_new_tokens=16)
            call_type_key, call_type_label = normalize_call_type(raw_ct)
            caption = run_naturelm_inference(wav, sr, PROMPT_CAPTION, max_new_tokens=64)
            wiki = lookup_species_card(species)
        infer_ms = (time.perf_counter() - t1) * 1000.0
    else:
        caption = reason

    verdict = _score_test(item, is_animal, not passed, species, caption) if item.get("label") else ("detected" if is_animal else "blocked")
    if item.get("label") and low_conf:
        verdict = "abstained_noise" if item.get("category") == "Noise Control" else "abstained_unsure"
    return {
        "item": item,
        "audio_url": audio_url,
        "skipped": not passed,
        "low_conf": low_conf,
        "raw_guess": raw_guess,
        "confidence": conf_info,
        "detected": is_animal,
        "species": species,
        "call_type_key": call_type_key,
        "call_type_label": call_type_label,
        "caption": caption,
        "wiki": wiki,
        "dsp": dsp,
        "infer_ms": round(infer_ms, 1),
        "verdict": verdict,
    }


@app.post("/api/test_random_web")
async def test_random_web(req: Request):
    """Fetch a REAL random research-grade wildlife recording live from iNaturalist (1.3M+ sounds)."""
    import random, tempfile, os, librosa, soundfile as sf
    body = await req.json()
    taxon = body.get("taxon", "any")
    headers = {"User-Agent": "NatureLM-Live-Listener/1.0 (https://listen.cloverframework.com)"}

    params = {
        "sounds": "true",
        "quality_grade": "research",
        "per_page": "12",
        "order": "desc",
        "order_by": "created_at",
    }
    if taxon in ("Aves", "Mammalia", "Amphibia", "Insecta", "Reptilia"):
        params["iconic_taxa"] = taxon
        params["page"] = str(random.randint(1, 80))
    elif taxon == "india":
        params["place_id"] = "6681"  # India
        params["page"] = str(random.randint(1, 50))
    else:
        params["page"] = str(random.randint(1, 400))

    api_url = f"https://api.inaturalist.org/v1/observations?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(urllib.request.Request(api_url, headers=headers), timeout=12) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        raise HTTPException(502, f"iNaturalist lookup failed: {e}")

    obs_list = data.get("results", [])
    random.shuffle(obs_list)
    chosen = None
    wav_data = None

    for obs in obs_list:
        tx = obs.get("taxon") or {}
        cname = tx.get("preferred_common_name") or tx.get("name")
        sounds = obs.get("sounds") or []
        if not cname or not sounds:
            continue
        furl = sounds[0].get("file_url") or ""
        if not furl or not furl.startswith("http"):
            continue
        ext = os.path.splitext(urllib.parse.urlparse(furl).path)[1] or ".mp3"
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tmp_path = tf.name
                with urllib.request.urlopen(urllib.request.Request(furl, headers=headers), timeout=12) as ar:
                    buf = ar.read(8_000_000)
                tf.write(buf)
            y, _ = librosa.load(tmp_path, sr=16000, mono=True)
            os.remove(tmp_path)
            if y.size < 16000 * 1.2:
                continue
            # Pick loudest 6s slice so the animal is actually calling!
            if y.size > 16000 * 6:
                win = 16000 * 6
                best_i, best_e = 0, -1.0
                for st in range(0, y.size - win + 1, 16000):
                    e = float(np.mean(y[st : st + win] ** 2))
                    if e > best_e:
                        best_e, best_i = e, st
                y = y[best_i : best_i + win]
            mx = float(np.max(np.abs(y)))
            if mx > 1e-4:
                y = y * (0.75 / mx)
            out_wav = TEST_CLIPS_DIR / "_web_last.wav"
            sf.write(str(out_wav), y, 16000, subtype="PCM_16")
            photos = obs.get("photos") or []
            photo_url = photos[0].get("url", "").replace("square", "medium") if photos else None
            chosen = {
                "id": "_web_last",
                "label": cname,
                "scientific": tx.get("name") or "",
                "category": tx.get("iconic_taxon_name") or "Wildlife",
                "place": obs.get("place_guess") or "Unknown location",
                "source": f"iNaturalist #{obs.get('id')} ({obs.get('place_guess') or 'Research Grade'})",
                "truth_photo": photo_url,
                "obs_url": f"https://www.inaturalist.org/observations/{obs.get('id')}",
                "match_keywords": [cname.lower()] + [w for w in cname.lower().split() if len(w) >= 4],
            }
            wav_data = y
            break
        except Exception:
            continue

    if chosen is None or wav_data is None:
        raise HTTPException(502, "Could not fetch a playable sound from iNaturalist on this try — tap again!")

    min_conf = float(body.get("min_conf", 0.70))
    res = _run_eval_on_wav(wav_data, 16000, chosen, f"/api/test_audio/_web_last?t={int(time.time()*1000)}", min_conf=min_conf)
    return JSONResponse(res)


@app.post("/api/test_upload")
async def test_upload(file: UploadFile = File(...)):
    import os, tempfile, librosa, soundfile as sf
    ext = os.path.splitext(file.filename or "clip.wav")[1] or ".wav"
    data = await file.read()
    if len(data) > 15_000_000:
        raise HTTPException(413, "File too large (max 15 MB)")
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        tmp_path = tf.name
        tf.write(data)
    try:
        y, _ = librosa.load(tmp_path, sr=16000, mono=True)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    if y.size < 16000 * 0.5:
        raise HTTPException(400, "Audio clip is too short (< 0.5s)")
    if y.size > 16000 * 10:
        y = y[: 16000 * 10]
    out_wav = TEST_CLIPS_DIR / "_upload_last.wav"
    sf.write(str(out_wav), y, 16000, subtype="PCM_16")
    item = {"id": "_upload_last", "label": "", "category": "Uploaded Audio", "source": file.filename or "Local file", "match_keywords": []}
    return JSONResponse(_run_eval_on_wav(y, 16000, item, f"/api/test_audio/_upload_last?t={int(time.time()*1000)}"))


@app.post("/api/test_run")
async def test_run(req: Request):
    import random
    body = await req.json()
    items = _load_test_manifest()
    if not items:
        raise HTTPException(404, "No test clips installed")
    clip_id = body.get("id")
    if body.get("random") or not clip_id:
        item = random.choice(items)
    else:
        item = next((x for x in items if x["id"] == clip_id), None)
        if item is None:
            raise HTTPException(404, f"Unknown clip {clip_id}")

    fpath = TEST_CLIPS_DIR / f"{item['id']}.wav"
    wav, sr = _read_wav_f32(fpath)
    min_conf = float(body.get("min_conf", 0.70))
    return JSONResponse(_run_eval_on_wav(wav, sr, item, f"/api/test_audio/{item['id']}", min_conf=min_conf))


@app.post("/analyze")
async def analyze(req: Request):
    body = await req.json()
    pcm_b64 = body.get("pcm_f32_b64", "")
    sr = int(body.get("sample_rate", 16000))
    mode = body.get("mode", "full")  # "full" = species + call type + caption, or "species" (fastest)
    force = bool(body.get("force", False))
    thresh_db = float(body.get("thresh_db", -42.0))
    min_snr_db = float(body.get("min_snr_db", 6.0))
    min_tonality = float(body.get("min_tonality", 0.94))
    min_peak_ratio = float(body.get("min_peak_ratio", 1500.0))
    min_conf = float(body.get("min_conf", 0.70))
    save_active = bool(body.get("save_active", True))

    raw = base64.b64decode(pcm_b64)
    wav = np.frombuffer(raw, dtype=np.float32).copy()

    t0 = time.perf_counter()
    dsp = extract_dsp_features(wav, sr)
    passed, reason = apply_gate(
        dsp,
        thresh_db=thresh_db,
        min_snr_db=min_snr_db,
        min_tonality=min_tonality,
        min_peak_ratio=min_peak_ratio,
    )
    dsp["active"] = passed
    dsp["gate_reason"] = reason

    species = ""
    call_type_key = ""
    call_type_label = ""
    caption = ""
    wiki = {"title": "", "image": None, "summary": "", "url": None}
    conf_info = {"conf": 0.0, "min_prob": 0.0, "first_prob": 0.0}
    infer_ms = 0.0
    is_animal = False
    low_conf = False

    if _nature_model is not None and (passed or force):
        t1 = time.perf_counter()
        try:
            raw_sp, conf_info = run_naturelm_inference(wav, sr, PROMPT_SPECIES, max_new_tokens=24, return_conf=True)
            raw_sp = raw_sp.strip(" .")
            if is_noise_caption(raw_sp):
                is_animal = False
                caption = "No animal detected"
            elif (not force) and conf_info["conf"] < min_conf:
                # Stay silent when uncertain rather than hallucinating a random species!
                is_animal = False
                low_conf = True
                caption = f"Not sure ({int(conf_info['conf']*100)}% confidence < {int(min_conf*100)}% required) — skipped"
            else:
                species = raw_sp
                is_animal = True
                if mode == "full":
                    raw_ct = run_naturelm_inference(wav, sr, PROMPT_CALL_TYPE, max_new_tokens=16)
                    call_type_key, call_type_label = normalize_call_type(raw_ct)
                    caption = run_naturelm_inference(wav, sr, PROMPT_CAPTION, max_new_tokens=64)
                else:
                    caption = species
        except Exception as e:
            caption = f"[error: {e}]"
            species = ""
            is_animal = False
        infer_ms = (time.perf_counter() - t1) * 1000.0
        if is_animal and species:
            wiki = lookup_species_card(species)
    else:
        caption = reason

    caller = _tracker.assign(dsp["peak_hz"], dsp["peak_rms_db"], active=is_animal)
    ts_str = time.strftime("%H:%M:%S")
    saved_file = None
    if save_active and passed and is_animal:
        try:
            saved_file = save_clip_wav(
                wav,
                sr,
                {
                    "ts": ts_str,
                    "caller": caller,
                    "species": species,
                    "confidence": conf_info,
                    "call_type": call_type_label,
                    "caption": caption,
                    "dsp": dsp,
                },
            )
        except Exception:
            saved_file = None

    total_ms = (time.perf_counter() - t0) * 1000.0
    return JSONResponse({
        "caller": caller,
        "detected": is_animal,
        "low_conf": low_conf,
        "confidence": conf_info,
        "skipped": not (passed or force),
        "species": species,
        "call_type_key": call_type_key,
        "call_type_label": call_type_label,
        "caption": caption,
        "wiki": wiki,
        "dsp": dsp,
        "infer_ms": round(infer_ms, 1),
        "total_ms": round(total_ms, 1),
        "ts": ts_str,
        "saved_file": saved_file,
        "saved_clips": count_saved_clips(),
    })


if __name__ == "__main__":
    load_naturelm()
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="warning")
