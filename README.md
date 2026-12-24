# Clover Listen (`listen.cloverframework.com`)

Real-time multi-mode audio listener in a light Clover botanical UI (`#faf8f2`, `#132018`, `#1b5e46`) with **4 isolated tabs** (**Animals · Babies · Humans · Test Lab**), a **91 KB in-browser WASM edge gate**, a **single-worker priority queue** (`P0` live mic vs `P1` background agents), and a **two-GPU multi-agent bridge** (`agent_bridge.py`).

## What Each Tab Does (Zero Cross-Mode Collision)

| Tab | Pipeline | Honest Output |
| --- | --- | --- |
| **Animals** | `91 KB` WASM edge gate → DSP wind gate (`SNR >= +6 dB`, `tonality >= 94%`, `peak_ratio >= 1,500×`) → `MIT/AST` AudioSet-527 cross-check → `NatureLM-audio` (`min_prob >= 0.80`) | Species name + call type + bio-disambiguated Wikipedia photo + caption; falls back to verified AudioSet family (`Crow`/`Frog`/`Cat`/`Dog`/`Rooster`) **without** pairing rejected NatureLM scores. |
| **Babies** | `91 KB` WASM edge gate → `MIT/AST` AudioSet-527 (`~15–26 ms`, `0 ms` `NatureLM`) | Separate raw scores for `Crying / Distress`, `Playful / Baby Laugh`, `General Laughter`, `Body / Breath`, `Speech / Talk`. **Not** medical diagnosis and **not** 5-word Dunstan myths. |
| **Humans** | `91 KB` WASM edge gate → `MIT/AST` + **`H1`** Boersma (1993) pitch/rhythm DSP + **`H2`** `faster-whisper-small` (English/Tamil/90+ langs, gated) + **`H3`** `superb/wav2vec2-base-superb-er` (gated) | Pitch (`F0` `65–500 Hz`), semitone swing, burst rate, SVG sparkline; transcripts only when AST confirms adult speech (blocks music, singing, laugh, baby cry, animal sounds); tone cues return **`Uncertain`** when `top1 < 0.60` or margin `< 0.18`. |
| **Test Lab** | Live `1.3M+` iNaturalist random sampler + audio upload (`<= 15 MB`) + `13`-clip local benchmark | Stops live mic automatically; compares ground truth vs prediction with distinctive-word scoring (generic adjectives excluded). |

## Verified Runtime & Memory (`1× RTX 3090`, `24 GB`)
- **All 4 models resident simultaneously:** `17,452 MiB / 24,576 MiB` (`6,676 MiB` free; `/health` reports both PyTorch and `torch.cuda.mem_get_info()` device VRAM so CTranslate2 memory is visible).
- **`PriorityAudioQueue` (`audio_queue.py`):** Partitioned caps (`P0_MAX=16`, `P1_MAX=48`), `K=3` bounded fairness, latest-wins `P0` coalescing, `idempotency_key`, immediate `job.payload` cleanup, thread-safe `SessionTrackerStore`, fail-closed `/v1/*` and `/dataset.zip` auth.
- **`agent_bridge.py`:** Connects any `OpenAI`-compatible reasoning server (e.g. `Qwen4-35B-HG4`, `slots=4`) to `/v1/jobs` using opaque `clip_001` IDs, per-run `idempotency_key`, JSON schema + grounding validation, `DELETE` on timeout, and `int32`/stereo WAV downmixing.
- **Measured benchmarks:**
  - `0B` unit tests: `test_humans_dsp.py` **`6/6` (`0.113 s`)**, `test_audio_queue.py` **`6/6` (`0.326 s`)**.
  - Animals `13`-clip suite: **`8` correct · `2` unsure · `3` noise blocked · `0` wrong**.
  - Blind opaque-ID `ESC-50` two-GPU sweep (`4` concurrent slots, `29.39 s`): **`13/13` valid JSON**, **`12/13` prefix hits**, **`0/7` false positives**, **`0/6` wrong species**.

## Honest Scope & Privacy
- **Privacy:** Live microphone audio is processed in RAM for each request and immediately discarded after inference (`job.payload = {}`). Server-side saving (`save_active`) is **OFF by default**, and `/dataset.zip` requires private/key auth unless `CLOVER_PUBLIC_DATASET=1` is explicitly set.
- **Known limits:** Audio-only (no video/posture); `NatureLM-audio` is bird-biased with no GPS prior; `H3` is trained on acted adult speech (`IEMOCAP`) and is not mind-reading; `H2` requires clear multi-second speech (1-word / `1.0 s` clips abstain); Boersma `45 ms` Hann normalization can lift weak wind resonances (`voiced_ratio`).
- **Model/weight licenses:** `EarthSpeciesProject/NatureLM-audio` weights are **CC-BY-NC-SA-4.0** (non-commercial research/education). Check licenses of secondary models (`MIT/AST`, `Whisper`, `SUPERB wav2vec2-ER`) before any commercial deployment.

## Self-Host (Any `24 GB` GPU)

```bash
git clone https://github.com/earthspecies/NatureLM-audio.git /root/NatureLM-audio
git clone https://github.com/santhoshsathish94/clover-listen.git
cd clover-listen

pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0 torchaudio==2.6.0
pip install -r requirements.txt

python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("EarthSpeciesProject/NatureLM-audio", local_dir="/dev/shm/naturelm_models/esp")
snapshot_download("unsloth/Meta-Llama-3.1-8B-Instruct", local_dir="/dev/shm/naturelm_models/llama31")
'

# Optional private key for /v1/jobs, /v1/metrics, and /dataset.zip over a proxy:
# export CLOVER_AGENT_KEY="your-random-secret"
# Default binds 127.0.0.1:8080 (override via CLOVER_BIND_HOST / CLOVER_PORT)
python3 squirrel_live_app.py

# Expose HTTPS for phone mic access (Chrome/Safari require HTTPS)
cloudflared tunnel --url http://127.0.0.1:8080
```

## Files
- `squirrel_live_app.py` — FastAPI server, rate limits, DSP/AST/NatureLM/Whisper/SER orchestration, bio-disambiguated Wikipedia cards, iNaturalist sampler, `/v1/*` queue endpoints.
- `audio_queue.py` — Single-worker `PriorityAudioQueue` + thread-safe `SessionTrackerStore`.
- `humans_dsp.py` — Pure-numpy Boersma pitch (`F0`), energy, and burst rhythm analyzer.
- `agent_bridge.py` — Concurrent multi-agent bridge (`Qwen4` ↔ queued audio organ) with schema & grounding validation.
- `static/clover-gates.wasm` — `91 KB` (`93,375 B`) client-side WASM audio edge gate.
- `index.html` — Mobile-first Clover Botanical Light UI (`Animals`, `Babies`, `Humans`, `Test Lab`).
- `tests/` — Deterministic `0B` unit tests (`test_audio_queue.py`, `test_humans_dsp.py`).
- `offline.html` — Static GPU-sleeping fallback page.
- `TODO.md` / `GROWTH.md` — Active checklist and Clover Growth Triad measurement log.
