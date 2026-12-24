# Clover Wildlife Listener (`listen.cloverframework.com`)

Real-time bioacoustics listener powered by **`EarthSpeciesProject/NatureLM-audio`** (`BEATs_iter3+` + `Q-Former` + `Llama-3.1-8B-Instruct` LoRA rank-32) with a **0B deterministic wind/noise gate**, **exact token-probability confidence gating**, **Wikipedia species photos**, and a **live Random Test Lab** (`1.3M+` research-grade iNaturalist recordings + `13`-clip curated local suite).

## Honest Scope & Verified Limits
- **Audio-only:** No video, posture, or silent movement cues.
- **Bird-biased training set:** Trained on Xeno-canto, iNaturalist, and Watkins (`8×H100`, `216 hrs`). Call types (`alarm`, `begging`, `flight`, `song`, `drumming`, `call`) were validated mainly on birds.
- **No GPS / location prior:** Can propose European/North American species in urban Indian environments unless gated by confidence or a future regional filter.
- **Not word-for-word translation:** Identifies species, call type, and short behavioral captions — not animal grammar.

## Verified Architecture
1. **0B Wind & Noise Gate (CPU, `0 ms` GPU):** Adaptive ambient noise floor (`SNR >= +6 dB`), spectral flatness/tonality (`>= 94%`), and narrowband peak dominance (`>= 1,500×`). Measured **`64.0×`** separation between low-passed wind gusts (`666.8×`) and the weakest tested real call (`42,657×`; range `42,657–19,748,826×`).
2. **Inference (RTX 3090, `16.6 GB / 24 GB` VRAM):**
   - `unsloth/Meta-Llama-3.1-8B-Instruct` (ungated local weights in `/dev/shm`) + `EarthSpeciesProject/NatureLM-audio` safetensors (`558` keys incl. `BEATs` + `Q-Former` + `LoRA`).
   - Exact `mean_resizing=False` patch skips slow `4096×4096` CPU covariance computation during startup.
   - Multi-prompt calls run sequentially inside `_model_lock` (`~1.5–1.7 s` total per call).
3. **Weakest-Token Confidence Gate (`min_prob >= 0.80`):** Computes weakest-token softmax probability directly from `Llama-3.1-8B` logits (using Llama-3.1 EOS IDs `128001` / `128009`, `attns.long()`, excluding trailing `"."`). Calibrated on 14 real recordings: **every correct ID scored `0.910–0.999`**; **every wrong guess scored `0.121–0.471`** (stays silent instead of hallucinating!). *Note: token scores are uncalibrated — not a guarantee against high-confidence OOD sounds.*
4. **UI (`index.html`):** Sunlit botanical light theme matching `cloverframework.com` (`#faf8f2`, `#132018`, `#1b5e46`, golden 5-petal clover SVG).

## Self-Host on Your Own GPU (Any 24 GB GPU)

`listen.cloverframework.com` is an **on-demand live demo** — it is only online while a GPU session is running (at `$0/hr` when off). Anyone can clone and run this on their own GPU (`RTX 3090`, `4090`, `A10`, `L4`, etc., ~`16.6 GB` VRAM used):

```bash
# 1. Clone NatureLM-audio & this repo
git clone https://github.com/earthspecies/NatureLM-audio.git /root/NatureLM-audio
git clone https://github.com/santhoshsathish94/clover-listen.git
cd clover-listen

# 2. Install CUDA PyTorch + pinned deps (transformers==4.46.3 required for Qformer)
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0 torchaudio==2.6.0
pip install -r requirements.txt

# 3. Download NatureLM-audio (1.5 GB) + ungated Llama-3.1-8B-Instruct (~15 GB)
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("EarthSpeciesProject/NatureLM-audio", local_dir="/dev/shm/naturelm_models/esp")
snapshot_download("unsloth/Meta-Llama-3.1-8B-Instruct", local_dir="/dev/shm/naturelm_models/llama31")
'

# 4. Run server (override paths via NLM_REPO, ESP_DIR, LLAMA_DIR, DATA_DIR, TEST_CLIPS_DIR)
python3 squirrel_live_app.py

# 5. Expose HTTPS for phone mic access (Chrome/Safari require HTTPS)
cloudflared tunnel --url http://127.0.0.1:8080
```

> **Model weights notice:** `EarthSpeciesProject/NatureLM-audio` weights are licensed **CC-BY-NC-SA-4.0** (non-commercial research/education). This repo contains only the serving, DSP gating, UI, and test-lab wrapper code.

## Files
- `squirrel_live_app.py` — FastAPI server, 0B wind gate, `NatureLM-audio` wrapper, confidence scoring, Wikipedia card cache, iNaturalist live random fetcher, upload endpoint, `/dataset.zip`.
- `index.html` — Mobile-first Clover Botanical Light UI (`Live Mic` + `Random Test Lab`).
- `requirements.txt` — Pinned dependencies (`transformers==4.46.3`, `peft==0.13.2`).
- `TODO.md` — Active checklist and open decisions.
- `GROWTH.md` — Clover Growth Triad record (attempts, what worked, what failed, verified numbers).
