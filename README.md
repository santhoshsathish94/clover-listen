# Clover Wildlife Listener (`listen.cloverframework.com`)

Real-time bioacoustics listener powered by **`EarthSpeciesProject/NatureLM-audio`** (`BEATs_iter3+` + `Q-Former` + `Llama-3.1-8B-Instruct` LoRA rank-32) with a **0B deterministic wind/noise gate**, **exact token-probability confidence gating**, **Wikipedia species photos**, and a **live Random Test Lab** (`1.3M+` research-grade iNaturalist recordings + `13`-clip curated local suite).

## Honest Scope & Verified Limits
- **Audio-only:** No video, posture, or silent movement cues.
- **Bird-biased training set:** Trained on Xeno-canto, iNaturalist, and Watkins (`8×H100`, `216 hrs`). Call types (`alarm`, `begging`, `flight`, `song`, `drumming`, `call`) were validated mainly on birds.
- **No GPS / location prior:** Can propose European/North American species in urban Indian environments unless gated by confidence or a future regional filter.
- **Not word-for-word translation:** Identifies species, call type, and short behavioral captions — not animal grammar.

## Verified Architecture
1. **0B Wind & Noise Gate (CPU, `0 ms` GPU):** Adaptive ambient noise floor (`SNR >= +6 dB`), spectral flatness/tonality (`>= 94%`), and narrowband peak dominance (`>= 1,500×`). Measured `75×` separation between low-passed wind gusts (`667×`) and real animal calls (`42,657–19,748,826×`).
2. **Inference (RTX 3090, `16.6 GB / 24 GB` VRAM):**
   - `unsloth/Meta-Llama-3.1-8B-Instruct` (ungated local weights in `/dev/shm`) + `EarthSpeciesProject/NatureLM-audio` safetensors (`558` keys incl. `BEATs` + `Q-Former` + `LoRA`).
   - Exact `mean_resizing=False` patch skips slow `4096×4096` CPU covariance computation during startup.
   - `AudioEncodingCache` reuses encoded audio features across species, call-type, and caption prompts (`~1.5–1.7 s` total per call).
3. **Token-Probability Confidence Gate:** Computes geometric-mean softmax token probability directly from `Llama-3.1-8B` logits (`return_dict_in_generate=True, output_scores=True`); stays silent instead of guessing below `min_conf`.
4. **UI (`index.html`):** Sunlit botanical light theme matching `cloverframework.com` (`#faf8f2`, `#132018`, `#1b5e46`, golden 5-petal clover SVG).

## Files
- `squirrel_live_app.py` — FastAPI server, 0B wind gate, `NatureLM-audio` wrapper, confidence scoring, Wikipedia card cache, iNaturalist live random fetcher, upload endpoint, `/dataset.zip`.
- `index.html` — Mobile-first Clover Botanical Light UI (`Live Mic` + `Random Test Lab`).
- `TODO.md` — Active checklist and open decisions.
- `GROWTH.md` — Clover Growth Triad record (attempts, what worked, what failed, verified numbers).
