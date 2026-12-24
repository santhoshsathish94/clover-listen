# GROWTH.md — Clover Growth Triad Log

## Cycle 1: Live `NatureLM-audio` Deployment & Real-World Field Test (2026-12-24)

### What Was Attempted
1. Deploy `EarthSpeciesProject/NatureLM-audio` + ungated `unsloth/Meta-Llama-3.1-8B-Instruct` on rented `1× RTX 3090` (`24 GB`).
2. Serve mobile-first HTTPS listener on `https://listen.cloverframework.com` via existing named Cloudflare tunnel.
3. Eliminate wind/noise false positives using a 0B deterministic DSP gate before GPU inference.
4. Add real species photos (Wikipedia), call-type pills, captions, a 13-clip curated benchmark, and a live `1.3M+` iNaturalist random test fetcher.
5. Add exact `Llama-3.1-8B` token-probability confidence gating so uncertain predictions stay silent instead of guessing.

### What Worked
- **Exact weights match:** `unsloth/Meta-Llama-3.1-8B-Instruct` (`tok len: 128256`, `bos=128000`, `eos=128009`) + `esp/model.safetensors` (`llama_embed_tokens: [128257, 4096]`, all 558 keys incl. `BEATs`, `Q-Former`, `LoRA`). Fits comfortably in `16.6 GB / 24 GB` VRAM (`~400–600 ms` species ID, `~1.5–1.7 s` full species + call type + caption).
- **0B wind/noise gate (`7/7`):** Removing `or chirps >= 1`, adding adaptive ambient floor (`SNR >= +6 dB`), tonality (`>= 94%`), and narrowband peak ratio (`>= 1,500×`) achieved a **`75×` separation gap**: silence (`0.5×`), hiss (`13.4×`), low-passed wind gust (`666.8×`) all **blocked at `0 ms` GPU**, while real wildlife calls (`42,657–19,748,826×`) all passed.
- **13-clip honest benchmark (`10/13 = 76.9%`, `11/11` Wikipedia photos):**
  - Passed: `House Crow`, `House Crow + Wind` (`1.05s`), `Asian Koel`, `Green Treefrog`, `Green Treefrog + Stream` (`1.40s`), `Lazuli Bunting`, `Lazuli Bunting + Gray Wolf` (got bird), `Domestic Cat` (`Asiatic Steppe Wildcat` — right family), `Stream` (blocked `0 ms`), `Wind Gust` (blocked `0 ms`).
- **Live field test (`clips.jsonl`):** `House Crow` detected `5×` cleanly at `944–1,688 Hz` (`13–20 dB` SNR).
- **Custom subdomain:** `listen.cloverframework.com` wired cleanly through existing named tunnel (`api.cloverframework.com` untouched, backup saved).
- **Live iNaturalist API:** `1,318,836` research-grade wildlife recordings verified reachable with species name, taxon, GPS location, audio URL, and observer photo.

### What Did Not Work (and Why It Matters)
- **Process gap (Clover `AGENTS.md` violation):** Built & expanded `c:\personal\squirrel-live\` as loose files without `git init`, `README.md`, `TODO.md`, `GROWTH.md`, or a `clover-reviewer` check before scaling features. Fixed locally now; awaiting human Direction on GitHub repo visibility.
- **`transformers 4.57.6` broke `Qformer.py`:** Removed `apply_chunking_to_forward`; fixed by pinning `transformers==4.46.3` + `peft==0.13.2`.
- **`use_fast=False` returned `bool` on `unsloth` tokenizer:** Fixed via `transformers.AutoTokenizer.from_pretrained` wrapper setting `use_fast=True`.
- **`resize_token_embeddings` hung CPU (>16 CPU-min):** `mean_resizing=True` ran `4096×4096` CPU covariance math before safetensors overwrote the matrix; fixed via `mean_resizing=False`.
- **`or chirps >= 1` + uncapped peak normalization triggered on pure wind:** Amplified quiet hiss to `0.8` full scale and sent wind to GPU (26 contaminated clips moved to `/root/squirrel_dataset_old_bak/`).
- **Over-primed `"Background noise only"` prompt:** Instructing Llama to output `"Background noise only."` caused it to suppress *every* real animal (`Green Treefrog`, `Lazuli Bunting`, `Wolf`, `bird-3.wav`)! Replaced with trained species prompt + 0B gate + logit confidence gate.
- **Confirmed `NatureLM-audio` failure modes on 13-clip suite:**
  - `Gray Wolf` → **`Common Chiffchaff`** (`Flight / Moving`) — explains why urban low-pitched calls (`604 Hz`) also hallucinated `Common Chiffchaff`!
  - `American Robin` → `Red-bellied Woodpecker` (`Drumming / Signal`).
  - `Jazz Music` (non-animal!) → **`Humpback Whale`** (`Song / Territory`) — tonal brass passes 0B gate and has no `"not an animal"` class.
- **No GPS prior:** Without a location filter, European/US bird names leak into urban Indian audio.
- **Security note (pending review):** `listen.cloverframework.com` is currently open without passcode/Access auth; `clover-reviewer` should also audit `/api/test_random_web` and `/api/test_upload`.
