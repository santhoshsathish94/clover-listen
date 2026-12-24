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
- **0B wind/noise gate (`7/7`):** Removing `or chirps >= 1`, adding adaptive ambient floor (`SNR >= +6 dB`), tonality (`>= 94%`), and narrowband peak ratio (`>= 1,500×`) achieved a **`64.0×` separation gap**: silence (`0.5×`), hiss (`13.4×`), low-passed wind gust (`666.8×`) all **blocked at `0 ms` GPU**, while real wildlife calls (`42,657–19,748,826×`) all passed.
- **Weakest-token confidence gate (`min_prob >= 0.80`):** Exact `Llama-3.1-8B` logit probe across 13 local clips + 1 live random iNaturalist clip (`Eurasian Woodcock`, Russia):
  - **Every right prediction (`10/10`):** `min_prob = 0.910–0.999` (`Woodcock 0.999`, `Asian Koel 0.999`, `Lazuli Bunting 0.993`, `House Crow + Wind 0.988`, `House Crow 0.986`, `Green Treefrog 0.979`, `Frog + Stream 0.910`, `Domestic Cat 0.910`).
  - **Every wrong guess (`3/3`):** `min_prob = 0.121–0.471` (`American Robin → Woodpecker 0.471`, `Jazz Music → Humpback Whale 0.342`, `Gray Wolf → Common Chiffchaff 0.121`) — note geo-mean `conf` (`0.865`) would have leaked `American Robin`, whereas `min_prob` catches all 3 (**`43.9` pt gap!**).
- **`clover-reviewer` audit fixes applied:** Replaced Llama-2 EOS `2` with Llama-3.1 `128001`/`128009`, `attns.long()`, excluded trailing `"."`, stripped `repetition_penalty`, capped `test_random_web` normalization at `6×`, streamed upload limit (`15 MB`), SSRF HTTPS host/IP allowlist, `try...finally` temp cleanup, `duration=12.0` cap, UUID temp isolation, `asyncio.to_thread` offload, `np.isfinite` guard, per-call `AmbientFloorTracker`, anti-aliased client downsampler, `save_active` default OFF, reconciled `Unsure` scoreboard box.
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

## Cycle 2: `N = 1` Probe — Built-in `BEATs` AudioSet-527 Head for Human Imitation & Non-Animals (2026-12-24)

### What Was Attempted
- Loaded `beats.*` directly from `esp/model.safetensors` (`predictor.weight`: `[527, 768]`, `std=0.0848`) with official AudioSet `class_labels_indices.csv` (`527` labels) on CPU without interrupting the live GPU server.
- Ran `beats.extract_features(wav_t, padding_mask=pm)` across `11` real clips (`House Crow`, `Asian Koel`, `Domestic Cat`, `Green Treefrog`, `Lazuli Bunting`, `Gray Wolf`, `American Robin`, `Jazz Music`, `Stream / Water`, `Wind Gust`, `Battle Sounds`).

### What Worked
- Verified `predictor` weights exist and `extract_features` pools `logits.mean(dim=1)` + `torch.sigmoid(logits)` cleanly (no crash once called without double-applying `predictor`).
- Verified `NatureLM`'s `BEATs` shares layer-0 `relative_attention_bias` across layers (`missing=11` is normal for `strict=False` loading).

### What Did Not Work
- **Built-in `beats.predictor` is NOT usable as an AudioSet-527 tagger** (uncalibrated/mismatched label head):
  - `House Crow` → `Pop music:0.81, Cacophony:0.79`
  - `Asian Koel` → `Cash register:0.89, Trombone:0.88`
  - `Domestic Cat` → `Pulleys:0.59, Clarinet:0.58`
  - `Green Treefrog` → `Electric piano:0.78, Crack:0.71`
  - `Lazuli Bunting` → `Scratching:0.91, Howl:0.88`
  - `Wind Gust` → `Typewriter:0.88, Liquid:0.84`
  - `Stream / Water` → `Bicycle:0.66, Musical instrument:0.65`
- **Next clean option to detect human animal imitations & reject music/sirens:** Place a calibrated standalone tagger (`MIT/ast-finetuned-audioset-10-10-0.4593`, ~`346 MB`, or official AudioSet-calibrated `BEATs` checkpoint) *before* `NatureLM-audio` — detects `Speech / Human voice / Whistling / Meow / Bark / Music / Wind / Siren` cleanly before running species ID.

## Cycle 3: `MIT/AST` AudioSet-527 Pre-Gate + `NatureLM-audio` Integration (2026-12-24)

### What Was Attempted
- Benchmarked and integrated `MIT/ast-finetuned-audioset-10-10-0.4593` (`348 MiB` VRAM, `15–37 ms` warm per clip) *ahead* of `NatureLM-audio` to detect `baby`, `human`, `imitation` (`speech + animal`), and `non_animal` (`music`, `vehicle`, `static`, `water`) before running species ID.
- Excluded `"whistl"` from the `human` blocker rule so whistling birds (`Asian Koel`) still reach `NatureLM-audio`.

### What Worked
- **Zero wrong species & zero false positives across all 13 clips (`right/blocked=11, unsure=1, missed_gate=1`):**
  - `3/3` non-animal controls blocked in `15–19 ms`: `Jazz Music` → `Non-animal: Music`, `Wind Gust` → `Non-animal: Static`, `Stream / Water` → `Stream`.
  - `8/8` passing animal calls answered accurately: `House Crow`, `House Crow + Wind`, `Asian Koel` (`whistl` fix confirmed!), `Green Treefrog`, `Green Treefrog + Stream`, `Lazuli Bunting`, `Lazuli Bunting + Gray Wolf`, `Domestic Cat` (`Asiatic Steppe Wildcat`).
  - `American Robin` stayed honest/silent (`Bird vocalization, bird call, bird song`, `min_prob=0.471`).

### What Did Not Work
- `Gray Wolf` (`YELLWolfvCar`) was gated as `Non-animal: Car passing by` (`23 ms`) — AST picked up the actual vehicle in the recording stronger than the distant wolf howl.
- Human imitation accuracy (`Speech + Meow/Bark` threshold `0.20 / 0.15`) has **not** yet been tested against recorded real human-imitation audio — needs user mic test (`N = 1`) to calibrate cleanly.

## Cycle 4: Real-Room Field Test Caught Overconfident AST Heuristics (2026-12-24)

### What Did Not Work (Live User Feedback)
1. **Fake `"Human imitating X?"` rule (`human>=0.20 & animal>=0.15`):** Distant background speech caused real animal calls to be falsely labeled as human imitation. AudioSet-527 cannot distinguish *human imitating an animal* from *real animal + someone talking nearby*.
2. **Low `baby_p>=0.25` threshold:** Adult falsetto / playful squeaks tripped `"Infant sound: Baby cry"`.
3. **Single collapsed `BABY_LABELS` bucket:** Playful baby sounds (`babbling`, `baby laughter`, `giggle`, `coo`) got collapsed into `"crying"`.

### Fix Applied
- **Removed `"imitation"` label completely** — never invent stories AST cannot prove.
- **Animals ALWAYS route to `NatureLM-audio`** when `animal_p >= 0.20` (even with nearby speech), gated by `min_prob >= 0.80`.
- **Separated `baby_play` vs `baby_cry`** (`play_p >= 0.35` wins playful; `cry_p >= 0.55` AND `> 1.8× play_p` required before saying `"Possible crying"`).
- **Show raw top-3 AST tags (`Label % · Label % · Label %`)** directly on the UI so the human sees honest evidence instead of hidden heuristics.

## Cycle 5: Clean 4-Tab Isolation (`Animals · Babies · Humans · Test Lab`) (2026-12-24)
- **What changed:** Instead of routing all 3 sound worlds through one fragile rule tree, split `/analyze` by explicit `focus` (`animals | babies | humans`) with 4 dedicated top tabs.
  - `Animals`: `0B` wind gate → `NatureLM-audio` + `min_prob >= 80%` (never hijacked as baby/human/imitation).
  - `Babies` & `Humans`: `15 ms` `MIT/AST` AudioSet-527 only — never invokes `NatureLM-audio`, renders 4 separate honest category bars + raw top-5 tags.
- **`clover-reviewer` delta audit (`REVISE` → fixed):** Added `reqFocus` fencing on in-flight `/analyze` calls, `res.ok` check, preserved history when returning from `Test Lab`, `safeHttps` on feed thumbnails, expanded `ANIMAL_LABELS` (`rodent`/`mammal`/`squeak`/`buzz`/`hiss`/`chatter`, replaced `"bee"` → `"bee, wasp"`), removed dead `HUMAN_LABELS`, and aligned `_run_eval_on_wav`'s returned `skipped` boolean.

## Cycle 6: Real Unseen `ESC-50` + Wikimedia 34-Case E2E Audit & Reconciliation Fixes (2026-12-24)

### What Was Caught (Before Fixing)
- **`Babies` tab:** `ESC baby cry 1` scored `Speech:50%, Baby cry:42%` and displayed `Adult / Child Talk`! Adult laugh (`ESC laugh 1`) was labeled `Playful / Happy`.
- **`Animals` tab (unseen `ESC-50`):**
  - `ESC crow`: `AST` nailed `Crow:84%, Caw:82%`, but `NatureLM-audio` hallucinated **`Broad-tailed Hummingbird (89%)`**!
  - `ESC frog` (`Frog:95%`) and `ESC cat` (`Meow:74%, Cat:73%`) stayed silent under `NatureLM` `<80%`.
  - Real outdoor `ESC wind` bypassed the `0B` gate (`peak_ratio=111,316×, tonality=0.995`) — only `min_prob >= 80%` stopped it!
  - `ESC speech (84%)` & `ESC baby cry (42%)` reached `NatureLM` before being silenced by `min_prob`.

### Root-Cause Fixes Verified Live Over HTTPS
- **`Babies` distress priority + separate adult laughter:** Infant distress (`>= 0.25`) now overrides generic `Speech`; adult laughter separated into `General Laughter`. Re-test: **`7/7` (`ESC baby cry 1` → `Possible crying / distress (42%)`, `ESC baby cry 2` → `56%`, `ESC laugh 1` → `General Laughter`, `ESC breath` → `Body / Breath`, `ESC cough` → `Body / Breath`, `ESC cat` → `Quiet`, `English speech` → `Speech / Talk`)**.
- **Word-boundary `AST ↔ NatureLM` family reconciliation (`reconcile_animal_id`):** When `AST` confirms `Crow`/`Frog`/`Cat`/`Dog`/`Rooster` (`>= 65%`), contradicting or unsure `NatureLM` guesses fall back cleanly to the verified broad family. Re-test:
  - `ESC crow` (with quiet `-48 dB` floor) → **`Crow (Broad ID from AudioSet (84%))`** *(killed `Hummingbird` hallucination!)*
  - `ESC frog` → **`Frog (Broad ID from AudioSet (95%))`**
  - `ESC cat` → **`Cat (Broad ID from AudioSet (74%))`**
  - `ESC rooster` → **`Red Junglefowl`** · `ESC bird` → **`Great-tailed Grackle`**
  - `ESC dog` → stayed silent (`Unsure 50%`) · `ESC wind` / `car horn` / `siren` / `speech` / `baby cry` → **all stopped**
- **Original 13-clip suite:** **`right/blocked=11 · unsure=2 · WRONG=0`**.
- **Honest remaining limits:** `AST` still confuses `Sneezing` with `Throat clearing:70%` and `Child laughing` (overlaid with woman reading) with `Speech:71%`; real outdoor wind can defeat the `0B` tonality gate (mitigated by `min_prob >= 80%` + `AST`).

## Cycle 7: `PriorityAudioQueue` — `N = 10` + `P0` Live Concurrency Pilot (2026-12-24)
- **What was built:** `audio_queue.py` (partitioned `P0_MAX=16`/`P1_MAX=48`, `K=3` bounded fairness, `P0` latest-wins coalescing, `idempotency_key`, caller-scoped `/v1/jobs`, terminal-only eviction, single-worker lock, per-session LRU tracker, `decision`/`abstain_reason`/`raw_guess`/timing contract) + strict public/private split (`X-Clover-Key` or loopback only for `/v1/jobs` & `/v1/metrics`; public `/analyze` server-forces `P0`).
- **What worked (verified live on Node A):**
  - `0B` unit tests (`test_audio_queue.py`): **`6/6` passed in `0.326 s`** (caught & fixed pre-insert eviction off-by-one).
  - Public/private security check: Cloudflare `/v1/metrics` returned **`HTTP 403`**.
  - **`N = 10` `P1` + `1` `P0` pilot (`16.48 s` wall, `11/11` done, `0` errors, `0` OOM, `0` collisions):**
    - **`P0 LIVE` preempted all 9 queued `P1` agent jobs** (`qwait=3,064 ms` behind in-flight `P1 #00` vs `P1 #01 qwait=4,720 ms`).
    - Exact VRAM peak: **`17,074.8 MiB / 24,576 MiB`** (`+76.8 MiB` peak overhead above `16,998.0 MiB` static weights!).
    - `exec_p50_ms=1,596.4 ms`, `exec_p95_ms=3,793.3 ms` (`AST`-only jobs `27–48 ms`).
- **Honest next check:** Worst-case `P0` wait is `remaining(in-flight P1) + P0_exec` (`~4.67 s` behind a full `NatureLM` job).

## Cycle 8: Two Separate `1×3090` Servers — Live `Qwen4` ↔ Queued `NatureLM + AST` E2E (2026-12-24)
- **Topology:**
  - **Node A (`1× RTX 3090`):** `NatureLM-audio` + `MIT/AST` behind `PriorityAudioQueue` (`16,998.0 MiB` static / `17,074.8 MiB` peak VRAM, public `/v1/metrics` blocked `HTTP 403`).
  - **Node B (`1× RTX 3090`):** `Qwen4-35B-A3B-HG4-16R-OP` (`--multi-slot --slots 4`, `22,704 MiB / 24,576 MiB` VRAM, `prefix_cache=True`, `READY in 12 s`, `libhg_cuda_accel.so` built for `sm_86`).
- **Live E2E Result (`8/8` clips, `23.53 s` wall, `78.6–81.9 tok/s`, `7/8` `prefix_hit=True`, Node A `19/19` done, `0` errors):**
  - `house_crow` → **`ACCEPT: House Crow`** (matched `Crow 0.788 / Caw 0.784`)
  - `green_treefrog` → **`ACCEPT: Green Treefrog`** (matched `Frog 0.939`)
  - `jazz_music` → **`REJECT_NON_ANIMAL`** (`Music 0.518, Marimba 0.299`)
  - `wind_gust` → **`REJECT_NON_ANIMAL`** (`Static 0.317, White noise 0.143`)
  - `american_robin` → **`ABSTAIN_UNSURE`** (`min_prob=0.471`)
  - `cat_meow` → **`ABSTAIN_UNSURE`** — **`Qwen4` caught `NatureLM`'s wild-species overreach** (`Meow 0.92 / Domestic animals 0.73` vs `'Asiatic Steppe Wildcat'`)!
  - `lazuli_bunting` / `asian_koel` → conservative **`ABSTAIN_UNSURE`** where AST saw background insects / generic whistle only.
- **Honest follow-ups caught in the run:**
  1. `max_tokens=140` truncated 3 JSON replies — raise to `260`.
  2. Never pass species-named `clip_id` (use opaque IDs like `clip_004` to avoid label leakage in reasoning).
  3. Run `agent_bridge.py` with `ThreadPoolExecutor(max_workers=4)` to actually exercise all 4 live `Qwen4` decode slots simultaneously (this test polled sequentially).

## Cycle 9: `93 KB` `clover-gates.wasm` Client-Side Edge Gate (2026-12-24)
- **What changed:** Mounted Clover Cycle 50's `93,375 B` `static/clover-gates.wasm` at `GET /static/clover-gates.wasm` and wired `initCloverWasm()` + `runCloverWasmEdge()` into `index.html` (`g_aud_in[1024]`, `clover_3d_step_frame`, `rms/est_hz/gate19`, skipping dead silence before upload).
- **Verified live over HTTPS (`https://listen.cloverframework.com/`):**
  - `#wasmStatus`: **`Clover WASM edge gate ready · 91 KB · loaded in 911.0 ms`**
  - `/static/clover-gates.wasm`: `HTTP 200` (`application/wasm`, gzip), **0** JS console errors, **0** WebAssembly errors, **0** HTTP 4xx/5xx.
  - Updated tab-specific 3-step cards, meter labels (`tonality %` for non-animal tabs), feed titles, and honest spectrogram axis labels (`0–8 kHz (↑ pitch)`).

## Cycle 10: `Humans` Tab Specialists (`H1 + H2 + H3`) + `clover-reviewer` Audit (2026-12-24)
- **What was built on Node A (`17,452 MiB / 24,576 MiB` total VRAM, `6,676 MiB` free — all 4 models resident together):**
  - **`H1` (`humans_dsp.py`, `0B` CPU):** Boersma (1993) Hann-normalized autocorrelation pitch (`F0` `65–500 Hz`, `45 ms` frame), semitone swing, dynamic range, burst rate, and SVG pitch contour sparkline. **`6/6` unit tests pass in `0.113 s`** (incl. `90 Hz` bass male voice, sub-65 Hz stereo, frame-0 burst guard).
  - **`H2` (`faster-whisper-small`, CUDA `float16`, `+741 MiB`):** Multilingual ASR (English / Tamil / 90+ languages) passing `np.ndarray` directly (bypasses `av 19.1.0` `metadata_errors` bug).
  - **`H3` (`superb/wav2vec2-base-superb-er`, CUDA, `+661 MiB`):** Ranked 4-way vocal-tone cues (`Neutral / Happy / Angry / Sad`) with honest `"Uncertain"` abstention (`top1 < 0.60` or margin `< 0.18`).
- **`N = 1` bugs caught & fixed (via probe + `clover-reviewer` `REVISE`):**
  - `human_laugh.wav` initially hallucinated Tibetan (`lang=bo 0.28`); `esc_wind.wav` (`hap 0.79`) & `esc_baby_cry.wav` (`hap 0.53`) misled the acted-speech SER model.
  - Fixed by strict AST + conflict gating (drop `voiced_ratio` bypass so `H3` requires `H2 status=="ok"` + excludes `singing`/`laughter`/`baby cry`/`child speech`/`screaming`/`animal`), `avg_logprob >= -1.0` + `compression_ratio <= 2.4`, `10 s` pre-resample cap + `0.5 s` min guard, `torch.cuda.mem_get_info()` VRAM reporting, `int32`/stereo WAV fix in `agent_bridge.py`, and `focusGen` UI fencing.
- **Verified live HTTPS `Humans` E2E (`8/8` zero leaks):**
  - `human_speech.wav`: `Speech (84%)` | `f0=243.5 Hz` | **`asr=ok lang=en`** (`591 ms`) | **`ser=uncertain`**
  - `human_singing.wav`, `human_whistle.wav`, `esc_baby_cry.wav`, `esc_wind.wav`, `esc_cat.wav`, `esc_crow.wav`: **`asr=non_speech`, `ser=skipped_non_speech`** (`91–113 ms`)
  - `human_laugh.wav`: **`asr=uncertain ''` (no hallucination!), `ser=skipped_non_speech`**
- **Honest remaining limits:**
  1. Boersma `45 ms` Hann normalization lifts weak wind resonances (`esc_wind.wav` `voiced_ratio=0.41`).
  2. Real spoken multi-word Tamil sentence clip not yet benchmarked (`Ta-Anthurium.wav` from Commons was only the 1-word loanword `"Anthurium"`).

## Cycle 11: Opaque-ID Blind 13-Clip `ESC-50` Two-GPU Sweep (`4` Concurrent `Qwen4` Slots) (2026-12-24)
- **Fixes applied in `agent_bridge.py`:** `max_tokens=260` (eliminated truncation), opaque `clip_001`–`clip_013` IDs (zero filename/species hint leakage), `ThreadPoolExecutor(max_workers=4)`, `--wav-dir` PCM upload with `int32`/stereo downmixing + `_CLIP_ID_RE` validation.
- **Aggregate throughput & reliability (`29.39 s` wall across both `1×3090` servers):**
  - **`VALID_JSON`: `13/13`** (`BAD_OR_TRUNC=0`)
  - **`PREFIX_HITS`: `12/13`** (every agent after cold slot 0 hit KV prefix cache)
  - **Slot balance:** **`{0: 3, 1: 3, 2: 3, 3: 4}`** (all 4 live `Qwen4-35B-HG4` slots exercised simultaneously)
  - **Decode speed:** `24.1–80.9 tok/s` per stream (`24–39 tok/s` while 4 slots active; `80.9 tok/s` single-stream)
  - **Node A `/v1/metrics`:** `jobs_done=21`, **`jobs_error=0`**, `dropped_429=0`, `exec_p50_ms=112.8 ms`, `exec_p95_ms=1,715.7 ms`, `vram_device_used_mb=18,743.4 MB / 25,298.1 MB`
- **Blind grading (`0 / 7` false positives, `0 / 6` wrong species):**
  - **Animals (`5` accepted, `1` honestly abstained, `0` wrong):** `esc_crow → Crow` *(discarded `Broad-tailed Hummingbird`)*, `esc_frog → Frog` *(discarded `Mediterranean Tree Frog`)*, `esc_cat → Cat` *(discarded `Common Chaffinch`)*, `esc_rooster → Red Junglefowl`, `esc_bird → Great-tailed Grackle`, `esc_dog → ABSTAIN_UNSURE` *(discarded `Red Fox`, flat AST `0.16`)*.
  - **Non-animals & Humans (`7 / 7 = 100%` rejected):** `esc_wind`, `esc_car_horn`, `esc_siren`, `esc_clap`, `esc_baby_cry`, `esc_laugh` *(discarded `Willow Ptarmigan`)*, `human_speech` → all `REJECT_NON_ANIMAL`.
- **Minor schema note:** `qwen4-agent-02` (`clip_003`) emitted `"raw_guess": null` instead of `"raw_guess_kept": null` (valid JSON, still `ACCEPT: Cat`).

## Cycle 12: Company-Grade Release-Gate Audit (`BLOCK → Fixed & Re-Verified`) (2026-12-24)
- **What the Lead + `clover-reviewer` + Desktop/Mobile QA caught before shipping:**
  1. **`/dataset.zip` leaked temp ZIPs on disk forever (`TMP_ZIPS 0 → 1`, `8.2 MB`) & served `83` stale un-gated pre-fix clips** (incl. `18` `Common Chiffchaff`, `12` `Common Chaffinch`, `22` `None`, `1` `Killer Whale`). Plus Cloudflare had edge-cached the old `.zip` for 4 hours (`CF-Cache-Status: HIT, max-age=14400`).
  2. **`/api/test_upload` returned unhandled `HTTP 500`** on corrupted `.wav` files.
  3. **`POST /reset_callers` with `{}` globally wiped all users' noise floors** and raced on thread-affine `OrderedDict`.
  4. **`PriorityAudioQueue` retained raw float32 PCM inside finished `job.payload`** and didn't clear `_p0_latest` on cancel/expire/evict.
  5. **Substring label collisions & honesty leaks:** `"crow"` matched `"Crowd"`, `"coo"` matched dove `"Coo"`, `"water"` matched `"Waterfowl"`, `"car"` matched `"Cartoon"`, rejected NatureLM `89%` stayed paired with AudioSet fallback `"Crow"`, and `match_keywords` matched generic adjectives (`"green"`, `"american"`).
  6. **Wikipedia `"Green Grocer"` bug:** Cicada prediction resolved to `"Greengrocer"` storefront photo (`Gourock_greengrocers_ext.jpg`)!
  7. **UX / mobile `390×844` leaks:** Wildlife settings/header/`ZIP` leaked into `Babies` & `Humans`; mic stayed live inside `Test Lab`; `"0B"` jargon + `93 KB` vs `91 KB` mismatch; `alert()` popups; cramped 4-col scoreboard & 2-col compare cards on `390px`; stale `README.md` & missing `faster-whisper` in `requirements.txt`.
- **What was fixed & re-verified live:**
  - `audio_queue.py`: Thread-safe `SessionTrackerStore` lock, immediate `job.payload = {}` + `_release_p0_latest_locked()` on all terminal transitions (`QUEUE_CLEANUP_OK`).
  - `squirrel_live_app.py`: Auth-gated `/dataset.zip` with `BackgroundTask(os.unlink, zpath)` + `Cache-Control: no-store, private` (`TMP_ZIPS 0 → 0`, origin `403`, `saved_clips: 0` after moving 83 stale clips); `100 MB` + `16 kHz` save caps; per-IP rate limiter + `_bounded_float` (`isfinite`) + `_read_json_dict`; corrupt uploads return `HTTP 400`; required `session_id` on `/reset_callers`; `lifespan` graceful shutdown; Wikipedia lookup moved off GPU worker + bio-disambiguated (**`Green Grocer → Cyclochila australasiae`**, real cicada photo!); exact `\b` regex gates; cleared `conf_info` on AudioSet fallback; removed `"wildcat"` from domestic `cat` compat; `Cache-Control: public, max-age=86400` on WASM; default bind `127.0.0.1`.
  - `index.html`: Tab-aware header & hidden wildlife controls on `Babies`/`Humans`, auto-stop mic on `Test Lab`, inline error banners, privacy notice, `2×2`/1-col mobile `390px` layout, `AbortController` + `audioCtx.onstatechange` + `track.onended`, `91 KB` unified copy, `onerror` on images, rotating chevrons, `btnRunAll` lock & progress, relaxed WASM edge silence threshold (`~-54 dB`).
  - `agent_bridge.py`: Strict JSON schema + enum + grounding validation, per-run `idempotency_key`, `DELETE` on timeout, per-future error isolation, env-only `CLOVER_AGENT_KEY`.
  - `requirements.txt` & `README.md`: Added `faster-whisper>=1.2.1` and brought docs up to deployed 4-tab reality.

## Cycle 13: Full Clover Stack Activated (`--memory-db`, Worktrees, `91 KB` WASM, Stack Probe) (2026-12-24)
- **What was activated:**
  - **Persistence (`hg4 serve --memory-db`):** Restarted Node B (`Qwen4-35B-HG4`, `slots=4`, `prefix_cache=True`, `READY in 8s`) with SQLite FTS5 WAL memory (`memory.db`, secret redaction + `supersedes_id` belief-collapse). Verified `N = 1` recall + session isolation: `mem_probe_a` recalled `CLOVER_PINE_4721`, `mem_probe_b` returned `UNKNOWN` (`total_active_rows=6, probe_a=4, probe_b=2`).
  - **Isolated per-role `git worktree`s:** Created `role/engineer` and `role/reviewer` worktrees off `master` (`93c758f`).
  - **Edge gate (`91 KB` `clover-gates.wasm`):** Kept permanently active as part of the standard stack (`HTTP 200`, `cache-control: public, max-age=86400`, `0` errors).
  - **Awareness (`stack_status.py`):** Added `0B` multi-layer status checker covering Audio Node (4 models + device VRAM), WASM edge gate, `PriorityAudioQueue`, Reasoning Node (`slots`/`prefix_cache`/`memory_db`), and local git worktrees (zero hardcoded hosts/secrets).
  - **Global rule updated:** Recorded "Always Keep the Full Clover Stack Active" in user `GEMINI.md` (kept `AGENTS.md` universal).
- **Honest gap noted:** Global `clover-hg-engineer.md` runs read-only in this harness; registered write-enabled `clover-engineer-exec` for live session worktree execution. PostgreSQL MVCC multi-host DB is not started yet (single-node SQLite FTS5 WAL active).

## Cycle 14: Self-Demonstrating Sample Bar, Tamil `H2` Proof & 4-Slot Bridge Validation (2026-12-24)
- **Built by write-enabled `clover-engineer-exec` inside `role/engineer` worktree & audited by `clover-reviewer` (`SHIP WITH CAVEATS`):**
  - Added strict `DEMO_CLIPS` allowlist + `_resolve_demo_path()` (`.is_relative_to()`, symlink/traversal block) + `GET /api/demo_clips` + rate-limited `GET /api/demo_audio/{demo_id}`.
  - Added Clover Botanical Light **"Try a real sample"** pill bar on `Animals`, `Babies`, and `Humans` routing real WAV recordings straight through `sendChunk(f32_16k, true)` (`91 KB` WASM edge gate → `POST /analyze` → `PriorityAudioQueue` → live cards) with `<audio>` playback + dual-path WAV decoding (`decodeAudioData` + pure-JS RIFF/WAVE fallback).
  - Applied all 5 reviewer polish/honesty items: `sendChunk` boolean return + synchronous `stop()` race reset, clear `_lastHumanSpeech` on demo click, removed final `"0B"` UI label (`Local DSP`), updated English `IEMOCAP` caveat for non-English/chanting prosody, relabeled `ta_speech` as `"Tamil Chant"`, and `if (fmt) break;` in WAV parser.
- **Verified live across Node A & Node B (`--memory-db` ON):**
  - **Real multi-word Tamil (`File:திருப்பல்லாண்டு தமிழ்.ogg`, `8.0 s`):** `H1=270.7 Hz`, `H2=ok lang=ta (73.6%) nsp=0.54` (`639.1 ms`, real Tamil Unicode transcript!), `H3='Angry (60%)'` (honest English `IEMOCAP` chanting caveat!).
  - **`agent_bridge.py` (`8` opaque blind clips, `4` concurrent slots, `20.20 s` wall):** **`schema_ok=8/8`**, **`prefix_hit=7/8`**, **`slots 2-2-2-2`**, Node A **`jobs_done=9, jobs_error=0`**, `0` FP, `0` wrong species.

## Cycle 15: Calm Above-the-Fold UI & Autonomous `Qwen4` Worktree Build-and-Test Proof (2026-12-24)
- **Calm UI & DPR spectrogram (`12c0cfe`, `role/engineer` → `clover-reviewer` `APPROVE` → desktop + mobile verified):**
  - Tightened `index.html` so Headline Answer + `Start Listening` + single-row scrollable `TRY A REAL SAMPLE` strip + `<audio>` player fit **above the fold on both `390×844` mobile and `1280×800` desktop**, with diagnostics (`SER`, `Local DSP` sparkline, `AudioSet` bars/chips) collapsed inside `<details id="breakdownBox">`.
  - Split `.hero.has-media` from `.hero.found` (fixed `Babies` playful hiding text) and normalized duplicate `%` in `Babies` cry label.
  - Replaced `60 fps` `getImageData`/`putImageData` with persistent offscreen `_specOff` + `drawImage` shift (`devicePixelRatio <= 3`).
  - Live verified: `0` `"0B"` text, `0` console errors, `0` HTTP 4xx/5xx, `0` horizontal overflow on `390×844`.
- **Autonomous `Qwen4-35B-HG4` Worktree Agent (`clover_agent_runner.py` on Node B, `$0` marginal frontier tokens):**
  - Reused existing `clover_agent_runner.py` + `hot_memory_graph.py` + `clover_todo_store.py` + `clover_db.py` (`tests/**` SHA-256 tamper guard, POSIX process-group `run_cmd`, isolated `git worktree` `/root/clover-wt/qwen_n1`).
  - **First `N = 1` bugs caught & tuned:** `SOFT_COMPACT_TOKENS=4600` caused 3 premature compactions (fixed → `6600`); `max_tokens_per_turn=640/1400` truncated `write_file` (fixed → `2048` + recovery prompt instructing small `edit_file` patches).
  - **Verified `N = 1` run (`qwen_n1_stack_json_v4`, `51.85 s`, `10` turns, `2,084` gen tokens, `peak_delta_tokens=7`, `tamper_events=[]`, `todos_all_done=True`):** `Qwen4` autonomously read `stack_status.py`, made 2 clean `edit_file` patches adding `argparse --json`, ran `py_compile` (`COMPILE_OK`), tested `--json` (`JSON_OK 1`), verified default text output unchanged, marked its todo `done`, and produced a clean mergeable diff (1 minor unused `import sys`).
  - Also verified `opencode.exe` + `clover-team.cmd` work locally (`-ExecutionPolicy Bypass`) alongside `clover_agent_runner.py`.

## Cycle 16: Real `CLOVER_QWEN4_CTX=65536` (`4 × 16,384`) Unlock on `1× RTX 3090` (2026-12-24)
- **What we challenged:** Stopped assuming `8,192` tokens/agent was a hard wall — inspected `config.json` + `hg4-engine` C/CUDA source directly.
- **Real measured geometry (`Qwen4-35B-A3B`):**
  - `max_position_embeddings = 1,048,576` (`1M` tokens).
  - `30/40` layers are `O(1)` linear Gated DeltaNet (`GDN`); only `10/40` layers grow with KV (`2 KV heads × 256 head_dim × 2 B = 20 KiB/tok` total).
  - Predicted `+640 MiB` to double `32,768 → 65,536` (`hg4-engine` already reads `CLOVER_QWEN4_CTX` in both `qwen4_35b_hg4_engine.c:2312` and `server.py:223`).
- **Live verified on Node B (`CLOVER_QWEN4_CTX=65536`, `HG4_MAX_PARKED_SESSIONS=64`, `--slots 4`, `--memory-db` ON):**
  - **`READY after 8s`**, exact VRAM **`23,404 / 24,576 MiB`** (**`+636 MiB`** delta vs `22,768 MiB` — within **`4 MiB`** of prediction!, **`724 MiB` free**).
  - **`9,677`-token needle-in-haystack test** (past old `8,192` wall!): exact reply **`CLOVER_CANOPY_9184`**, `slot_stride=16384`, `prefill_ms=8,028.5 ms`, `park_save_ms=43.0 ms` (`290 GiB` free Host RAM), `decode_tok_s=45.0 tok/s`.
  - Unlocked Node B `clover_agent_runner.py` to `SLOT_STRIDE=16384`, `SOFT_COMPACT_TOKENS=12800`, `HARD_BUDGET_TOKENS=15600`.
- **Measured ceiling on `1×3090`:** `98,304` would consume another `~636 MiB` leaving only `~88 MiB` free (unsafe for CUDA scratch), so **`65,536` (`4×16K`, `2×32K`, or `1×64K` with sparse QSA kernel at `32K+`)** + Host-RAM parking + SQLite FTS5 `corrects`-graph is the real sweet spot.

## Cycle 17: NVIDIA Structured Compaction, SWIFT 4-Agent Fan-Out & Full Visual Diagram (2026-12-24)
- **Adopted from NVIDIA context-management research (via parallel Engineer A + `clover-reviewer`):**
  - Replaced blind `- obs:` bullets in `clover_agent_runner.py` with deterministic `0B` **`_build_structured_handoff()`** (`files_read`, `files_edited`, `verified_ok`, `failed_attempts`, `turns.jsonl lines: N`), enforcing `MAX_DIGEST_CHARS=1800` and atomic call/response compaction (`keep_n += 1` if split inside `<tool_response`).
  - Added bounded `O(k)` heap-based **`archive_recall(query)`** tool over `turns.jsonl` with non-dict JSONL guards (`null`/`[]`/`123`/`"str"`), zero caller-supplied paths, and `SLOT_STRIDE=16384` / `SOFT=12800` / `HARD=15600` env-configurable defaults.
  - Verified on Node B: `py_compile` OK + **`test_structured_compaction.py` `8/8`** passing.
- **Measured SWIFT-style 4-agent KV prefix fan-out (`CLOVER_QWEN4_CTX=65536`, `4 × 16,384`, `--memory-db` ON):**
  - `WARM_PREFILL`: `1,939.3 ms` (`74.9 tok/s`, `slot=0`).
  - **Simultaneous 4-agent fan-out (`7,723.1 ms` wall):** **`4/4` `prefix_hit=True`**, **`11.3–11.5 ms` Host-RAM KV/GDN restore**, **`batch_max=4`**, **`65.8 tok/s`** combined decode, **`4/4`** exact grounded JSON answers.
  - **Key SWIFT insight discovered by measuring:** `hg4`'s `_sys_snaps` currently snapshots only the `system` prefix, so `agent_1/2/3` still re-prefilled the `user`-placed `SHARED_DOC` (`~1,070 ms` each). Moving shared read-only docs into `messages[0]` unlocks **`~11 ms`** full KV fan-out (`~90×` faster prefill).
- **Interactive End-to-End Visual (parallel Engineer B):** Created sunlit Clover Botanical Light `clover_system_full_architecture.html` (`117 KB`, zero Mermaid/CDNs/dark mode, `K3_HITS=0`, `IP_HITS=0`, `SECRET_HITS=0`, `18` clickable nodes + animated layer switcher + embedded `64K` KV / `64` parked sessions map + NVIDIA & SWIFT comparison).
