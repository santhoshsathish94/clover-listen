# TODO — Clover Wildlife Listener

## Done (Verified Live)
- [x] Download `EarthSpeciesProject/NatureLM-audio` (`1.5G`) + ungated `unsloth/Meta-Llama-3.1-8B-Instruct` (`15G`) to `/dev/shm`
- [x] Fix `transformers==4.46.3` + `peft==0.13.2` compatibility (`apply_chunking_to_forward`)
- [x] Fix fast tokenizer (`use_fast=True` monkey-patch) & skip `4096×4096` CPU `mean_resizing`
- [x] Wire `https://listen.cloverframework.com` via existing named Cloudflare tunnel (backup at `/root/.cloudflared/config.yml.pre-listen.bak`, `api.cloverframework.com` untouched)
- [x] Build 0B wind/noise gate (`7/7` silence/wind/hiss blocked vs 4 real wildlife calls passed)
- [x] Clear 26 old pre-fix clips to `/root/squirrel_dataset_old_bak/` (`saved_clips: 0`)
- [x] Add Wikipedia species photos (incl. redirect fallback for `Green Treefrog`), call-type pills, and captions (`11/11` photos loaded)
- [x] Run 13-clip honest benchmark (`10/13 = 76.9%`, revealing `Gray Wolf → Common Chiffchaff` & `Jazz → Humpback Whale`)
- [x] Redesign UI in Clover Botanical Light theme matching `cloverframework.com`
- [x] Add `1.3M+` iNaturalist live random sound fetcher + upload-any-audio endpoint
- [x] Create matching Antigravity plugin theme: `clover-botanical-theme` (`~/.gemini/config/plugins/clover-botanical-theme/`)
- [x] Initialize local git repo, `README.md`, `TODO.md`, and `GROWTH.md`

- [x] Complete 13-clip exact logit confidence calibration (`task-2203`) + live iNaturalist pull (`Eurasian Woodcock`, `min_prob=0.999`)
- [x] Switch gate from geo-mean `conf` to **`min_prob >= 0.80`** (`100%` precision: `10/10` right answered, `3/3` wrong silenced, `2/2` noise blocked!)
- [x] Complete `clover-reviewer` audit & apply security/DoS/DSP/EOS/UI fixes (`async` offload, SSRF allowlist, streamed upload cap, UUID temp isolation, `NaN` check, `128001/128009` EOS, `attns.long()`, anti-aliased downsampler, `save_active` default OFF)

## Next (Requires Human Direction)
- [x] Create **public** GitHub repo (`santhoshsathish94/clover-listen`) with self-host guide & `requirements.txt` so anyone can run on their own 24 GB GPU
- [x] Add calibrated **`MIT/ast-finetuned-audioset-10-10-0.4593` (`15 ms`, `348 MiB` VRAM)** pre-gate — detects **human voice / imitation**, **infant cries/babbling**, **music/vehicles/water/noise** cleanly before `NatureLM-audio` runs!
- [x] Run full 34-case unseen `ESC-50` + Wikimedia E2E audit across **Babies, Humans, and Animals** over live HTTPS, fix all 4 real failures, and re-verify (`Babies 7/7`, `Animals 13-clip 11/2 unsure/0 wrong`, `ESC crow -> Crow 84%`, `ESC frog -> Frog 95%`, `ESC cat -> Cat 74%`)
- [x] Build & unit-test `audio_queue.py` (`6/6` pass in `0.326 s`: partitioned `P0`/`P1`, `K=3` fairness, `P0` coalescing, `idempotency_key`, caller isolation, deadline expiry, terminal-only eviction)
- [x] Run `N = 1` + `N = 10` concurrency pilot on Node A (`NatureLM + AST` queue: `11/11`, `0` err, `17,074.8 MiB` peak) and live `Qwen4-35B-HG4` on Node B (`22,704 MiB`, `slots=4`, `READY in 12 s`)
- [x] Verify live two-GPU **`Qwen4` ↔ queued `NatureLM + AST`** E2E (`8/8` clips, `23.53 s`, `78.6–81.9 tok/s`, `7/8` prefix hit, `0` errors; `Qwen4` even caught `cat_meow` wild-species overreach!)
- [ ] Next cleanup in `agent_bridge.py`: raise `max_tokens` to `260`, use opaque `clip_id`s (no label leakage), and exercise all 4 concurrent `Qwen4` slots
- [ ] Optional: `Humans` tab specialist cycles (`H1` `0B` pitch/prosody, `H2` `faster-whisper` Tamil/English, `H3` speech emotion)
- [ ] Optional: embed Clover's `99 KB` **in-browser RGB + 16 kHz audio WASM** organ as a sub-`10 ms` client-side edge gate ahead of server inference
- [ ] Cleanup when done testing: remove `listen.cloverframework.com` ingress rule (or point it to a static "GPU sleeping — self-host here" notice page) + stop rented RTX 3090 (`$0.20/hr`)
- [ ] Optional: add **regional/city GPS species prior** (e.g. India / Chennai) so European birds stop leaking into urban detections
- [ ] Optional: add WebSocket + VAD trigger for sub-second response instead of fixed `4s` HTTP chunks
- [ ] Optional: record real backyard wildlife clips → run **blind unobstructed acoustic geometry** (Cluster + `A → B` turn structure)
- [ ] Cleanup when done testing: remove `listen.cloverframework.com` ingress rule + stop rented RTX 3090 (`$0.20/hr`)
