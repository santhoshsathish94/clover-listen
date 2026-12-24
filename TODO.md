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

## In Progress
- [ ] Complete 13-clip exact logit confidence calibration (`task-2203`) + verify live iNaturalist pull
- [ ] Set default `min_conf` from measured separation between right vs wrong predictions (not guesswork)

## Next (Requires Human Direction / Reviewer Sign-Off)
- [ ] Run `clover-reviewer` audit on confidence gate + iNaturalist SSRF/download safety + optional passcode/Access protection for `listen.cloverframework.com`
- [ ] Create GitHub repo (`santhoshsathish94/clover-listen`, private or public — awaiting user Direction) and push
- [ ] Optional: add **regional/city GPS species prior** (e.g. India / Chennai) so European birds stop leaking into urban detections
- [ ] Optional: add WebSocket + VAD trigger for sub-second response instead of fixed `4s` HTTP chunks
- [ ] Optional: record real backyard wildlife clips → run **blind unobstructed acoustic geometry** (Cluster + `A → B` turn structure)
- [ ] Cleanup when done testing: remove `listen.cloverframework.com` ingress rule + stop rented RTX 3090 (`$0.20/hr`)
