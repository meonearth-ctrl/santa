# Santa — technical summary

Base: [`drajb/whisper-local`](https://github.com/drajb/whisper-local) at commit
`651c1dddfcad5b05706413bc2dfeaecf6532a90c` (v0.20.0, MIT, © Rohit Burani —
licence and attribution unchanged). All Santa work is on the local branch
`santa`; nothing in the original app was rewritten.

## What the repository already had (reused)
* faster-whisper engine, model registry and cache checks, whisper.cpp backend stub
* macOS/Windows desktop dictation: global push-to-talk hotkey (Fn+Ctrl),
  recording, paste-at-cursor, auto-send off by default, menu-bar icon,
  per-app rules, voice commands, settings/history windows
* a localhost OpenAI-compatible server (`--serve`), smoke-test suite (≈260 tests)

## What Santa adds
```
src/whisper_key/santa/
  languages.py      UI language modes -> Whisper params; Hinglish strategies (no invented codes)
  romanize.py       optional Devanagari -> Hinglish Latin heuristic (raw text kept)
  textproc.py       NFC, script detection/warnings, script-aware light cleanup
  audio_input.py    upload validation, PyAV decode (m4a/mp3/webm/ogg/…), limits, temp cleanup
  models.py         model catalogue (multilingual only), background download/load, one model reused
  accel_cpp.py      Metal fast path (whisper.cpp large-v3-turbo q5_0), pause-based splitting,
                    byte-level UTF-8 reassembly, reject-and-fallback on damaged output
  accel_parakeet.py optional English-only engine: NVIDIA Parakeet TDT v2 via parakeet-mlx
  live.py           hotkey dictation: cuts long recordings at pauses and sends pieces while
                    the user is still speaking
  service.py        transcription service: file-based jobs, two lanes (interactive max 3
                    pending; batch for watch folder/big uploads), cancel, TTL, engine routing
                    (GPU per ≤28 s piece, failing piece redone on CPU), export, optional history
  settings.py / history.py   JSON in ~/Library/Application Support/Santa (outside the repo)
  server.py         stdlib HTTP server on 127.0.0.1:8765 + JSON API + static UI
  cli.py            `santa` command (single instance, opens browser, logging)
  desktop_bridge.py Whisper Local hotkey app -> Santa server (backend "santa")
  dictation.py      `santa-dictation` command (+ floating pill, headless permission prompt)
  floating_pill.py  always-on-top non-activating NSPanel assistant (click-to-dictate,
                    level bars, status, language chip); replaces the Tk overlay on macOS
  export.py         <name>.json / .srt / .error.txt transcript files (atomic writes)
  watch.py          watch folder: settled-file detection, skip already-exported files
  web/              index.html, app.js, style.css, recorder-worklet.js (no framework)
src/whisper_key/main.py      +5 lines: `whisper.backend: santa` selects the bridge
tests/test_santa.py          40 focused tests (fake model; plumbing, not accuracy)
tests/test_santa_speed.py    faster dictation: PCM endpoint, live pieces, Parakeet routing, clipboard
santa-app/                   launchers, installer, uninstaller, dev/eval scripts
docs/santa/                  this document, user guide, evaluation, Phase 2 plan
pyproject.toml               `santa`, `santa-dictation` scripts; `santa-gpu` extra (pywhispercpp)
```

### Separation of concerns
* **Audio capture**: browser (AudioWorklet → 16 kHz WAV) for the window;
  whisper_key's sounddevice recorder for the hotkey. Both deliver bytes to the
  same service. **Audio-file ingestion**: `audio_input.py`.
* **Recognition & model management**: `models.py`, `accel_cpp.py`.
* **Language & output-script preferences**: `languages.py`, `romanize.py`.
* **Transcript processing**: `textproc.py` (optional, never destructive).
* **Desktop/OS integration** (hotkeys, clipboard, paste): stays in whisper_key;
  the service never imports it — so phone requests (Phase 2) can use
  transcription without being able to control the computer.
* **Storage**: `settings.py`, `history.py` (history off by default, audio never stored).
* **Service interface for Phase 2**: `service.py` + the JSON API in `server.py`.

### Engine routing (per job)
1. Uploads are streamed to a private temp file (never held in memory); decode +
   validate (size/duration limits from Settings, silence → clear error).
2. If *Engine = Automatic*, model = Large-v3 Turbo and the Metal path is ready:
   clips ≤ 28 s go straight to whisper.cpp; longer audio is split with Silero
   VAD at pauses into ≤ 28 s pieces (language detected once on the first piece
   then fixed). Output is rebuilt from raw UTF-8 bytes; any U+FFFD → whole job
   redone on the CPU.
3. Otherwise faster-whisper (CTranslate2 int8, 8 threads) with VAD filter.
4. `task` is always `transcribe` (never translate). Raw text, cleaned text and
   (Hinglish) romanized text are all returned.

### Security / privacy
* Binds 127.0.0.1 only; CLI refuses other hosts. Host-header allow-list
  (DNS-rebinding), `X-Santa` header + same-origin check on every write,
  body-size caps, CSP `default-src 'self'`, `nosniff`, no-referrer.
* No telemetry (HF telemetry disabled), no cloud calls after model download.
* Logs contain sizes/timings, never transcript text or audio.
* Settings, history, logs, venv live outside the repo; `santa-app/.gitignore`
  excludes recordings and eval outputs.

## Added 2026-09-28: iPhone, output language, speakers, paths/links

| Module | What it does |
|---|---|
| `phone.py` | Name-constrained local CA + 397-day leaf, `.mobileconfig`, paired-device store (token hashes only), rate limiter, QR SVG, cookie/Bearer parsing |
| `phone_access.py` | Second `SantaServer` (TLS, port 8766, private-network clients only), address watcher that re-issues the leaf, `caffeinate -i`, 10-minute plain-HTTP profile download on 8767 |
| `server.py` | One handler, two modes. Phone mode: device token on every API call, Origin/Host allow-list, no paths/folders/models/quit/pairing, limited settings keys; `?wait=&format=text` one-request mode for Shortcuts |
| `translate.py` | Argos Translate packages run with ctranslate2 + SentencePiece (no torch). hi/bn/ar → en, en → ar, hi/bn → ar via en. Downloaded once per pair into `models/translate/` |
| `speakers.py` | sherpa-onnx diarization (pyannote seg-3.0 + 3D-Speaker CAM++ zh_en, cluster threshold 0.7), segment ↔ turn assignment, labels, dialogue text, `VoiceBook` voiceprints (`voices.json`, cosine ≥ 0.55) |
| `links.py` | Pasted path validation, link download (direct media via urllib, pages via yt-dlp audio-only), SSRF guard on every hop |
| `service.py` | `submit_source()`, per-job options (`output_language`, `diarize`, `num_speakers`), `downloading` / `speakers` / `translating` states, speakers only for files, watch folder never translated, `enroll_voice` / `enroll_from_job` |
| `export.py` | `speaker` per segment, `speakers` summary, `translation` block; SRT lines `[Speaker N] …` |
| `web/` | Pairing screen, Output select, Read aloud (Web Speech API, local voices only), Share, Files & links queue, Known voices, Set up iPhone dialog, PWA manifest + icons, 375 px layout |

Extra dependencies: `pip install -e .[santa-extras]` (sherpa-onnx, sentencepiece,
cryptography, segno, yt-dlp). Check everything on the Mac against the running
server with `python santa-app/dev/extras_check.py [translation|speakers|phone]`.

## Added 2026-10-26: Wispr-Flow-style clean-up, grammar, all languages, no limits

| Feature | Where | How |
|---|---|---|
| Clean-up levels `off` / `clean` / `grammar` (setting `polish`, replaces the old `cleanup` flag) | `santa/polish.py`, `service._polish` | Runs after recognition on the native-script text; Hinglish romanization is redone from the polished wording. Raw text is never touched. |
| Rule-based clean (any script) | `polish.remove_hesitations`, `polish.clean_text` | Hesitation sounds per script (Latin, Devanagari, Bengali, Arabic) matched with whitespace/punctuation look-arounds, because `\b` breaks inside Indic words. Stutter + self-correction rules (`dictation_cleanup`) only for English: Hindi/Bengali reduplication and French "nous nous" are grammatical. |
| Grammar (any language) | `polish.OllamaPolisher` | Local Ollama `/api/chat`, `temperature 0`, text wrapped in `<transcript>` tags, system prompt forbids translating, answering or changing script. Text over 1,500 characters goes in sentence-aligned pieces, so there is no length limit. |
| Guards | `polish.guard_reason` | The answer is discarded (→ `clean` + a note in `result.polish.note`) when it is empty, looks like a chat reply, grows > 1.6× or shrinks < 0.4×, loses a script that was ≥ 15 % of the input, or introduces a new one. |
| When it runs | `service._wants_polish` | Dictation (`recording`, `api`) always; files/links only with `polish_files`; never `watch` (Hiring Right) or speaker-separated results. |
| Every Whisper language | `languages._MORE_LANGUAGES` | 95 extra modes = faster-whisper's `_LANGUAGE_CODES` (a test pins this). Expected script for warnings where unambiguous; RTL for Arabic-script, Hebrew and Yiddish. `textproc` knows 24 scripts. Web picker uses two optgroups; the capsule has a *More languages* submenu. |
| No limits | `settings.upload_limit_bytes`, `duration_limit_seconds`, `dictation.py` | `0` = unlimited upload size / audio length; santa-dictation lifts Whisper Local's 900 s recording cap once; the bridge timeout grows with recording length. |

Not verified here: output quality of a real Ollama model (the build container
cannot download one). Tests use a fake Ollama HTTP server for the protocol,
splitting and guards. Check on the Mac with `ollama pull gemma3:4b`.

## Added 2026-12-18: faster dictation (ideas from FluidVoice, no code taken)
FluidVoice (GPLv3, Swift) was read for its latency techniques only. Its fast
model family (Parakeet / Fluid Speech) has no Hindi, Arabic or Bengali, so
Whisper stays Santa's engine; Parakeet is an English-only option.

| Change | Where | Notes |
|---|---|---|
| One request per dictation | `desktop_bridge.SantaHttpEngine`, `server._dictate`, `service.submit_samples` | Raw 16 kHz 16-bit PCM in, finished job out (`POST /api/dictate?wait=120`). Replaces WAV → settings GET → upload → temp file → PyAV decode → 80 ms polling. Language comes from Santa's settings server-side. 202 + polling only if a job outlives the wait. |
| Silent taps skipped | `audio_input.is_silent_clip` | Clips ≤ 4 s with peak < 0.01, RMS < 0.002 and every 20 ms frame RMS < 0.0045 never reach the server. |
| Stage timings | `service._run` → `result.timings` | `queued / decode / transcribe / polish / total` (+ `live_pieces`), logged and printed by the dictation console; never text. |
| GPU warm-up | `accel_cpp.MetalAccelerator._warmup` | One decode of 1 s of silence after loading, so Metal's first-use setup isn't paid by the first dictation (the CPU model already did this). |
| Clipboard restore off the critical path | `clipboard_manager._schedule_restore` | Timer instead of `sleep(0.5)`; skipped if the user copied something new; a second paste before the restore carries the original forward. |
| Transcribe while speaking | `live.py`, `dictation._live_transcription`, `service.add_live_piece` / `_finish_live` | Every 1 s: once ≥ 20 s of new audio wait, cut in the middle of the quietest 0.4 s stretch (8–27 s into the piece, never in the last 0.8 s; forced at 27 s). Pieces get the recorder's normal processing and go to `POST /api/dictate/piece?session=&index=`; the server recognizes them in order on a per-session thread. Stop returns only the tail, tagged with the session (`LiveTail`), and `/api/dictate?session=` joins pieces + tail on one timeline before polish/history. Auto-detect is fixed by the first piece. A failed piece is redone once; a failed send leaves the audio in the recording. Under ~20 s nothing changes. |
| Parakeet for English (opt-in) | `accel_parakeet.py`, setting `english_engine` | Only for dictation with language = English; files, other languages and any failure use Whisper. Samples in memory (`get_logmel` + `generate`, no ffmpeg), 0.25 s lead silence, warm-up, pause-split past 60 s. No custom vocabulary. Compare on the Mac with `santa-app/dev/bench-english.command` before switching. |
| Grammar model latency | `polish.OllamaPolisher.warm`, `/api/dictate/warm` | Key press → server loads the model with the system prompt (`num_predict 1`, at most every 2 min; retried after a failure). < 4 words → rules only. `num_predict = chars + 64`; an answer stopped by that limit is rejected. `keep_alive 30m` as before. |

Not verified here: any timing on the Mac (this container has no Apple GPU,
microphone or Ollama), and Parakeet's real output (MLX is macOS-only). All
plumbing is covered by `tests/test_santa_speed.py` with fakes.

## Hardware findings (Apple M5, 16 GB, macOS 26.6)
* CTranslate2 has no Metal backend → faster-whisper runs on CPU (int8).
  CT2's default uses 4 threads; 8 measured ~20 % faster → Santa uses cores−2 (max 8).
* whisper.cpp (pywhispercpp 1.5.1 wheel) reports `MTL: EMBED_LIBRARY = 1`, i.e. Metal.
  It is ~4× faster for short clips but in timestamp mode produced a duplicated
  phrase + split character on a 15 s Hindi clip, and in timestamp-less mode
  dropped text beyond 30 s. Hence: timestamp-less, ≤ 28 s pieces, byte
  reassembly, and CPU fallback. Details and numbers: `EVALUATION.md`.

## Commands
| Command | Purpose |
|---|---|
| `santa` | start server + open browser (`--port`, `--no-browser`, `--model`) |
| `santa-dictation` | hotkey dictation into any app via Santa |
| `python -m pytest tests/test_santa.py tests/test_smoke.py` | tests |
| `python santa-app/dev/bench.py --model large-v3-turbo` | CPU benchmark |
| `python santa-app/dev/bench_cpp.py --beam 5 --no-timestamps` | Metal benchmark |
| `python santa-app/dev/e2e_service.py` | end-to-end service check |
