# Karaoke Video Generator

Turn a song or a music video into an editable karaoke video in the style of Japanese karaoke machines, from a local web application.

The application separates vocals, transcribes and aligns lyrics, extracts the vocal melody, and renders a 720p MP4 with a two-row telop, a smooth colour wipe, furigana, count-in dots and an optional pitch guide. A 4-minute song takes about 70 seconds on a Strix Halo APU. The generated timing remains editable: lines and words can be corrected, nudged, locked, or tapped in against the vocal track before rerendering.

## From audio to finished video

| 1. Upload and choose an ASR backend | 2. Review lyrics and timing | 3. Render the karaoke video |
| --- | --- | --- |
| <img src="docs/assets/upload.png" alt="Song upload screen with transcription backend selection" width="440"> | <img src="docs/assets/timing-editor.png" alt="Timing editor populated with aligned lyrics" width="440"> | <img src="docs/assets/final-video.png" alt="Finished karaoke video with an active word highlight" width="440"> |

<img src="docs/assets/joysound-style.png" alt="Rendered frame: pitch guide on top, upper-left line being wiped in blue with a white outline, next line waiting lower-right with furigana" width="720">

## What works

- **Machine-style telop.** Two fixed rows (upper flush left, lower flush right) that are replaced alternately, so the next line is readable while the current one is sung. Unsung text is white on a dark outline; the wipe turns it to a colour fill with a white outline and moves through each character at the pace it is sung. Furigana is generated for kanji and wiped with its base. Count-in dots run out when the singing starts, a title card covers the intro, and the pitch guide shows note bars with a moving cursor.
- **Audio or video input.** Upload a music video and its picture becomes the backdrop; upload audio and you get a gradient, or supply your own image or looping video.
- Complete browser workflow for uploading audio, monitoring six processing stages, editing timing, previewing the result, and downloading MP4, MIDI, and timing JSON artifacts.
- BS-RoFormer vocal/instrumental separation through UVR model weights, run by a rewritten half-precision inference path (about 7x real time on a Radeon 8060S). A karaoke-specialised Mel-Band RoFormer can be selected instead, or combined with it.
- Three transcription paths: local Qwen3-ASR (default; served by [gufo](#qwen3-asr-through-gufo) when it is installed, in-process otherwise) with English, Japanese, Korean, Mandarin, and Cantonese support, OpenAI Whisper, and local Whisper.cpp with optional Silero VAD.
- Lyric timing by Qwen3-ForcedAligner. Supplied lyrics are matched to the transcript with a global sequence alignment, then force-aligned in short windows at three window sizes whose results are voted on. The resulting line blocks are then re-flowed onto every sung phrase, so a chorus the sheet omits is detected and repeated rather than skipped; when an LLM is configured it proposes the whole phrase-to-line map, including the repeated blocks, and text similarity is the fallback.
- Editable line- and word-level alignment. The UI includes tap-to-time, global and per-item nudging, line locks, overlap warnings, lyrics replacement and realignment, and separate `display_start` / `sing_start` controls.
- TorchCrepe F0 extraction, MIDI export, synthesized melody guidance, an optional pitch-bar guide, and editable melody exclusion zones.
- Resumable filesystem-backed projects. Completed stages are cached, and a rerun can start from any selected stage without a database, queue, or cloud runtime.

## Pipeline

```text
audio or video upload
    -> normalize audio (the video stream, if any, is kept as the backdrop)
    -> separate vocals / instrumental (BS-RoFormer)
    -> transcribe the vocal stem in voice-activity chunks (Qwen3-ASR)
    -> match supplied lyrics to the transcript, force-align lines and characters
    -> extract F0 and write MIDI
    -> render ASS + melody guide + MP4
    -> edit timing and rerender
```

Each project keeps its inputs, state, intermediate artifacts, edits, and renders under `data/projects/{project_id}`. `edited_lyrics.json` is the source of truth after a manual edit, so model output is preserved separately from user corrections.

## Reference performance

A 3:54 Japanese song with supplied lyrics, uploaded as an MP4, on an **AMD Ryzen AI Max+ 395 with Radeon 8060S (Strix Halo, gfx1151)**, ROCm PyTorch 2.9.1, balanced separation preset, Qwen3-ASR through gufo. Cold start, models loaded from disk:

| Stage | Before | Now |
| --- | ---: | ---: |
| Normalize audio | 0.2s | 0.2s |
| BS-RoFormer stem separation | 6m 13s | 33.6s |
| Transcription | 5m 40s | 16.9s |
| Lyric alignment | 0.2s | 3.8s |
| Melody extraction + MIDI | 4m 24s | 5.5s |
| 720p video render | 29s | 9.8s |
| **Total** | **16m 46s** | **1m 10s** |

"Before" is the same song in the previous version of this project, from the stage timestamps in its `project.json`. Measured with `scripts/bench_pipeline.py`, which runs the whole pipeline in a scratch directory and prints these timings.

Where the time went:

- **Separation.** The reference BS-RoFormer forward pass rebuilt its rotary tables on every call and ran in fp32. `services/engine/separation/fast_roformer.py` runs the same weights in fp16 with cached rotary tables and fused attention (65 dB SNR against the fp32 reference, inaudible), with the STFT and band normalisation kept in fp32.
- **Transcription.** Only the sung parts are transcribed, in 8-second voice-activity chunks, by a native Strix Halo engine.
- **Melody.** MIOpen's exhaustive convolution search cost one to two minutes for every new input shape. The API sets `MIOPEN_FIND_MODE=FAST` and CREPE now runs in fp16 with one fixed batch shape.

### Timing accuracy

Line start times against two projects whose timing had been corrected by hand in the editor (the hand taps sit 0.3 to 0.5 s ahead of the vocal onset, so "within 1 s" is the meaningful column):

| Song | Version | Lines matched | Median error | Within 0.5s | Within 1s |
| --- | --- | ---: | ---: | ---: | ---: |
| Japanese, 70 lines | before | 26 / 70 | 0.66s | | |
| | now | 68 / 70 | 0.34s | 62% | 81% |
| Korean, 51 lines | before | 45 / 51 | 1.42s | 13% | 33% |
| | now | 51 / 51 | 0.35s | 78% | 100% |

"Lines matched" counts the hand-timed lines that the output contains with the same text. Most of the Japanese lines still off by more than a second are a shouted group chorus that the recogniser transcribes as different words, so nothing anchors them; that is the case the LLM matching step below is for. Expect to nudge a few lines in the editor on songs like that.

### Supplied lyrics with missing repeats

A lyric sheet often lists a chorus once even when the song sings it several times, or omits a repeat in the middle. Two steps handle that:

- **Phrase re-flow.** The aligner's contiguous line blocks are re-flowed in order onto the sung phrases, so a phrase the anchor step skipped cannot shift the rest of the sheet.
- **LLM phrase map (when configured).** The model gets one entry per sung phrase and returns the official line numbers sung there, repeating an earlier block when a chorus comes back. The answer is repaired and validated (every supplied line once, in order; indices in range; no phrase over-stuffed). It is used when it restores repeats, or when it agrees with the deterministic placement on a complete sheet; otherwise the deterministic result stands. Without an LLM, text similarity picks the repeated block.

Against the hand-timed Korean project:

| Supplied sheet | Before | After |
| --- | --- | --- |
| 51 lines (complete) | 51/51, median 0.36 s, P90 0.76 s | 51/51, median 0.31 s, P90 0.57 s, max 0.81 s |
| 45 lines (final chorus omitted) | 45/51, drift up to 21 s | 51/51, median 0.31 s, P90 0.57 s, max 0.81 s |
| 35 lines (middle and final chorus omitted) | — | 51/51, median 0.31 s, P90 0.57 s, max 0.81 s |

`scripts/bench_alignment.py PROJECT_DIR` reproduces these against `transcript/edited_lyrics.json`. On the 70-line Japanese project the LLM map agreed with the deterministic placement for only 84 % of lines, so it was ignored and the existing placement was kept; the guard is what keeps a mistaken map from moving good lines.

## Run locally

### Requirements

- Python 3.12
- Node.js 20+
- FFmpeg and FFprobe
- A supported transcription backend
- BS-RoFormer checkpoint, YAML configuration, and a compatible UVR checkout for real stem separation

ROCm is optional, but strongly recommended for BS-RoFormer, Qwen3-ASR, and TorchCrepe acceleration on AMD hardware. The subtitle renderer measures glyphs with Pillow from the fonts fontconfig resolves, and expects Noto Sans CJK (`fonts-noto-cjk` on Debian and Ubuntu).

### 1. Install the backend

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Configure at least one transcription backend in `.env`:

```dotenv
# local Qwen3-ASR (default) and the forced aligner used for all timing
QWEN_ASR_MODEL_PATH=/path/to/Qwen3-ASR-1.7B
QWEN_ASR_FORCED_ALIGNER_PATH=/path/to/Qwen3-ForcedAligner-0.6B

# or cloud transcription
OPENAI_API_KEY=...

# or local Whisper.cpp
WHISPER_CPP_BIN=/path/to/whisper-cli
WHISPER_CPP_MODEL=/path/to/ggml-model.bin
WHISPER_CPP_VAD_MODEL=/path/to/ggml-silero-vad.bin
```

#### Qwen3-ASR through gufo

When a `gufo` binary is found (`GUFO_BIN`, `PATH`, or `~/ai/gufo/result/bin/gufo`), the Qwen3-ASR backend starts a private `gufo serve asr` on a free port for the duration of the transcription and stops it afterwards, so it does not disturb a gufo service you already run. Set `GUFO_ASR_URL` to use a running server instead, and `GUFO_ASR_MODEL` if the model is not at `QWEN_ASR_MODEL_PATH`. Without gufo the same model runs in-process through `qwen-asr`.

#### Optional: LLM lyric matching

Set `LYRICS_LLM_MODEL` (or rely on an existing `OPENAI_MODEL`) to let a language model help with the cases text matching cannot decide. Any OpenAI-compatible chat endpoint works; a configured model that the key cannot access is replaced by the first model the endpoint lists.

```dotenv
LYRICS_LLM_MODEL=your-model-id
LYRICS_LLM_BASE_URL=https://your-endpoint/v1
LYRICS_LLM_API_KEY=...
```

The lyric lines and the transcript text are sent to that endpoint. It anchors lines the recogniser misheard, and it proposes the full phrase-to-line map that restores a chorus the sheet omitted. Every answer is repaired and validated before use, and it is only preferred over the deterministic placement when it adds repeats or agrees with that placement; a failed, malformed or implausible reply falls back to text similarity, so alignment still works with no LLM configured. Use a capable model: Qwen4-35B-A3B mapped all 25 benchmark phrases exactly, while a small cloud model collapsed the repeated chorus. A local Qwen4 served by gufo-native:

```dotenv
# cd ~/ai/qwen4-unc/release && PORT=8080 THINK=off ./serve-native.sh
LYRICS_LLM_MODEL=Qwen4-35B-A3B-Uncensored
LYRICS_LLM_BASE_URL=http://127.0.0.1:8080/v1
LYRICS_LLM_API_KEY=local
```

For AMD ROCm 7.2.1, `scripts/install_rocm721_torch.sh` installs the pinned PyTorch wheel set used by this project.

### 2. Configure BS-RoFormer

Point the adapter at the UVR repository and model assets:

```dotenv
UVR_REPO_PATH=/path/to/ultimatevocalremovergui
UVR_BSROFORMER_CKPT=/path/to/model_bs_roformer.ckpt
UVR_BSROFORMER_YAML=/path/to/model_bs_roformer.yaml
BSROFORMER_SPEED_PRESET=balanced
```

Available presets are `fast`, `balanced`, `quality`, and `safe`; they set the overlap between chunks. If these assets are absent or the UVR module cannot be imported, the adapter enters a fail-soft development mode and copies the mix to both stem outputs so the remaining workflow can still be exercised. That mode does **not** remove vocals; verify the model paths before evaluating output quality.

`SEPARATION_MODEL` picks the model: `bs_roformer` (default), `karaoke` (a Mel-Band RoFormer karaoke checkpoint at `UVR_KARAOKE_CKPT` / `UVR_KARAOKE_YAML`; twice as fast and it keeps backing vocals in the instrumental, but it also leaves group and shouted vocals out of the vocal stem, which hurts lyric timing), or `hybrid` (BS-RoFormer vocals for timing, karaoke-model instrumental for playback, at the cost of running both).

### 3. Look and behaviour

| Setting | Where | Values |
| --- | --- | --- |
| Wipe colour | `KARAOKE_WIPE_COLOR` in `.env`, or `wipe_color` in the timing JSON | `blue` (default), `red`, `pink`, `green`, `orange` |
| Furigana | `auto_furigana` in the timing JSON | on by default; write `{漢字\|かんじ}` in the lyrics to set a reading yourself |
| Pitch guide | "melody visualizer" in the editor | off by default |
| Data directory | `KARAOKE_DATA_DIR` | defaults to `data/` |

### 4. Start the API and web application

```bash
# Terminal 1, from the repository root
source .venv/bin/activate
bash scripts/run_api.sh

# Terminal 2
cd apps/web
npm install
npm run dev
```

Open `http://localhost:5173`. The API is available at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs` and a health check at `http://127.0.0.1:8000/health`.

## Project structure

| Path | Responsibility |
| --- | --- |
| `apps/web` | React, TypeScript, Vite, Tailwind, and TanStack Query UI |
| `services/api` | FastAPI routes, schemas, project store, and pipeline service |
| `services/engine` | ASR, alignment, separation, pitch extraction, and rendering |
| `scripts/bench_pipeline.py` | Runs the pipeline on one file outside the web app and prints stage timings |
| `libs/contracts` | OpenAPI and timing JSON contracts |
| `docs/architecture.md` | System design and project artifact layout |
| `docs/api.md` | API endpoint summary |

See [`apps/web/README.md`](apps/web/README.md) for frontend-specific development notes.
