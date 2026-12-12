# VocalSwap AI

An automated tool to replace specific words, phrases, or full sentences in a video's audio track using AI-driven voice cloning and vocal separation. It maintains the original speaker's tone, volume, and timing while preserving background music and noise.

## Features

- **Unified AI Pipeline**: A single engine for both word-level precision and full-sentence context replacement.
- **Multi-Word Phrase Support**: Replace specific phrases like "the white house" seamlessly.
- **Three-Tiered Detection**:
    - **WhisperX (AI)**: High-precision automated transcription.
    - **AI Subtitle Mapping**: Force-aligns subtitle text to audio for missed words.
    - **Subtitle Fallback**: Uses raw subtitle timestamps if AI mapping is disabled or fails.
- **Smart Clustering**: Groups nearby changes (default within 1.0s) into single natural-sounding phrases.
- **Interactive Review Mode**: Generate multiple AI takes and fine-tune timing, volume, and padding in real-time.
- **Automatic Subtitle Sync**: Modifies internal video subtitles to match the new audio (preserving casing).
- **Vocal-Only Silencing**: Easily mute specific words or sentences while keeping background music perfectly audible.
- **Optimized Caching**: Saves WhisperX and Demucs results to skip heavy processing on subsequent runs.

## Model Pipeline & Architecture

The tool uses a multi-stage AI pipeline to ensure high-quality vocal replacement while preserving the original video's background environment.

1.  **Audio Extraction ([FFmpeg](https://ffmpeg.org/))**: Extracts the source audio track from the video file into a high-fidelity WAV format.
2.  **Vocal Separation ([Facebook Demucs](https://github.com/facebookresearch/demucs))**: Uses the `htdemucs_ft` or `htdemucs` model to isolate the speaker's vocals from background music and environmental noise.
3.  **Transcription & Alignment**: Whisper models (locally through [WhisperX](https://github.com/m-bain/whisperX), from `tiny` to `large-v3`, or an OpenAI-compatible API) transcribe the speech, and a phoneme-based forced aligner gives precise word-level timestamps. The aligner is either WhisperX's or torchaudio's multilingual MMS aligner (`--aligner`, see below), so WhisperX is optional when transcription goes through the API.
4.  **Voice Cloning & Generation ([Coqui XTTS v2](https://huggingface.co/coqui/XTTS-v2))**: Uses the `xtts_v2` model to clone the original speaker's voice from the isolated vocals and generate the replacement text.
5.  **Time Alignment & Normalization ([Librosa](https://librosa.org/))**: Performs time-stretching and volume normalization to ensure the generated AI voice fits perfectly within the original timing constraints.
6.  **Final Remuxing ([FFmpeg](https://ffmpeg.org/))**: Recombines the new vocal track, the original background audio, and the original video stream (along with modified subtitles) into the final output container.

## Prerequisites

- **NVIDIA GPU**: 8GB+ VRAM recommended.
- **FFmpeg**: Must be installed on your system.
- **uv**: Fast Python package manager (recommended).

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Change_Word_Audio
   ```

2. **Create and prepare the environment**:
   ```bash
   uv venv .uv_venv
   source .uv_venv/bin/activate
   uv pip install -r requirements.txt
   # Optional: local Whisper transcription (--whisper-backend local) and the WhisperX aligner
   uv pip install -r requirements-local.txt
   ```
   Without WhisperX, use `--whisper-backend api` and the torchaudio aligner (picked
   automatically by `--aligner auto`).

## Usage Examples

VocalSwap AI uses a single entry point: `main.py`. Use the `--mode` flag to switch between word and sentence processing.

### 1. Simple Word Replacement
Replace a single word automatically:
```bash
python main.py --video "input.mp4" --target "mouse" --replacement "rat"
```

### 2. Interactive Phrase Replacement
Replace a specific phrase and use the menu to choose the best AI take:
```bash
python main.py --mode word --video "input.mkv" --target "good morning" --replacement "hello" --interactive
```

### 3. Full Sentence Replacement (Regeneration)
Find a word and regenerate the entire sentence it belongs to for maximum naturalness:
```bash
python main.py --mode sentence --video "movie.mkv" --target "dangerous" --replacement "very safe" --interactive
```

### 4. Muting specific parts (Silence)
Mute the vocal track for a specific word without replacing it (Background music is preserved):
```bash
python main.py --video "vid.mp4" --target "classified" --silence
```

### 5. Using Raw Subtitle Timing
Bypass AI alignment and use the exact timestamps from your SRT file (useful for perfectly timed sentence swaps):
```bash
python main.py --mode sentence --video "vid.mp4" --target "old" --replacement "new" --sub-mode raw
```

### 6. Automated Pipeline Test
Verify your hardware and setup with random samples:
```bash
# Place any video as 'input_video.mkv' in the root
python e2e_demo.py
```

### 7. Editing one language track of a multi-language file (automatic, non-interactive)
Replace a name only in the Spanish track, keep video, the other audio tracks and subtitles untouched,
transcribe through an OpenAI-compatible endpoint, use external subtitles as fallback, generate several
takes and keep the one whose pitch and cadence best match the original voice:
```bash
export WHISPER_API_BASE=http://proxy.example:4000 WHISPER_API_KEY=... WHISPER_API_MODEL=whisper-large-v3
python main.py --video movie.mkv --audio-track spa --language es \
  --target-file target.txt --hide-target --replacement "Félix" \
  --whisper-backend api --subs spanish.srt --subs-offset 1.78 \
  --takes 12 --auto-select --verify-api --mix splice --report report.json --output movie_new.mkv
```

**How the take is chosen (`--auto-select`).** Takes vary in XTTS temperature and speed. Each one is
compared with the original speech in the same slot: median pitch and pitch range (semitones),
intonation contour correlation, energy-envelope correlation (rhythm), the time-stretch it needs, and
MFCC timbre similarity. The lowest weighted score wins; with `--verify-api` the best-ranked takes are
transcribed in order and the first one in which the replacement is heard is used. Everything is
written to `--report`.

**`--mix splice`** copies the original track and only replaces short crossfaded windows around each
change, so the rest of the track is not touched by the vocal separation.

### 8. Editing a 5.1 / 7.1 track (surround)
Tracks with more than two channels are edited through their dialogue (centre, FC) channel only:
```bash
python main.py --video movie.mkv --audio-track eng --target "old name" --replacement "new name" \
  --auto-select --surround-bleed duck --report report.json --output movie_new.mkv
```
- The centre channel is extracted at the native rate (and duplicated to stereo for Demucs);
  separation, transcription and voice generation run on it.
- The processed centre is spliced back into the original multichannel PCM only inside the changed
  windows (same margins and crossfades as `--mix splice`; `--mix` is ignored for surround). Every
  other channel is bit-identical; outside the windows the whole track is.
- Dialogue often bleeds into the front left/right speakers. `--surround-bleed duck` attenuates FL/FR
  by `--surround-duck-db` (default 12 dB) inside each window, with the same crossfades, to mask the
  original word there. The default `keep` leaves them untouched. The log and the report's `surround`
  section list the channels that were touched.
- Only the edited track is re-encoded, with its layout, sample rate, language, title and disposition:
  AC-3 -> AC-3 (448k-640k), E-AC-3 -> E-AC-3 (>= 640k), AAC -> AAC (>= 384k for 5.1, >= 768k for 7.1),
  FLAC/PCM -> the same. ffmpeg's DTS encoder is experimental, so DTS (and TrueHD) become E-AC-3 640k;
  ffmpeg's AC-3/E-AC-3 encoders stop at 5.1, so a 7.1 track that would need them becomes AAC 7.1 768k.
  The log and the report say when the codec changed. For AC-3/E-AC-3 the original dialnorm is read
  from the bitstream and passed to the encoder (encoder default -31 dB if it cannot be read).
- Layouts without a centre channel (quad, 2.1) are refused. `--surround downmix` restores the old
  behaviour: the track is analysed and rebuilt from a stereo downmix (`--mix splice` is not supported there).
### 8. Target variants (several spellings or forms of the same target)
The same target often appears under several forms: a nickname, a plural, a baby-talk form, or an
alternative phrasing of a phrase. List them all so every form is found and replaced. A target file
holds one variant per line; blank lines and lines starting with `#` are ignored, and the first
remaining line is the canonical target:
```text
# variants of the target (fictional example)
little rabbit
rabbit
bunny
bunnies
python main.py --video vid.mp4 --target-file target.txt --replacement "kitten"
# or on the command line:
python main.py --video vid.mp4 --target "little rabbit" --target-alt "rabbit|bunny|bunnies" --replacement "kitten"
Every variant (single or multi-word) is used everywhere the target is: transcript matching, subtitle
cues, subtitle mapping, cue re-transcription, the plausibility and boundary checks, and
`--verify-api` (a take fails if ANY variant is still heard). Overlapping hits of different variants
count as one occurrence (the longer variant wins), and the report records which variant matched in
each occurrence (`"variant"`; `variant <n>` with `--hide-target`, which never prints any variant).
`--variant-fuzzy 0.85` also accepts transcript words of 4+ characters that sound like a variant
(for words Whisper spells oddly); each such hit is logged, so check them with `--detect-only` first.
A single `--target` or a one-line target file behaves exactly as before.

## Key Arguments

| Argument | Description |
| :--- | :--- |
| `--mode` | `word` (precision) or `sentence` (full context). Default: `word`. |
| `--video` | Path to the source video file. |
| `--target` | The word or phrase to find in the video. |
| `--replacement` | The new text the AI should speak. |
| `--silence` | Flag to mute the target instead of replacing it. |
| `--interactive` | Enables the fine-tuning menu and take selection. |
| `--sub-mode` | `mapping` (AI precision), `raw` (exact subtitle timing) or `locate` (subtitles in another language: cues containing the target are only time windows that get re-transcribed; needs `--whisper-backend api`). Cues match the target verbatim or by a word that sounds like it (nicknames, baby talk). |
| `--cluster` | Threshold in seconds to group nearby words (Default: 1.0s). |
| `--takes` | Number of AI takes to generate per replacement (Default: 20). |
| `--no-reuse` | Force re-extraction and ignore caches, including cached takes. Without it, generated takes are stored in `temp_data/<video>/takes_cache/` and reused on reruns whose generation inputs are unchanged, so selection-only options (`--verify-api`, `--keep-unverified`, ...) can be changed cheaply. |
| `--language` | Language of the edited speech (ISO 639-1), used for alignment, TTS and transcription. Default: `en`. |
| `--audio-track` | Edit only this audio track (index or language tag such as `spa`); everything else is copied. |
| `--whisper-backend` | `local` (WhisperX here) or `api` (OpenAI-compatible endpoint from `WHISPER_API_BASE`, `WHISPER_API_KEY`, `WHISPER_API_MODEL`). |
| `--aligner` | Word-timestamp aligner: `whisperx`, `torchaudio` (MMS forced aligner from `torchaudio.pipelines.MMS_FA`, no WhisperX needed) or `auto` (WhisperX if installed, else torchaudio; also falls back to torchaudio for a language WhisperX has no alignment model for). Default: `auto`. |
| `--subs`, `--subs-offset` | External SRT for the subtitle fallback, shifted by the given seconds. |
| `--target-file`, `--hide-target` | Read the target from a file (one variant per line, `#` comments, first line canonical) and keep it out of logs and the report. |
| `--target-alt` | Extra variants of the target, separated by `\|` (each may be several words). |
| `--variant-fuzzy` | Phonetic similarity threshold (0-1) to also accept oddly spelled transcript words of 4+ characters close to a variant; off by default, every hit is logged. |
| `--auto-select`, `--verify-api` | Choose takes automatically by pitch/cadence similarity; with `--verify-api` each take is spliced into its sentence and accepted only if the replacement is heard and the target is not. |
| `--keep-unverified` | With `--verify-api`, when no take passes: `original` (keep the old audio), `silence` (mute the voice, keep the background) or `best`. |
| `--map-min-score` | Minimum alignment score for a word placed from subtitles (default 0.5). |
| `--template-search` | For subtitle hits that cannot be aligned, search the word acoustically using confirmed occurrences. |
| `--detect-only` | Stop after detection and write the report; use it to review hits before generating. |
| `--mix` | `full` (rebuild the track from stems) or `splice` (replace only the changed windows). |
| `--final-scan` | `off` (default), `report` or `mute`: re-transcribe the finished track, find leftover target occurrences (single words and 2-3 joined words, fuzzy and phonetic; every line of a multi-line target file is a variant) and, with `mute`, replace them with the background stem (max 3 passes). Result in the `final_scan` section of `--report`. |
| `--final-scan-threshold` | Similarity 0-1 for a leftover hit (default 0.8). |
| `--report` | JSON with detections, per-take metrics and the chosen take. |
| `--edit-subs FILE[:LANG[:TITLE]]` | Edit an external SRT (target -> replacement, case-preserving, tags kept) and add it as a subtitle track of the output. Repeatable. `--edit-subs-offset` shifts its timestamps. |
| `--edit-embedded-subs` | Edit every text-based subtitle track of the input (subrip/ass/mov_text, converted to SRT) and replace them in the output with the same language, title and flags. Bitmap tracks (PGS/VobSub) are copied and a warning says they were not edited. |
| `--subs-phonetic T` | With subtitle editing, also replace single words (4+ letters) that sound like the target (similarity 0-1, e.g. `0.85`). |
| `--review-dir DIR` | Write before/after MP3 clips (mono downmix) around each changed occurrence plus an offline `index.html` with two players per row. |
| `--surround` | Tracks with more than 2 channels: `centre` (edit FC only and splice it into the original multichannel audio, default) or `downmix` (old stereo behaviour). |
| `--surround-bleed`, `--surround-duck-db` | Surround: `keep` FL/FR untouched (default) or `duck` them by the given dB (default 12) inside each changed window. |
| `--carrier` | Word mode: `on` synthesises the replacement inside its sentence (e.g. "Rex, come here" becomes "Max, come here") and cuts it out by forced alignment, for more natural prosody; `mix` does this for half of the takes; `off` (default) generates the replacement alone. The report records each take's source (`take_sources`). |

## Interactive Menu Controls

When in `--interactive` mode, use these keys to fine-tune your results:

| Key | Action |
| :--- | :--- |
| **`1-20`** | Select the best AI-generated take. |
| **`+/-`** | Shift audio **Forward/Backward** (0.2s). |
| **`v+/v-`** | Increase/Decrease **Volume** (2dB). |
| **`f+/f-`** | Add/Remove silence at the **Front** (0.2s). |
| **`b+/b-`** | Add/Remove silence at the **Back** (0.2s). |
| **`r`** | **Regenerate** all takes for the current chunk. |
| **`n`** | **Nothing**: Keep the original audio. |
| **`s`** | **Silence**: Mute the vocal track for this chunk. |

### About the torchaudio aligner

MMS knows only lower-case Latin letters and the apostrophe, so each word is romanised before
alignment: lower-cased, accents removed (`canción` -> `cancion`, `ñ` -> `n`, `ü` -> `u`), and
characters outside the dictionary (punctuation such as `¡ ¿ , .`) dropped while the original word
is kept for display and matching. Words that cannot be romanised (numbers, or another script when
neither `uroman` nor `unidecode` is installed) are covered by a wildcard token and reported without
timing, as WhisperX does. Japanese and Chinese are aligned per character.

## Temporary Files
All intermediate data (cached vocals, AI takes, alignment JSONs) are stored in `temp_data/<video_name>/`. The root directory remains clean.

## Development

[![tests](https://github.com/fperdigon/VocalSwap-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/fperdigon/VocalSwap-AI/actions/workflows/tests.yml)

### Running the tests

The unit tests need no GPU and download no models: `tests/conftest.py` stubs `torch`, `whisperx`,
`TTS` and `demucs`, so only the light dependencies are required (plus the `ffmpeg` binary for the
audio tests, which are skipped when it is missing).

```bash
pip install -r requirements-test.txt
python -m pytest
```

GitHub Actions runs the same suite on Python 3.10 and 3.11 (`.github/workflows/tests.yml`).
`e2e_demo.py` is the old manual end-to-end script; it needs a GPU, models and a sample video.

### Docker (GPU)

```bash
docker build -t vocalswap-ai .
docker run --rm --gpus device=<gpu-uuid> \
  --env-file whisper.env \
  -v "$PWD/data:/data" \
  -v vocalswap-cache:/root/.cache \
  vocalswap-ai --video /data/movie.mkv --target "old" --replacement "new" ...
```

- `--gpus device=<gpu-uuid>`: pick the GPU by UUID (`nvidia-smi -L`) or index.
- `--env-file`: a file with `WHISPER_API_BASE`, `WHISPER_API_KEY` and `WHISPER_API_MODEL` for
  `--whisper-backend api`. Keep it out of the repository (`.env` is git-ignored).
- `/data` is the working directory: mount your videos, subtitles and the output location there.
  Mount a volume on `/root/.cache` to keep downloaded models between runs.
- The entrypoint is `python main.py`, so everything after the image name is a normal argument.

Why the versions are pinned (`constraints-gpu.txt`): this is the combination verified on older
NVIDIA GPUs (Maxwell, sm_52, e.g. Tesla M40). Newer PyTorch builds drop those architectures, so
`torch`/`torchaudio`/`torchvision` stay at 2.3.1 / 0.18.1 (CUDA 12.1). `transformers` 5.x fails to
import with torch 2.3.1, hence `transformers==4.57.6` (with `typing_extensions==4.16.0`). `numpy<2`
matches the compiled wheels of that stack, and `faster-whisper==1.1.0` with `ctranslate2==4.4.0`,
`whisperx==3.3.1`, `coqui-tts==0.28.0`, `demucs==4.1.0`, `librosa==0.11.0` and `pydub==0.25.1` are
the releases tested together.

## License

This project is licensed under the **MIT License**.

Additionally, this project uses **Coqui TTS** and **WhisperX**. By using this tool, you agree to the terms of the [Coqui TTS License](https://coqui.ai/cpml) and the respective licenses of the models used.
