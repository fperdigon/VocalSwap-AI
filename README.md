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
3.  **Transcription & Alignment ([WhisperX](https://github.com/m-bain/whisperX))**: Employs Whisper models (from `tiny` to `large-v3`) and a phoneme-based alignment model to obtain precise, word-level timestamps.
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
   ```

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
python test.py
```

## Key Arguments

| Argument | Description |
| :--- | :--- |
| `--mode` | `word` (precision) or `sentence` (full context). Default: `word`. |
| `--video` | Path to the source video file. |
| `--target` | The word or phrase to find in the video. |
| `--replacement` | The new text the AI should speak. |
| `--silence` | Flag to mute the target instead of replacing it. |
| `--interactive` | Enables the fine-tuning menu and take selection. |
| `--sub-mode` | `mapping` (AI precision) or `raw` (Exact subtitle timing). |
| `--cluster` | Threshold in seconds to group nearby words (Default: 1.0s). |
| `--takes` | Number of AI takes to generate per replacement (Default: 20). |
| `--no-reuse` | Force re-extraction and ignore caches. |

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

## Temporary Files
All intermediate data (cached vocals, AI takes, alignment JSONs) are stored in `temp_data/<video_name>/`. The root directory remains clean.

## License

This project is licensed under the **MIT License**.

Additionally, this project uses **Coqui TTS** and **WhisperX**. By using this tool, you agree to the terms of the [Coqui TTS License](https://coqui.ai/cpml) and the respective licenses of the models used.
