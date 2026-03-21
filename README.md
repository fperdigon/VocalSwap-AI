# VocalSwap AI

An automated tool to replace specific words or full sentences in a video's audio track using AI-driven voice cloning and vocal separation. It maintains the original speaker's tone, volume, and timing while preserving background music and noise.

## Features

- **Automatic AI Detection & Mapping**:
    - **WhisperX (Primary)**: Precise word-level timestamps and alignment.
    - **AI Subtitle Mapping (Secondary)**: Force-aligns subtitle text to audio when automatic transcription fails.
    - **Subtitle Fallback (Raw)**: Uses raw subtitle timestamps as a last resort.
- **Smart Clustering**: Groups nearby word occurrences (default within 1.0s) into single natural-sounding phrases for better flow.
- **Vocal Separation**: Employs **Demucs (htdemucs_ft)** to isolate the speaker's voice from background music/noise with intelligent caching.
- **Interactive Review Mode**: Generate multiple takes and fine-tune every replacement in real-time.
- **Subtitle Replacement**: Automatically modifies internal video subtitles to match the new audio, preserving original casing.
- **Robust Recovery**: Caches WhisperX and Demucs results to skip heavy AI processing on subsequent runs.
- **Optimized Precision**: Uses **float32** precision by default for maximum transcription accuracy while managing VRAM via batching.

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

## Usage

### 1. Word Replacement
Replace every instance of a specific word:
```bash
python main.py --video "input.mkv" --target "mouse" --replacement "rat" --interactive
```

### 2. Sentence Replacement
Find a word and replace the entire sentence/context it belongs to:
```bash
python main_sentence.py --video "input.mkv" --target "dangerous" --replacement "very safe"
```

### 3. Automated Testing
To verify the entire pipeline is working correctly on your hardware with a specific video file:
```bash
python test.py
```
**What it does:**
- Picks **5 random 30-second segments** from your video.
- Automatically identifies substantial words in each segment.
- Replaces one random word in each segment with the word **"TEST"**.
- Generates comparison snippets (Original vs. Modified) in the `test_samples/` folder.
- *Note: Ensure your video is named `input_video.mkv` in the root folder or edit the `video_path` in `test.py`.*

### Key Arguments:
- `--interactive`: Enables the take selection and fine-tuning menu.
- `--ctx`: Review context in seconds (default: 2.0s).
- `--takes`: Number of AI takes to generate per occurrence (default: 20).
- `--cluster`: Group words within this many seconds (default: 1.0s).
- `--model`: Whisper model (`base` default, `small`, `medium`, `large-v3`).
- `--no-reuse`: Force re-processing (ignore caches).

## Interactive Controls

When using `--interactive`, you will see a summary table of all detections followed by a prompt for each occurrence:

| Key | Action |
| :--- | :--- |
| **`1-20`** | Choose a specific AI-generated take. |
| **`+/-`** | Shift the audio **Forward/Backward** by 0.2s. |
| **`v+/v-`** | Increase/Decrease **Volume** by 2dB. |
| **`f+/f-`** | Add/Remove silence at the **Front** (0.2s). |
| **`b+/b-`** | Add/Remove silence at the **Back** (0.2s). |
| **`r`** | **Regenerate** all takes for this chunk. |
| **`n`** | **Nothing**: Keep the original audio for this chunk. |
| **`s`** | Replace this chunk with **Silence**. |

*Note: Adjusting shifts, volume, or padding automatically triggers the AI to regenerate review takes for immediate verification.*

## Technical Pipeline

1. **[Step 1/6] Extraction**: Audio is extracted from the video using FFmpeg.
2. **[Step 2/6] Separation**: `Demucs` splits audio into vocals and background. Results are cached in `temp_data/`.
3. **[Step 3/6] Subtitles**: Internal subtitles are extracted for fallback detection and final modification.
4. **[Step 4/6] Transcription**: `WhisperX` aligns the vocals. Results are cached as JSON.
5. **[Step 5/6] Generation**:
    - Occurrences are clustered for natural flow.
    - Duplicates/Overlaps are flagged via MD5 audio hashing.
    - `XTTS v2` generates the new voice based on the original speaker's reference.
6. **[Step 6/6] Reconstruction**: Modified vocals and subtitles are merged with original background and remuxed.

## License

This project is licensed under the **MIT License**.

Additionally, this project uses **Coqui TTS** and **WhisperX**. By using this tool, you agree to the terms of the [Coqui TTS License](https://coqui.ai/cpml) and the respective licenses of the models used.
