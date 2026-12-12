"""Transcription through an OpenAI-compatible HTTP endpoint (for example a LiteLLM proxy).

The endpoint returns sentence-level segments; word-level timestamps are added afterwards by
the local forced-alignment model (WhisperX `align`), which is small and runs on CPU or GPU.

Configuration comes from the environment, never from the code:
  WHISPER_API_BASE   base URL of the OpenAI-compatible API, e.g. http://proxy.example:4000
  WHISPER_API_KEY    bearer token (optional if the endpoint is open)
  WHISPER_API_MODEL  model name exposed by the endpoint (default: whisper-1)
"""
import io
import os
import subprocess
import tempfile

import requests


def api_config():
    """Return (base_url, api_key, model) from the environment, or raise if the base URL is missing."""
    base = os.environ.get("WHISPER_API_BASE", "").rstrip("/")
    if not base:
        raise RuntimeError("WHISPER_API_BASE is not set; it is required for --whisper-backend api")
    return base, os.environ.get("WHISPER_API_KEY", ""), os.environ.get("WHISPER_API_MODEL", "whisper-1")


def transcribe_file(path, language=None, prompt=None, timeout=600):
    """Send one audio file to the endpoint.

    Inputs: path of an audio file the endpoint accepts (mp3/flac/wav), optional ISO 639-1
    language code and an optional text prompt (biases the decoder towards given spellings).
    Output: the parsed verbose_json response (dict with "text" and "segments").
    """
    base, key, model = api_config()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    data = {"model": model, "response_format": "verbose_json"}
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    with open(path, "rb") as fh:
        r = requests.post(f"{base}/v1/audio/transcriptions", headers=headers, data=data,
                          files={"file": (os.path.basename(path), fh)}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def transcribe_long(audio_path, language=None, chunk_s=300, overlap_s=5, prompt=None, ffmpeg="ffmpeg"):
    """Transcribe a long recording in chunks and return WhisperX-style segments.

    Inputs: any audio file ffmpeg can read, ISO 639-1 language, chunk length and overlap in
    seconds. Chunks are encoded as 16 kHz mono FLAC to stay under upload limits.
    Output: {"language": code, "segments": [{"start", "end", "text"}, ...]} with absolute times;
    segments that start inside the overlap of the previous chunk are dropped to avoid duplicates.
    """
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                "csv=p=0", audio_path], capture_output=True, text=True, check=True).stdout)
    segments, detected, t0 = [], language, 0.0
    with tempfile.TemporaryDirectory() as tmp:
        while t0 < dur:
            chunk = os.path.join(tmp, "chunk.flac")
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-t",
                            f"{chunk_s + overlap_s:.3f}", "-i", audio_path, "-ac", "1", "-ar", "16000",
                            chunk], check=True)
            res = transcribe_file(chunk, language=language, prompt=prompt)
            detected = detected or res.get("language")
            for s in res.get("segments", []):
                start, end = t0 + float(s["start"]), t0 + float(s["end"])
                if segments and start < segments[-1]["end"] - 0.2:
                    continue  # already covered by the previous chunk's overlap
                text = s.get("text", "").strip()
                if text:
                    segments.append({"start": start, "end": end, "text": text})
            print(f"  - API transcription {min(t0 + chunk_s, dur):.0f}/{dur:.0f}s, {len(segments)} segments",
                  flush=True)
            t0 += chunk_s
    return {"language": _iso1(detected) or "en", "segments": segments}


def transcribe_file_array(audio, sample_rate, language=None, prompt=None):
    """Transcribe an in-memory float array and return the full verbose_json response (with segments)."""
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        sf.write(tmp.name, audio, sample_rate)
        return transcribe_file(tmp.name, language=language, prompt=prompt, timeout=120)


def transcribe_segment(audio, sample_rate, language=None, prompt=None):
    """Transcribe a short in-memory clip (numpy float array or pydub AudioSegment) and return its text."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        if hasattr(audio, "export"):
            audio.export(tmp.name, format="wav")
        else:
            import soundfile as sf
            sf.write(tmp.name, audio, sample_rate)
        return transcribe_file(tmp.name, language=language, prompt=prompt, timeout=120).get("text", "")


_NAMES = {"english": "en", "spanish": "es", "french": "fr", "german": "de", "italian": "it",
          "portuguese": "pt", "dutch": "nl"}


def _iso1(lang):
    """Normalise a language reported by the endpoint ("spanish" or "es") to ISO 639-1."""
    if not lang:
        return None
    lang = lang.lower()
    return _NAMES.get(lang, lang[:2])
