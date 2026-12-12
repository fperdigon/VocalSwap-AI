import os
import sys
import contextlib
import logging
import warnings
import subprocess
import torch
import librosa
import soundfile as sf
import numpy as np
import glob
import shutil
import threading
import hashlib
import re
from queue import Queue, Empty
from pydub import AudioSegment
from pydub.silence import split_on_silence
from TTS.api import TTS
import targets as tv

# --- Initialization and Suppression ---
# Suppress noisy initialization output from third-party libraries (Lightning, Torchcodec, etc.)
warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("torchcodec").setLevel(logging.ERROR)

# Word alignment goes through aligner.Aligner; WhisperX is optional and imported lazily
# (only --whisper-backend local transcription and --aligner whisperx need it).
from aligner import Aligner, load_audio, import_whisperx

# Automatically agree to Coqui TTS license
os.environ["COQUI_TOS_AGREED"] = "1"

class VocalSwapAI:
    """
    VocalSwap AI: Unified class for replacing words or full sentences in video audio.
    
    This class coordinates the entire AI pipeline:
    1. Audio extraction and vocal/background separation (Demucs).
    2. Transcription and precise word-level alignment (WhisperX or torchaudio MMS, see aligner.py).
    3. Multi-tiered detection (AI, Subtitle Mapping, Subtitle Fallback).
    4. Voice cloning and generation (Coqui XTTS v2).
    5. Seamless audio merging and final video remuxing (FFmpeg).
    """
    
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu", language="en", aligner="auto"):
        """Initializes the AI engine.

        Args:
            device: computation device ("cuda" or "cpu").
            language: ISO 639-1 code of the speech being edited; used for alignment, TTS and
                API transcription (default "en", the original behaviour).
            aligner: word-alignment backend, "auto" (WhisperX if installed, else torchaudio
                MMS), "whisperx" or "torchaudio" (see aligner.py).
        """
        self.device = device
        self.language = language
        self.aligner_backend = aligner
        self._aligners = {}
        print(f"Using device: {self.device}, language: {self.language}")

    def get_aligner(self, language=None):
        """Returns the cached Aligner for a language (default: self.language), creating it once.

        Returns: aligner.Aligner; its model loads on first align() and is freed by release().
        """
        language = language or self.language
        if language not in self._aligners:
            self._aligners[language] = Aligner(language, self.device, self.aligner_backend)
            print(f"  - Word aligner for '{language}': {self._aligners[language].backend}")
        return self._aligners[language]

    def probe_audio_streams(self, video_path):
        """Lists the audio streams of a file.

        Returns: list of dicts (codec_name, channels, sample_rate, bit_rate, language, title, default),
        in audio-stream order (index i is ffmpeg's 0:a:i).
        """
        import json
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                              "stream=codec_name,channels,sample_rate,bit_rate:stream_tags=language,title:stream_disposition=default",
                              "-of", "json", video_path], capture_output=True, text=True, check=True).stdout
        streams = []
        for s in json.loads(out).get("streams", []):
            tags = s.get("tags", {})
            streams.append({"codec_name": s.get("codec_name"), "channels": int(s.get("channels", 2)),
                            "sample_rate": int(s.get("sample_rate", 48000)), "bit_rate": s.get("bit_rate"),
                            "language": tags.get("language"), "title": tags.get("title"),
                            "default": bool(s.get("disposition", {}).get("default"))})
        return streams

    def resolve_audio_track(self, video_path, spec):
        """Turns a track spec (None, an index like "1", or a language tag like "spa") into an index."""
        if spec is None:
            return 0
        if str(spec).isdigit():
            return int(spec)
        for i, s in enumerate(self.probe_audio_streams(video_path)):
            if s["language"] == spec:
                return i
        raise ValueError(f"No audio track with language '{spec}' in {video_path}")

    def shift_subtitles(self, srt_path, offset, output_path):
        """Writes a copy of an SRT file with every cue moved by `offset` seconds (may be negative)."""
        segs = self.parse_subtitles(srt_path)
        fmt = lambda t: "%02d:%02d:%06.3f" % (t // 3600, t % 3600 // 60, t % 60)
        with open(output_path, "w", encoding="utf-8") as f:
            for i, s in enumerate(segs):
                a, b = max(0.0, s["start"] + offset), max(0.0, s["end"] + offset)
                f.write(f"{i+1}\n{fmt(a).replace('.', ',')} --> {fmt(b).replace('.', ',')}\n{s['text']}\n\n")
        return output_path

    def get_video_hash(self, video_path):
        """Generates a unique 10-character hash for a video file based on its path and size."""
        file_stats = os.stat(video_path)
        return hashlib.md5(f"{video_path}_{file_stats.st_size}".encode()).hexdigest()[:10]

    def extract_audio(self, video_path, output_audio_path, reuse=True, stream=0):
        """
        Extracts one audio track from a video file into a 16-bit PCM WAV file (44.1 kHz stereo).

        Args:
            video_path: Path to the source video file.
            output_audio_path: Destination path for the extracted audio.
            reuse: If True, skips extraction if the file already exists.
            stream: audio stream index (ffmpeg 0:a:N) to extract; default the first.
        """
        if reuse and os.path.exists(output_audio_path):
            print(f"Reusing existing audio: {output_audio_path}")
            return output_audio_path

        print(f"Extracting audio track {stream} from {video_path}...")
        cmd = [
            "ffmpeg", "-i", video_path, "-map", f"0:a:{stream}", "-vn", "-acodec", "pcm_s16le",
            "-ar", "44100", "-ac", "2", output_audio_path, "-y", "-loglevel", "quiet"
        ]
        subprocess.run(cmd, check=True)
        return output_audio_path

    def extract_subtitles(self, video_path, output_path):
        """Extracts the first internal subtitle track from a video to an SRT file."""
        print(f"Extracting subtitles from {video_path}...")
        cmd = [
            "ffmpeg", "-i", video_path, "-map", "0:s:0?", 
            output_path, "-y", "-loglevel", "quiet"
        ]
        try:
            subprocess.run(cmd, check=True)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return output_path
        except:
            pass # Non-fatal if no subtitles found
        return None

    def _srt_time_to_seconds(self, time_str):
        """Converts an SRT timestamp (HH:MM:SS,mmm) to float seconds."""
        time_str = time_str.replace(',', '.')
        parts = time_str.split(':')
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        return 0.0

    def parse_subtitles(self, srt_path):
        """Robustly parses an SRT file into a list of segments with timing and text."""
        if not srt_path or not os.path.exists(srt_path):
            return []
        
        segments = []
        try:
            with open(srt_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            blocks = re.split(r'\n\s*\n', content.strip())
            for block in blocks:
                lines = [l.strip() for l in block.split('\n') if l.strip()]
                if len(lines) < 2: continue
                
                time_line = ""
                text_start_idx = 0
                for i, line in enumerate(lines[:2]):
                    if '-->' in line:
                        time_line, text_start_idx = line, i + 1
                        break
                
                if time_line:
                    time_match = re.search(r'(\d{2}:\d{2}:\d{2}[.,]\d{3}) --> (\d{2}:\d{2}:\d{2}[.,]\d{3})', time_line)
                    if time_match:
                        text = " ".join(lines[text_start_idx:])
                        text = re.sub(r'<[^>]+>', '', text) # Remove HTML tags
                        segments.append({
                            "start": self._srt_time_to_seconds(time_match.group(1)),
                            "end": self._srt_time_to_seconds(time_match.group(2)),
                            "start_str": time_match.group(1).replace('.', ','),
                            "end_str": time_match.group(2).replace('.', ','),
                            "text": text
                        })
        except Exception as e:
            print(f"Error parsing subtitles: {e}")
        return segments

    def _replace_word_in_text(self, text, target, replacement):
        """Replaces a target word or phrase in text while preserving the original casing."""
        pattern = re.compile(rf'\b{re.escape(target)}\b', re.IGNORECASE)
        def replace_func(match):
            matched_text = match.group(0)
            if matched_text.isupper(): return replacement.upper()
            if matched_text[0].isupper(): return replacement.capitalize()
            return replacement.lower()
        return pattern.sub(replace_func, text)

    def generate_modified_subtitles(self, input_srt_path, target, replacement, output_srt_path):
        """Generates a new SRT file with the target word/phrase replaced globally.

        `target` is a string or a list of variants; every variant is replaced, longest first.
        """
        segments = self.parse_subtitles(input_srt_path)
        if not segments: return None
        
        print(f"Generating modified subtitles: {output_srt_path}")
        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(segments):
                new_text = seg["text"]
                for v in sorted(tv.as_variants(target), key=len, reverse=True):
                    new_text = self._replace_word_in_text(new_text, v, replacement)
                f.write(f"{i+1}\n{seg['start_str']} --> {seg['end_str']}\n{new_text}\n\n")
        return output_srt_path

    def separate_vocals(self, audio_path, output_dir, reuse=True, chunk_s=600, overlap_s=4):
        """Uses Demucs to isolate vocals. Tries htdemucs_ft first, then htdemucs as fallback.

        Recordings longer than chunk_s are separated in overlapping chunks (see
        _separate_in_chunks): Demucs keeps the whole output in RAM, and a feature-length track
        was killed by the OOM killer with 18 GB free.
        Returns: (vocals_path, no_vocals_path), or (None, None).
        """
        import sys
        filename = os.path.splitext(os.path.basename(audio_path))[0]
        models_to_try = ["htdemucs_ft", "htdemucs"]
        
        if reuse:
            for model_name in models_to_try:
                v_path = os.path.join(output_dir, model_name, filename, "vocals.wav")
                nv_path = os.path.join(output_dir, model_name, filename, "no_vocals.wav")
                if os.path.exists(v_path) and os.path.exists(nv_path):
                    print(f"Reusing existing vocal separation from {model_name}...")
                    return v_path, nv_path

        for model_name in models_to_try:
            v_path = os.path.join(output_dir, model_name, filename, "vocals.wav")
            nv_path = os.path.join(output_dir, model_name, filename, "no_vocals.wav")
            print(f"Attempting vocal separation with Demucs ({model_name})...")
            try:
                if sf.info(audio_path).duration > chunk_s + overlap_s:
                    return self._separate_in_chunks(audio_path, output_dir, model_name, chunk_s, overlap_s)
                cmd = [sys.executable, "-m", "demucs.separate", "-n", model_name, "--two-stems=vocals", "--segment", "7", "--shifts", "1", audio_path, "-o", output_dir]
                subprocess.run(cmd, check=True)
                if os.path.exists(v_path) and os.path.exists(nv_path): return v_path, nv_path
                else:
                    found_v = glob.glob(os.path.join(output_dir, "**", model_name, filename, "vocals.wav"), recursive=True)
                    if found_v:
                        v = found_v[0]
                        return v, v.replace("vocals.wav", "no_vocals.wav")
            except subprocess.CalledProcessError as e:
                print(f"Model {model_name} failed. Trying a lighter model...")
                if model_name == models_to_try[-1]: raise e
        return None, None

    def _separate_in_chunks(self, audio_path, output_dir, model_name, chunk_s=600, overlap_s=4):
        """Runs Demucs on overlapping chunks and stitches the stems back together.

        Each chunk is chunk_s + overlap_s long; consecutive chunks overlap by overlap_s and are
        joined with a linear crossfade, so the result has exactly the input's length.
        Output files use the same layout as a single Demucs run:
        <output_dir>/<model>/<name>/vocals.wav and no_vocals.wav.
        Returns: (vocals_path, no_vocals_path). Raises CalledProcessError if a chunk fails.
        """
        import sys
        name = os.path.splitext(os.path.basename(audio_path))[0]
        final_dir = os.path.join(output_dir, model_name, name)
        work = os.path.join(output_dir, f"chunks_{model_name}")
        os.makedirs(work, exist_ok=True)
        os.makedirs(final_dir, exist_ok=True)
        info = sf.info(audio_path)
        sr, total = info.samplerate, info.frames
        step, ov = int(chunk_s * sr), int(overlap_s * sr)
        out = {stem: np.zeros((total, info.channels), dtype=np.float32) for stem in ("vocals", "no_vocals")}
        k, start = 0, 0
        while start < total:
            end = min(total, start + step + ov)
            cpath = os.path.join(work, f"c{k:03d}.wav")
            data, _ = sf.read(audio_path, start=start, stop=end, dtype="float32", always_2d=True)
            sf.write(cpath, data, sr)
            print(f"  - Demucs chunk {k + 1}: {start / sr:.0f}-{end / sr:.0f}s", flush=True)
            subprocess.run([sys.executable, "-m", "demucs.separate", "-n", model_name, "--two-stems=vocals",
                            "--segment", "7", "--shifts", "1", cpath, "-o", work], check=True)
            for stem in out:
                y, _ = sf.read(os.path.join(work, model_name, f"c{k:03d}", f"{stem}.wav"), dtype="float32", always_2d=True)
                y = y[:end - start]
                if start > 0:  # crossfade the overlap with what the previous chunk wrote
                    n = min(ov, len(y))
                    ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
                    out[stem][start:start + n] = out[stem][start:start + n] * (1 - ramp) + y[:n] * ramp
                    out[stem][start + n:end] = y[n:]
                else:
                    out[stem][start:end] = y
            shutil.rmtree(os.path.join(work, model_name, f"c{k:03d}"), ignore_errors=True)
            os.remove(cpath)
            if end >= total:
                break
            start += step
            k += 1
        paths = []
        for stem in ("vocals", "no_vocals"):
            p = os.path.join(final_dir, f"{stem}.wav")
            sf.write(p, out[stem], sr, subtype="PCM_16")
            paths.append(p)
        shutil.rmtree(work, ignore_errors=True)
        return paths[0], paths[1]

    def transcribe_and_align(self, vocals_path, model_name="base", reuse=True, backend="local", prompt=None):
        """Transcribes the vocals and adds word-level timestamps.

        Args:
            vocals_path: isolated vocals WAV.
            model_name: local Whisper model (backend "local" only).
            reuse: reuse a cached alignment JSON if present.
            backend: "local" runs WhisperX on this machine (original behaviour); "api" sends
                the audio to an OpenAI-compatible endpoint configured through WHISPER_API_*
                environment variables (see whisper_api.py). Word timestamps always come from
                the local aligner (self.aligner_backend: WhisperX or torchaudio MMS).
            prompt: optional decoder prompt for the API backend.
        Returns: alignment result in the WhisperX shape (dict with "segments", each with "words").
            The cache file name includes the aligner backend unless it is WhisperX (whose name
            is unchanged so existing caches are reused).
        """
        import json
        tag = "api" if backend == "api" else model_name
        al = self.get_aligner()
        suffix = "" if al.backend == "whisperx" else f"_{al.backend}"
        cache_path = os.path.join(os.path.dirname(vocals_path), f"alignment_{tag}_{self.language}{suffix}.json")
        if reuse and os.path.exists(cache_path):
            print(f"Reusing existing word alignment from cache...")
            with open(cache_path, 'r') as f: return json.load(f)

        audio = load_audio(vocals_path)
        if backend == "api":
            import whisper_api
            print("Transcribing through the Whisper API endpoint...")
            result = whisper_api.transcribe_long(vocals_path, language=self.language, prompt=prompt)
            model = None
        else:
            compute_type = "float32" if self.device == "cuda" else "int8"
            print(f"Transcribing and aligning with WhisperX...")
            print(f"  - Model: {model_name}, Precision: {compute_type}")
            whisperx = import_whisperx()
            model = whisperx.load_model(model_name, self.device, compute_type=compute_type)
            result = model.transcribe(audio, batch_size=4, language=self.language)

        # Word-level timestamps from the forced aligner
        del model
        result = al.align(result["segments"], audio)

        with open(cache_path, 'w') as f: json.dump(result, f, indent=2)
        al.release()
        return result

    @staticmethod
    def _clean_word(word):
        """Lower-cases a word and drops punctuation on both sides (incl. Spanish ¡ and ¿)."""
        return re.sub(r"^\W+|\W+$", "", word.lower())

    def _find_phrase_in_words(self, words, target_phrase):
        """Finds a sequence of words matching the target phrase and returns start/end times."""
        target_tokens = target_phrase.lower().split()
        if not target_tokens: return []
        
        results = []
        for i in range(len(words) - len(target_tokens) + 1):
            match = True
            for j in range(len(target_tokens)):
                word_clean = self._clean_word(words[i+j].get("word", ""))
                if word_clean != self._clean_word(target_tokens[j]):
                    match = False
                    break
            if match:
                start = words[i].get("start")
                end = words[i + len(target_tokens) - 1].get("end")
                if start is not None and end is not None:
                    scores = [words[i+k].get("score", 1.0) for k in range(len(target_tokens))]
                    results.append({"start": start, "end": end, "score": min(scores)})
        return results

    def _find_variants_in_words(self, words, variants, fuzzy=None):
        """Finds any target variant in a list of aligned words (exact after _clean_word).

        Inputs: WhisperX word dicts, the list of variants (each may be multi-word), and an
        optional phonetic similarity threshold (default: self.variant_fuzzy, normally None)
        for oddly spelled transcript words (see targets.find_variants_in_words).
        Output: list of {"start", "end", "score", "variant", "fuzzy"}; overlapping hits of
        different variants count once. With one variant and no fuzzy threshold the hits are
        the same as _find_phrase_in_words.
        """
        if fuzzy is None:
            fuzzy = getattr(self, "variant_fuzzy", None)
        return tv.find_variants_in_words(words, variants, self._clean_word, self._phonetic, fuzzy=fuzzy,
                                         hidden=bool(getattr(self, "display_target", None)))

    def _generation_worker(self, task_queue, results, takes_dir, orig_vocals, background, occurrences, replacement, interactive, num_takes, ctx_ms, shifts, volumes, f_pads, b_pads, temp_work_dir, auto_select=False, metrics=None, carrier_mode="off", reuse_takes=True, force_regen=None):
        """Background thread worker for generating AI voice takes using XTTS v2.

        For each occurrence index taken from task_queue it builds a voice reference from the
        isolated vocals (occ["ref_start"]/["ref_end"] if set, otherwise +/-10 s around the word),
        generates num_takes takes of occ["text"] in self.language, varying temperature and speed
        between takes so they differ in pitch and cadence, cleans silence, matches loudness and
        fits each take to the slot length. Results go to results[i] (list of AudioSegment).
        With auto_select, every take is also scored against the original speech in the slot
        (see take_selection.compare) and metrics[i] receives one dict per take.

        carrier_mode ("off", "on", "mix"): with "on" every take, with "mix" every other take,
        is synthesised inside occ["carrier"] (its sentence, see carrier.py) and cut out by
        forced alignment; takes fall back to plain generation when that fails.
        occ["take_sources"] receives "carrier" / "plain" / "plain (carrier fallback)" per take.

        Takes are cached under <temp_work_dir>/takes_cache/<key>/ (see takes_cache.py) before
        they are fitted to the slot; with reuse_takes, an entry whose key matches is loaded
        instead of synthesised. Indices in the force_regen set (interactive 'r' and
        adjustments) bypass the cache once and refresh it. The XTTS model is loaded only when
        something has to be synthesised. A None task ends the worker.
        """
        import carrier as carrier_lib
        import takes_cache
        xtts_model = "tts_models/multilingual/multi-dataset/xtts_v2"
        tts = None
        if auto_select:
            import take_selection
        force_regen = force_regen if force_regen is not None else set()
        cache_root = os.path.join(temp_work_dir, "takes_cache")
        temps = [0.65, 0.75, 0.85, 0.55]
        speeds = [1.0, 0.92, 1.08, 0.96, 1.04, 0.88, 1.12]
        while True:
            try:
                task = task_queue.get()
                if task is None: break
                i, occ = task, occurrences[task]
                s_ms = int(occ["start"] * 1000) + shifts[i] - f_pads[i]
                e_ms = int(occ["end"] * 1000) + shifts[i] + b_pads[i]
                tar_dur = e_ms - s_ms
                
                # Create voice reference clip in temp_work_dir
                ref_start, ref_end = int(occ["start"] * 1000), int(occ["end"] * 1000)
                r0 = int(occ.get("ref_start", occ["start"] - 10) * 1000)
                r1 = int(occ.get("ref_end", occ["end"] + 10) * 1000)
                ref_clip = orig_vocals[max(0, r0):min(len(orig_vocals), r1)]
                if len(ref_clip) < 3000:  # too little speech to clone a voice: widen it
                    ref_clip = orig_vocals[max(0, ref_start - 5000):min(len(orig_vocals), ref_end + 5000)]
                ref_path = os.path.join(temp_work_dir, f"tmp_ref_{i}.wav")
                ref_clip.export(ref_path, format="wav")
                
                # Improve reference audio by removing silence
                chunks = split_on_silence(ref_clip, min_silence_len=400, silence_thresh=-45)
                clean_ref_path = ref_path
                if chunks:
                    clean_ref = chunks[0]
                    for chunk in chunks[1:]: clean_ref += chunk
                    
                    # XTTS requires at least 0.33s of reference audio
                    if len(clean_ref) > 330:
                        clean_ref_path = os.path.join(temp_work_dir, f"tmp_clean_ref_{i}.wav")
                        clean_ref.export(clean_ref_path, format="wav")
                    else:
                        print(f"  [Warning] Cleaned reference for occurrence {i+1} too short ({len(clean_ref)}ms). Using original clip.")

                orig_seg = orig_vocals[ref_start:ref_end]
                orig_feat = None
                current_takes, current_metrics = [], []
                gen_text = occ.get("text", replacement)
                occ_carrier = occ.get("carrier") if carrier_mode != "off" else None
                key = takes_cache.cache_key({
                    "model": xtts_model, "start_ms": ref_start, "end_ms": ref_end, "text": gen_text,
                    "replacement": replacement, "language": self.language, "carrier_mode": carrier_mode,
                    "carrier": occ_carrier["text"] if occ_carrier else None, "takes": num_takes,
                    "temps": temps, "speeds": speeds, "ref": [r0, r1], "volume": volumes[i],
                    "ref_md5": hashlib.md5(ref_clip.raw_data).hexdigest(),
                    "orig_md5": hashlib.md5(orig_seg.raw_data).hexdigest()})
                cached = takes_cache.load(cache_root, key, num_takes) if reuse_takes and i not in force_regen else None
                force_regen.discard(i)
                if cached:
                    natural, info = cached
                    print(f"  [Cache] occurrence {i+1}: reusing {num_takes} cached takes")
                else:
                    natural, info = [], []
                    if tts is None:
                        print("\n[AI] Loading Voice Model for background generation...")
                        tts = TTS(xtts_model).to(self.device)
                    for j in range(num_takes):
                        rep_p = os.path.join(temp_work_dir, f"tmp_rep_{i}_{j}.wav")
                        take, source = carrier_lib.render_take(
                            tts, gen_text, occ_carrier, carrier_lib.uses_carrier(carrier_mode, j), clean_ref_path,
                            self.language, self.device, speeds[j % len(speeds)], temps[j % len(temps)], rep_p)
                        # Clean the generated take
                        take_chunks = split_on_silence(take, min_silence_len=100, silence_thresh=-45)
                        if take_chunks:
                            take = take_chunks[0]
                            for chunk in take_chunks[1:]: take += chunk
                        # Normalize volume and apply user adjustment
                        take = take + (orig_seg.dBFS - take.dBFS) + volumes[i]
                        natural.append(take)
                        info.append({"source": source, "metrics": None})
                        if os.path.exists(rep_p): os.remove(rep_p)
                dirty = not cached
                for j, take in enumerate(natural):
                    if auto_select:
                        m = info[j].get("metrics")
                        if not m:
                            if orig_feat is None:
                                orig_feat = take_selection.features(take_selection.to_mono16k(orig_seg))
                            m = take_selection.compare(orig_feat, take_selection.features(take_selection.to_mono16k(take)),
                                                       (ref_end - ref_start) / 1000.0)
                            m.update(take=j + 1, speed=speeds[j % len(speeds)], temperature=temps[j % len(temps)],
                                     natural_ms=len(take), source=info[j]["source"])
                            info[j]["metrics"], dirty = m, True
                        current_metrics.append(m)

                    # Ensure exact timing via time-stretching or padding
                    if len(take) > tar_dur:
                        tmp_s = os.path.join(temp_work_dir, f"tmp_s_{i}_{j}.wav")
                        tmp_o = os.path.join(temp_work_dir, f"tmp_o_{i}_{j}.wav")
                        take.export(tmp_s, format="wav")
                        y, sr = librosa.load(tmp_s, sr=None)
                        y_s = librosa.effects.time_stretch(y, rate=len(take)/tar_dur, n_fft=2048)
                        sf.write(tmp_o, y_s, sr)
                        take = AudioSegment.from_file(tmp_o)
                        for f in [tmp_s, tmp_o]: 
                            if os.path.exists(f): os.remove(f)
                    elif len(take) < tar_dur:
                        tot_pad = tar_dur - len(take)
                        take = AudioSegment.silent(duration=min(tot_pad, f_pads[i])) + take + AudioSegment.silent(duration=max(0, tot_pad - f_pads[i]))

                    # Create review snippet (Voice + Original Background)
                    if interactive or auto_select:
                        c_s, c_e = max(0, s_ms - ctx_ms), min(len(orig_vocals), e_ms + ctx_ms)
                        review = (orig_vocals[c_s:s_ms] + take + orig_vocals[e_ms:c_e]).overlay(background[c_s:c_e])
                        review.export(os.path.join(takes_dir, f"occ_{i+1}_take_{j+1}.wav"), format="wav")
                    current_takes.append(take)
                occ["take_sources"] = [t["source"] for t in info]
                if dirty:
                    try:
                        takes_cache.save(cache_root, key, natural, info)
                    except Exception as e:
                        print(f"  [Cache] could not save takes for occurrence {i+1}: {e}")
                if auto_select:
                    metrics[i] = current_metrics
                results[i] = current_takes
                if clean_ref_path != ref_path and os.path.exists(clean_ref_path): os.remove(clean_ref_path)
                if os.path.exists(ref_path): os.remove(ref_path)
                task_queue.task_done()
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Error in AI worker: {e}")
                results[task] = []
        del tts
        carrier_lib.release_aligner()
        torch.cuda.empty_cache()

    def process_audio(self, vocals_path, target, replacement, alignment_result, background_path, output_path, mode="word", interactive=False, ctx=2.0, num_takes=20, subtitle_path=None, cluster_threshold=1.0, sub_mode="mapping", map_min_score=0.5, template_search=False, cue_retranscribe=False, detect_only=False, keep_unverified="original", auto_select=False, verify_api=False, mix="full", original_audio_path=None, report_path=None, final_scan_opts=None, variants=None, variant_fuzzy=None, carrier="off", reuse_takes=True):
        """Unified processing loop for word/phrase or full sentence replacement.

        Detects the target (WhisperX words, then subtitles as fallback), clusters nearby hits,
        generates takes for each cluster and merges the chosen take into the vocals.

        Extra args (all optional, defaults keep the original behaviour):
            auto_select: choose the take automatically by pitch/cadence/timbre similarity to the
                original speech instead of always using take 1 (see take_selection.py).
            verify_api: with auto_select, also require that the Whisper API endpoint hears the
                replacement in the chosen take (tries the best-ranked takes in order).
            mix: "full" rebuilds the whole track as new vocals + separated background (original);
                "splice" keeps original_audio_path untouched and only replaces short windows
                around each change, crossfaded, so the rest of the track is bit-identical.
            original_audio_path: the untouched track (WAV) used by mix="splice".
            report_path: JSON file receiving detections, per-take metrics and the choice.
            map_min_score: minimum forced-alignment score for a subtitle-mapped word; lower ones
                (and those landing on a different transcribed word) are rejected.
            cue_retranscribe: for subtitle hits that could not be aligned, transcribe just that cue
                (+/-1 s) through the Whisper API, align it and look for the target, also fuzzily
                over one or two words (short clips are transcribed far better than a whole film).
            keep_unverified: with verify_api, what to do when no take is understood in context:
                "original" keeps the original audio there, "silence" mutes the voice and keeps only
                the background, "best" uses the best-scoring take anyway.
            detect_only: stop after detection, write the report and return the occurrences.
            template_search: for subtitle hits that could not be mapped, look for the target
                acoustically, by comparing the cue's audio with confirmed occurrences.
            final_scan_opts: None (off) or a dict {"mode": "report"|"mute", "threshold", "backend",
                "model", "prompt"}; after the final audio is written, the whole track is
                re-transcribed and residual target hits are listed (and muted) by final_scan.py.
            variants: extra spellings/forms of the target (each may be multi-word). `target`
                (a string, or a list whose first item is canonical) plus these are all detected,
                mapped, re-transcribed, refined and verified; overlapping hits of different
                variants are one occurrence. Each occurrence records occ["variant"] (masked as
                "variant <n>" with a hidden target).
            variant_fuzzy: optional phonetic similarity threshold (0-1) to also accept transcript
                words of 4+ characters that sound like a variant; every such hit is logged.
            carrier: "off" (default) generates the replacement on its own; "on" synthesises it
                inside its sentence (word mode only; see carrier.py) and cuts it out; "mix" does
                that for half of the takes so selection can pick either kind.
            reuse_takes: load generated takes from <output dir>/takes_cache when their
                generation inputs are unchanged (see takes_cache.py); False regenerates them.
        Returns: list of occurrence dicts (start/end are the final, shifted positions).
        """
        variants = tv.merge_variants(target, variants)
        target = variants[0]
        self.variants, self.variant_fuzzy = variants, variant_fuzzy
        hidden = bool(getattr(self, "display_target", None))
        shown = getattr(self, "display_target", None) or target
        if len(variants) > 1:
            print(f"Target variants: {len(variants)}" + ("" if hidden else " (" + " | ".join(variants) + ")"))
        print(f"Loading isolated vocals and background audio...")
        orig_vocals, background = AudioSegment.from_file(vocals_path), AudioSegment.from_file(background_path)
        ctx_ms = int(ctx * 1000)
        
        # 1. DETECTION PHASE
        print(f"Scanning for target: '{shown}' in {mode} mode...")
        raw_occurrences = []
        if mode == "word":
            for segment in alignment_result["segments"]:
                # NEW: Support multi-word phrase detection in word mode
                found_phrases = self._find_variants_in_words(segment.get("words", []), variants)
                for ph in found_phrases:
                    raw_occurrences.append({"start": ph["start"], "end": ph["end"], "variant": ph["variant"],
                                            "method": "WhisperX (AI, fuzzy)" if ph["fuzzy"] else "WhisperX (AI)"})
        else: # sentence mode
            for i, segment in enumerate(alignment_result["segments"]):
                vi = next((k for k, v in enumerate(variants) if v.lower() in segment.get("text", "").lower()), None)
                if vi is not None:
                    raw_occurrences.append({"start": segment["start"], "end": segment["end"], "method": "WhisperX (AI)", "text": segment["text"], "variant": vi})

        # Subtitle Fallback & Mapping
        if subtitle_path:
            print(f"Checking subtitles for missing instances (Sub-mode: {sub_mode})...")
            sub_segments = self.parse_subtitles(subtitle_path)
            aligner, audio_aligned = None, None
            unresolved = []
            for sub in sub_segments:
                cue_variant = next((k for k, v in enumerate(variants) if self._cue_has_target(sub["text"], v)), None)
                if cue_variant is not None:
                    if not any(abs(occ["start"] - sub["start"]) < 0.5 for occ in raw_occurrences):
                        method = "Subtitle Fallback (Raw)"
                        
                        if sub_mode in ("mapping", "locate"):
                            if aligner is None:
                                print(f"  - Loading alignment model for subtitle mapping...")
                                aligner = self.get_aligner()
                                aligner.load()  # outside the silenced try below, so load errors surface
                                audio_aligned = load_audio(vocals_path)
                            # "locate": the subtitles are in another language, so their text cannot be
                            # aligned to this audio; cues are only used as time windows to re-transcribe.
                            if sub_mode == "mapping":
                                # Cue timings are approximate and the aligner fails ("backtrack failed")
                                # when speech falls outside the window: retry with wider windows.
                                for pad in (0.0, 0.5, 1.5, 3.0):
                                    try:
                                        temp_seg = [{"text": sub["text"], "start": max(0.0, sub["start"] - pad), "end": sub["end"] + pad}]
                                        with contextlib.redirect_stdout(open(os.devnull, "w")):
                                            align_res = aligner.align(temp_seg, audio_aligned)
                                    except Exception:
                                        continue
                                    segs_al = align_res.get("segments") or []
                                    if not segs_al:
                                        continue
                                    if mode == "word":
                                        mapped = self._find_variants_in_words(segs_al[0].get("words", []), variants, fuzzy=False)
                                        if mapped and not self._mapping_plausible(mapped[0], alignment_result, variants, map_min_score):
                                            mapped = None
                                            break  # a wider window would only move it to another wrong place
                                        if mapped:
                                            sub["start"], sub["end"] = mapped[0]["start"], mapped[0]["end"]
                                            cue_variant = mapped[0]["variant"]
                                            method = "Subtitle Mapping (AI)" + (f" pad {pad}s" if pad else "")
                                            break
                                    else:
                                        sub["start"], sub["end"] = segs_al[0].get("start", sub["start"]), segs_al[0].get("end", sub["end"])
                                        method = "Subtitle Mapping (AI)"
                                        break
                            if mode == "word" and method.startswith("Subtitle Fallback") and any(
                                    o["start"] >= sub["start"] - 0.5 and o["end"] <= sub["end"] + 0.5 for o in raw_occurrences):
                                continue  # the transcript already found the word inside this cue
                            if mode == "word" and method.startswith("Subtitle Fallback") and cue_retranscribe:
                                hit = self._retranscribe_cue(sub, variants, aligner, audio_aligned,
                                                             pad=2.0 if sub_mode == "locate" else 1.0)
                                if hit:
                                    sub["start"], sub["end"] = hit["start"], hit["end"]
                                    cue_variant = hit["variant"]
                                    method = "Cue Re-transcription" + (" (fuzzy)" if hit["fuzzy"] else "")
                            if mode == "word" and method.startswith("Subtitle Fallback"):
                                # Replacing the whole cue would erase the rest of the sentence.
                                unresolved.append({"cue_start": sub["start"], "cue_end": sub["end"]})
                                print(f"  - [Unresolved] word not located inside the cue at {sub['start']:.2f}s; left unchanged")
                                continue
                        else:
                            method = "Subtitle Raw (User Choice)"

                        # The cue start is not the word start: re-check for duplicates after mapping
                        if any(sub["start"] < occ["end"] + 0.1 and sub["end"] > occ["start"] - 0.1 for occ in raw_occurrences):
                            continue
                        raw_occurrences.append({"start": sub["start"], "end": sub["end"], "method": method, "text": sub["text"] if mode == "sentence" else None, "variant": cue_variant})
            if aligner:
                aligner.release()
            raw_occurrences.sort(key=lambda x: x["start"])
            if unresolved and template_search and mode == "word":
                found = self._template_search(vocals_path, raw_occurrences, unresolved)
                raw_occurrences = sorted(raw_occurrences + found, key=lambda x: x["start"])
            self.unresolved = unresolved
        
        if not raw_occurrences: raise ValueError(f"Target '{shown}' not found.")

        if mode == "word":
            self._refine_bounds(raw_occurrences, alignment_result, orig_vocals, variants)

        # 2. CLUSTERING PHASE
        if mode == "word":
            # Merging distant words would re-synthesise the speech between them in a cloned voice.
            cluster_threshold = min(cluster_threshold, 0.15)
        print(f"Grouping occurrences within {cluster_threshold}s...")
        clusters = []
        if raw_occurrences:
            current_cluster = [raw_occurrences[0]]
            for i in range(1, len(raw_occurrences)):
                if raw_occurrences[i]["start"] - current_cluster[-1]["end"] < cluster_threshold: current_cluster.append(raw_occurrences[i])
                else: clusters.append(current_cluster); current_cluster = [raw_occurrences[i]]
            clusters.append(current_cluster)

        occurrences = []
        for cluster in clusters:
            c_start, c_end = cluster[0]["start"], cluster[-1]["end"]
            methods = ", ".join(sorted(list(set([o["method"] for o in cluster]))))
            if mode == "sentence":
                orig_text = " ".join([o.get("text", "") for o in cluster if o.get("text")])
                final_text = orig_text
                for v in sorted(variants, key=len, reverse=True):
                    final_text = self._replace_word_in_text(final_text, v, replacement)
            else:
                # Word mode text reconstruction
                window_buffer, all_aligned_words = 0.05, []
                for seg in alignment_result["segments"]:
                    for w in seg.get("words", []):
                        if "start" in w and "end" in w and w["start"] >= c_start - window_buffer and w["end"] <= c_end + window_buffer: all_aligned_words.append(w)
                if not all_aligned_words: final_text = replacement
                else:
                    # Logic to replace phrase (any variant, longest first) while keeping words around it
                    parts = []
                    ti, replaced = 0, False
                    while ti < len(all_aligned_words):
                        m = tv.match_variant_at(all_aligned_words, ti, variants, self._clean_word)
                        if m:
                            n_tok = m[1]
                            # Replaced matched phrase
                            matched_text = " ".join([w.get("word", "") for w in all_aligned_words[ti:ti+n_tok]])
                            if matched_text.isupper(): parts.append(replacement.upper())
                            elif matched_text[0].isupper(): parts.append(replacement.capitalize())
                            else: parts.append(replacement.lower())
                            ti += n_tok
                            replaced = True
                        else:
                            parts.append(all_aligned_words[ti].get("word", ""))
                            ti += 1
                    # Subtitle-detected hits: the recogniser heard something else in the window,
                    # so its words must not be spoken; say only the replacement.
                    final_text = " ".join(parts) if replaced else replacement
            occ = {"start": c_start, "end": c_end, "method": methods, "text": final_text}
            vis = sorted({o["variant"] for o in cluster if o.get("variant") is not None})
            occ["variant"] = ", ".join(tv.variant_label(variants, k, hidden) for k in vis) or None
            occ["ref_start"], occ["ref_end"] = self._reference_window(alignment_result, c_start, c_end)
            if carrier != "off" and mode == "word":
                import carrier as carrier_lib
                carrier_lib.set_backend(self.aligner_backend)
                # The carrier context must replace the form actually spoken here (any variant).
                spoken = variants[vis[0]] if vis else variants[0]
                occ["carrier"] = carrier_lib.build_carrier(alignment_result, c_start, c_end, final_text, spoken, replacement)
            occurrences.append(occ)

        # 3. SUMMARY PHASE
        audio_hashes = {}
        for idx, occ in enumerate(occurrences):
            s_ms, e_ms = int(occ["start"] * 1000), int(occ["end"] * 1000)
            h = hashlib.md5(orig_vocals[s_ms:e_ms].raw_data).hexdigest()
            notes = [f"IDENTICAL to #{audio_hashes[h] + 1}"] if h in audio_hashes else []
            audio_hashes[h] = idx
            if idx > 0:
                if occ["start"] < occurrences[idx-1]["end"]: notes.append(f"OVERLAPS #{idx}")
                elif occ["start"] - occurrences[idx-1]["end"] < 0.5: notes.append(f"NEAR #{idx}")
            if len(variants) > 1 and occ.get("variant"):
                notes.append(occ["variant"] if hidden else f"as '{occ['variant']}'")
            occ["summary_notes"] = ", ".join(notes)

        print("\n" + "="*105)
        print(f"{'#':<3} | {'Time (s)':<10} | {'Detection Method(s)':<35} | {'Notes':<30}")
        print("-" * 105)
        for idx, occ in enumerate(occurrences): print(f"{idx+1:<3} | {occ['start']:>10.2f} | {occ['method']:<35} | {occ['summary_notes']:<30}")
        print("="*105 + "\n")
        
        if detect_only:
            self._write_report(report_path, occurrences)
            return occurrences

        # 4. GENERATION PHASE
        final_vocals, last_end_ms, takes_dir = AudioSegment.empty(), 0, "review_takes"
        if os.path.exists(takes_dir): shutil.rmtree(takes_dir)
        os.makedirs(takes_dir, exist_ok=True)
        task_queue, results, metrics, force_regen = Queue(), {}, {}, set()
        shifts, volumes, f_pads, b_pads = {i: 0 for i in range(len(occurrences))}, {i: 0 for i in range(len(occurrences))}, {i: 0 for i in range(len(occurrences))}, {i: 0 for i in range(len(occurrences))}
        
        if replacement.lower() != "silence":
            print(f"Starting generation of {num_takes} takes...")
            temp_work_dir = os.path.dirname(output_path)
            for i in range(len(occurrences)): task_queue.put(i)
            worker = threading.Thread(target=self._generation_worker, args=(task_queue, results, takes_dir, orig_vocals, background, occurrences, replacement, interactive, num_takes, ctx_ms, shifts, volumes, f_pads, b_pads, temp_work_dir, auto_select, metrics, carrier, reuse_takes, force_regen), daemon=True)
            worker.start()

        for i, occ in enumerate(occurrences):
            s_ms, e_ms = int(occ["start"] * 1000), int(occ["end"] * 1000)
            if replacement.lower() == "silence":
                print(f"\n--- Occurrence {i+1}/{len(occurrences)} at {occ['start']:.2f}s ---")
                chosen = AudioSegment.silent(duration=e_ms-s_ms, frame_rate=orig_vocals.frame_rate).set_channels(orig_vocals.channels)
            else:
                while True:
                    if i in results:
                        s_s, v_db, f_p, b_p = shifts[i]/1000.0, volumes[i], f_pads[i]/1000.0, b_pads[i]/1000.0
                        print(f"\n--- Occurrence {i+1}/{len(occurrences)} at {occ['start']:.2f}s (Shift: {s_s:+.2f}s, Vol: {v_db:+.1f}dB, Pad F:{f_p:+.1f}s B:{b_p:+.1f}s) ---")
                        if not results[i]:
                            print("  [Warning] No takes generated; keeping the original audio here.")
                            chosen, occ["choice"] = orig_vocals[s_ms:e_ms], "original (generation failed)"
                            break
                        if not interactive:
                            if auto_select and metrics.get(i):
                                ctx = (orig_vocals, background, s_ms, e_ms, variants)
                                k, rep = self._auto_choose(results[i], metrics[i], replacement, verify_api, ctx)
                                if rep.get("verified") is False and keep_unverified in ("original", "silence"):
                                    if keep_unverified == "silence":
                                        print(f"  [Unverified] no take was understood in context; muting the voice (background kept)")
                                        chosen = AudioSegment.silent(duration=e_ms - s_ms, frame_rate=orig_vocals.frame_rate).set_channels(orig_vocals.channels)
                                    else:
                                        print(f"  [Unverified] no take was understood in context; keeping the original audio")
                                        chosen = orig_vocals[s_ms:e_ms]
                                    occ["choice"], occ["selection"], occ["metrics"] = f"{keep_unverified} (unverified)", rep, metrics[i]
                                    break
                                occ["choice"], occ["selection"], occ["metrics"] = k + 1, rep, metrics[i]
                                print(f"  Auto-selected take {k+1} (score {metrics[i][k]['score']}, verified {rep['verified']})")
                                chosen = results[i][k]
                            else:
                                chosen, occ["choice"] = results[i][0], 1
                            break
                        else:
                            choice = input(f"Take (1-{num_takes}), 's' silence, 'n' nothing, 'r' regenerate, '+/-' shift, 'v+/v-' vol, 'f+/f-' front, 'b+/b-' back: ").strip().lower()
                            if choice == 'r' or choice in ['+', '-', 'v+', 'v-', 'f+', 'f-', 'b+', 'b-']:
                                if choice == '+': shifts[i] += 200
                                elif choice == '-': shifts[i] -= 200
                                elif choice == 'v+': volumes[i] += 2
                                elif choice == 'v-': volumes[i] -= 2
                                elif choice == 'f+': f_pads[i] += 200
                                elif choice == 'f-': f_pads[i] = max(0, f_pads[i] - 200)
                                elif choice == 'b+': b_pads[i] += 200
                                elif choice == 'b-': b_pads[i] = max(0, b_pads[i] - 200)
                                
                                # Regenerate takes with new settings
                                del results[i]
                                force_regen.add(i)  # new takes, not the cached ones
                                task_queue.put(i)
                                import time
                                while i not in results: time.sleep(0.5)
                                continue
                            elif choice == 'n': chosen, shifts[i] = orig_vocals[int(occ["start"]*1000):int(occ["end"]*1000)], 0; break
                            elif choice == 's': chosen = AudioSegment.silent(duration=e_ms - s_ms, frame_rate=orig_vocals.frame_rate).set_channels(orig_vocals.channels); break
                            try:
                                idx = int(choice) - 1
                                if 0 <= idx < num_takes: chosen = results[i][idx]; break
                            except: pass
                            print("Invalid choice.")
                    else:
                        import time
                        print(f"Waiting for AI takes {i+1}...", end="\r"); time.sleep(1)

            # 5. MERGE PHASE
            s_shifted = int(occ["start"] * 1000) + shifts[i] - f_pads[i]
            e_shifted = int(occ["end"] * 1000) + shifts[i] + b_pads[i]
            final_vocals += orig_vocals[last_end_ms:s_shifted] + chosen
            last_end_ms = e_shifted
            occ["start"], occ["end"] = s_shifted / 1000.0, e_shifted / 1000.0

        if replacement.lower() != "silence":
            task_queue.put(None)
            worker.join()

        print("\nMerging audio...")
        final_vocals += orig_vocals[last_end_ms:]
        final_audio = final_vocals.overlay(background)
        if mix == "splice":
            final_audio = self._splice(original_audio_path, final_audio, occurrences)
        final_audio.export(output_path, format="wav")
        self.final_scan_report = None
        if final_scan_opts and final_scan_opts.get("mode", "off") != "off":
            import final_scan
            print("\nFinal scan of the edited track...")
            self.final_scan_report = final_scan.run_final_scan(
                output_path, background_path, output_path, "\n".join(variants), replacement=replacement,
                mode=final_scan_opts["mode"], threshold=final_scan_opts.get("threshold", 0.8),
                hide_target=bool(getattr(self, "display_target", None)), language=self.language,
                backend=final_scan_opts.get("backend", "local"), model_name=final_scan_opts.get("model", "base"),
                prompt=final_scan_opts.get("prompt"), device=self.device,
                clean=self._clean_word, phonetic=self._phonetic, aligner_backend=self.aligner_backend)
        self._write_report(report_path, occurrences)
        return occurrences

    def _write_report(self, report_path, occurrences):
        """Writes detections, unresolved subtitle hits, per-take metrics and choices as JSON.

        The occurrence text and carrier sentence are omitted when the target is hidden
        (--hide-target).
        """
        if not report_path:
            return
        import json
        clean = lambda v: float(v) if isinstance(v, (np.floating,)) else v
        with open(report_path, "w") as f:
            json.dump({"occurrences": [{k: clean(v) for k, v in o.items() if k not in ("text", "carrier") or not getattr(self, "display_target", None)}
                                       for o in occurrences],
                       "unresolved_subtitle_hits": getattr(self, "unresolved", []),
                       **({"final_scan": self.final_scan_report} if getattr(self, "final_scan_report", None) else {})},
                      f, indent=1, default=str)

    def _mapping_plausible(self, hit, alignment_result, target, min_score):
        """Sanity check for a word placed by forcing subtitle text onto the audio.

        Subtitles and dubs often disagree; then the aligner still "finds" the word, on top of
        other speech. Rejects the hit if its alignment score is below min_score, or if the
        transcript has a different word (3+ letters) covering more than half of the slot.
        `target` is a string or a list of variants; a word equal to ANY variant is not
        "a different word".
        """
        if hit.get("score", 1.0) < min_score:
            return False
        dur = max(hit["end"] - hit["start"], 1e-3)
        tgts = {self._clean_word(v) for v in tv.as_variants(target)}
        for seg in alignment_result.get("segments", []):
            for w in seg.get("words", []):
                if "start" not in w:
                    continue
                cw = self._clean_word(w.get("word", ""))
                ov = min(w["end"], hit["end"]) - max(w["start"], hit["start"])
                if cw not in tgts and len(cw) >= 3 and ov > 0.5 * dur:
                    return False
        return True

    def _refine_bounds(self, occurrences, alignment_result, vocals, target, max_ext=0.3, drop_db=28):
        """Widens each detected word to where its sound actually starts and ends.

        Forced alignment tends to clip word edges. Each boundary is moved outwards while the
        isolated-vocals energy (10 ms frames) stays within drop_db of the word's peak, by at most
        max_ext seconds and never into a neighbouring transcribed word (a word equal to any
        variant of `target`, a string or a list, is not a neighbour). Updates start/end in place.
        """
        words = [w for s in alignment_result.get("segments", []) for w in s.get("words", []) if "start" in w]
        tgts = {self._clean_word(v) for v in tv.as_variants(target)}
        for occ in occurrences:
            s0, e0 = occ["start"], occ["end"]
            prev_end = max([w["end"] for w in words if w["end"] <= s0 + 0.02 and self._clean_word(w["word"]) not in tgts] or [s0 - max_ext])
            next_start = min([w["start"] for w in words if w["start"] >= e0 - 0.02 and self._clean_word(w["word"]) not in tgts] or [e0 + max_ext])
            lo, hi = max(prev_end, s0 - max_ext), min(next_start, e0 + max_ext)
            seg = vocals[int(lo * 1000):int(hi * 1000)]
            frames = [seg[k:k + 10].dBFS for k in range(0, len(seg) - 9, 10)]
            if not frames:
                continue
            a, b = int((s0 - lo) * 100), max(int((s0 - lo) * 100), int((e0 - lo) * 100) - 1)
            peak = max(frames[a:b + 1] or frames)
            while a > 0 and frames[a - 1] > peak - drop_db:
                a -= 1
            while b < len(frames) - 1 and frames[b + 1] > peak - drop_db:
                b += 1
            occ["start"], occ["end"] = round(lo + a / 100, 3), round(lo + (b + 1) / 100, 3)
            if (occ["start"], occ["end"]) != (round(s0, 3), round(e0, 3)):
                occ["aligned_bounds"] = [round(s0, 3), round(e0, 3)]

    def _cue_has_target(self, text, target, threshold=0.8):
        """True if a subtitle cue contains the target: verbatim, or a word that sounds like it.

        Catches spelling variants such as a nickname or baby-talk form of a name. Multi-word
        targets only match verbatim.
        """
        import difflib
        if target.lower() in text.lower():
            return True
        if " " in target.strip():
            return False
        key = self._phonetic(self._clean_word(target))
        return any(difflib.SequenceMatcher(None, self._phonetic(self._clean_word(w)), key).ratio() >= threshold
                   for w in text.split() if len(self._clean_word(w)) >= 3)

    @staticmethod
    def _phonetic(word):
        """Rough phonetic key so spellings that sound alike compare equal (e.g. a name transcribed
        as English-looking words). Folds accents, silent h, y/i, v/b, z/s, soft c, qu/k, and
        drops a final vowel-r ending difference by collapsing vowels before r."""
        import unicodedata
        w = "".join(c for c in unicodedata.normalize("NFD", word.lower()) if unicodedata.category(c) != "Mn")
        for a, b in (("ph", "f"), ("qu", "k"), ("ce", "se"), ("ci", "si"), ("c", "k"), ("z", "s"), ("v", "b"),
                     ("y", "i"), ("h", ""), ("ll", "i"), ("ai", "e"), ("ei", "e")):
            w = w.replace(a, b)
        return re.sub(r"(.)\1+", r"\1", w)

    def _retranscribe_cue(self, sub, target, aligner, audio, pad=1.0, threshold=0.7):
        """Finds the target inside one subtitle cue by transcribing only that stretch of audio.

        The cue (+/- pad s) is cut from the 16 kHz vocals, sent to the Whisper API, and the
        returned segments are force-aligned for word times with `aligner` (an aligner.Aligner;
        `audio` is the whole 16 kHz vocals array). A word (or up to three consecutive
        words joined, e.g. a name heard as two words) matches if it equals the target or reaches
        `threshold` similarity. `target` is a string or a list of variants; the best match over
        all variants wins (ties go to the earlier variant).
        Returns {"start", "end", "fuzzy", "variant"} in absolute seconds (variant = index of
        the matched variant), or None.
        """
        import difflib
        import whisper_api
        sr = 16000
        a = max(0.0, sub["start"] - pad)
        b = min(len(audio) / sr, sub["end"] + pad)
        try:
            res = whisper_api.transcribe_file_array(audio[int(a * sr):int(b * sr)], sr, language=self.language)
        except Exception as e:
            print(f"  - cue re-transcription failed: {e}")
            return None
        segs = [{"text": x["text"], "start": a + float(x["start"]), "end": min(b, a + float(x["end"]))}
                for x in res.get("segments", []) if x.get("text", "").strip()]
        if not segs:
            return None
        try:
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                al = aligner.align(segs, audio)
        except Exception:
            return None
        words = [w for sg in al.get("segments", []) for w in sg.get("words", []) if "start" in w]
        best = None
        for vi, variant in enumerate(tv.as_variants(target)):
            tgt = "".join(self._clean_word(t) for t in variant.split())
            for i in range(len(words)):
                for n in (1, 2, 3):
                    if i + n > len(words):
                        break
                    cand = "".join(self._clean_word(w["word"]) for w in words[i:i + n])
                    r = 1.0 if cand == tgt else max(difflib.SequenceMatcher(None, cand, tgt).ratio(),
                                                    difflib.SequenceMatcher(None, self._phonetic(cand), self._phonetic(tgt)).ratio())
                    if r >= threshold and (best is None or r > best[0]):
                        best = (r, words[i]["start"], words[i + n - 1]["end"], vi)
        if not best:
            return None
        return {"start": best[1], "end": best[2], "fuzzy": best[0] < 1.0, "variant": best[3]}

    def _template_search(self, vocals_path, confirmed, unresolved, max_templates=12):
        """Looks for the target word acoustically inside subtitle cues that could not be mapped.

        Templates are MFCC sequences of the confirmed occurrences. For every unresolved cue
        (+/-1 s), each template is slid over the cue with DTW; the best match is accepted only
        if its distance is below the leave-one-out distances seen between confirmed templates
        (95th percentile) and clearly better than the cue's median. Accepted hits are returned
        as occurrences with method "Acoustic Template"; the rest stay in `unresolved`.
        """
        if len(confirmed) < 3:
            return []
        y, sr = librosa.load(vocals_path, sr=16000, mono=True)
        mf = lambda a, b: librosa.feature.mfcc(y=y[int(a * sr):int(b * sr)], sr=sr, n_mfcc=13, hop_length=160)
        temps = [mf(o["start"], o["end"]) for o in sorted(confirmed, key=lambda o: -(o.get("score") or 1))[:max_templates]]
        temps = [t for t in temps if t.shape[1] >= 8]
        norm = lambda m: (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-6)
        temps = [norm(t) for t in temps]

        def dist(t, x):
            D, wp = librosa.sequence.dtw(t, x, subseq=True, metric="cosine")
            k = int(np.argmin(D[-1]))
            return D[-1, k] / t.shape[1], k, wp

        # Calibration: how far a real occurrence is from the other templates.
        pos = [min(dist(t, u)[0] for j, t in enumerate(temps) if j != i) for i, u in enumerate(temps)]
        limit = float(np.percentile(pos, 95))
        found, still = [], []
        for u in unresolved:
            a, b = max(0.0, u["cue_start"] - 1.0), u["cue_end"] + 1.0
            x = norm(mf(a, b))
            best = min((dist(t, x) + (t.shape[1],) for t in temps), key=lambda r: r[0])
            d, k, wp, tl = best
            start_f = int(wp[-1][1]) if len(wp) else max(0, k - tl)
            # Background: the same templates against random windows of the cue
            bg = np.median([dist(t, x)[0] for t in temps])
            u["template_distance"], u["template_limit"] = round(float(d), 4), round(limit, 4)
            if d <= limit and d < 0.8 * bg:
                found.append({"start": a + start_f * 0.01, "end": a + (k + 1) * 0.01, "method": "Acoustic Template",
                              "score": round(1 - d, 3), "text": None})
            else:
                still.append(u)
        unresolved[:] = still
        return found

    def _reference_window(self, alignment_result, start, end, min_len=6.0, max_len=12.0, gap=1.0):
        """Picks the stretch of speech used as the voice-cloning reference for one occurrence.

        Starts from the transcript segment that contains [start, end] (most likely the same
        speaker) and grows it with neighbouring segments separated by less than `gap` seconds
        until it is at least min_len long, never beyond max_len.
        Returns: (ref_start, ref_end) in seconds; falls back to +/-5 s around the word.
        """
        segs = [s for s in alignment_result.get("segments", []) if "start" in s and "end" in s]
        hit = [k for k, s in enumerate(segs) if s["start"] - 0.3 <= start and s["end"] + 0.3 >= end]
        if not hit:
            return max(0.0, start - 5.0), end + 5.0
        a = b = hit[0]
        while segs[b]["end"] - segs[a]["start"] < min_len:
            grow_left = a > 0 and segs[a]["start"] - segs[a - 1]["end"] < gap
            grow_right = b + 1 < len(segs) and segs[b + 1]["start"] - segs[b]["end"] < gap
            if grow_right and segs[b + 1]["end"] - segs[a]["start"] <= max_len:
                b += 1
            elif grow_left and segs[b]["end"] - segs[a - 1]["start"] <= max_len:
                a -= 1
            else:
                break
        return segs[a]["start"], segs[b]["end"]

    def _auto_choose(self, takes, take_metrics, replacement, verify_api, context=None, pre_ms=2000, post_ms=1500):
        """Ranks one occurrence's takes by their metrics and, if asked, checks intelligibility.

        With verify_api and a context (orig_vocals, background, start_ms, end_ms, target), each
        take is spliced into the surrounding speech (pre_ms before, post_ms after, background
        mixed in) and transcribed with no prompt, so Whisper is not nudged towards the answer.
        `target` may be a string or a list of variants. A take passes if the replacement is
        heard and NO variant is; every variant is masked as *** in the logged transcript.
        Every take is checked and the best-scoring passing take wins.
        Returns: (take index, selection report) from take_selection.pick_best.
        """
        import take_selection
        check, max_checks = None, 6
        if verify_api:
            import whisper_api
            if context is not None:
                vocals, background, s_ms, e_ms, target = context
                variants = tv.as_variants(target)
                a, b = max(0, s_ms - pre_ms), min(len(vocals), e_ms + post_ms)
                max_checks = len(takes)

                def check(k):
                    clip = (vocals[a:s_ms] + takes[k] + vocals[e_ms:b]).overlay(background[a:b])
                    txt = whisper_api.transcribe_segment(clip, None, language=self.language)
                    ok = take_selection.heard(txt, replacement) and not any(take_selection.heard(txt, v) for v in variants)
                    return ok, tv.mask_variants(txt.strip(), variants)
            else:
                def check(k):
                    txt = whisper_api.transcribe_segment(takes[k], None, language=self.language)
                    return take_selection.heard(txt, replacement), txt.strip()
        return take_selection.pick_best(list(enumerate(take_metrics)), check, max_checks=max_checks)

    def _splice(self, original_audio_path, processed, occurrences, margin_ms=60, fade_ms=40):
        """Copies the original track and replaces only the changed windows with processed audio.

        Args: path of the untouched track (WAV, any rate, mono or stereo), the fully processed
        audio (AudioSegment, any rate), occurrences with final start/end. Each window is the
        occurrence +/- margin_ms; windows closer than 3*fade_ms are merged. Every window is
        joined to the original with an equal-length crossfade on each side, so timing is exact.
        Side effect: sets occ["splice_window"] = [start_s, end_s] on each occurrence.
        Returns: AudioSegment at the original track's rate, width and channel count.
        """
        orig = AudioSegment.from_file(original_audio_path)
        if orig.channels > 2:
            raise ValueError("mix=splice supports mono or stereo tracks only")
        proc = processed.set_frame_rate(orig.frame_rate).set_channels(orig.channels).set_sample_width(orig.sample_width)
        wins = []
        for occ in sorted(occurrences, key=lambda o: o["start"]):
            a = max(2 * fade_ms, int(occ["start"] * 1000) - margin_ms)
            b = min(len(orig) - 2 * fade_ms, int(occ["end"] * 1000) + margin_ms)
            if b <= a:
                continue
            if wins and a - wins[-1][1] < 3 * fade_ms:
                wins[-1][1] = max(wins[-1][1], b)
                wins[-1][2].append(occ)
            else:
                wins.append([a, b, [occ]])
        if not wins:
            return orig
        out = orig[:wins[0][0]]
        for k, (a, b, occs) in enumerate(wins):
            out = out.append(proc[a - fade_ms:b + fade_ms], crossfade=fade_ms)
            nxt = wins[k + 1][0] if k + 1 < len(wins) else len(orig)
            out = out.append(orig[b:nxt], crossfade=fade_ms)
            for occ in occs:
                occ["splice_window"] = [a / 1000.0, b / 1000.0]
        assert abs(len(out) - len(orig)) <= 1, (len(out), len(orig))
        return out

    def remux_video(self, original_video_path, new_audio_path, output_video_path, new_subtitle_path=None):
        """Combines the processed audio and subtitles back into the original video container."""
        print(f"Remuxing final video...")
        if new_subtitle_path and os.path.exists(new_subtitle_path):
            cmd = ["ffmpeg", "-i", original_video_path, "-i", new_audio_path, "-i", new_subtitle_path, "-map", "0:v", "-map", "1:a", "-map", "2:s", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "srt", output_video_path, "-y", "-loglevel", "quiet"]
        else:
            cmd = ["ffmpeg", "-i", original_video_path, "-i", new_audio_path, "-map", "0:v", "-map", "1:a", "-map", "0:s?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "copy", output_video_path, "-y", "-loglevel", "quiet"]
        subprocess.run(cmd, check=True)

    def remux_replace_track(self, original_video_path, new_audio_path, track_index, output_video_path):
        """Writes a copy of the video where ONE audio track is replaced and everything else is copied.

        Video, the other audio tracks, subtitles and attachments are stream-copied (bit-identical).
        The new track is encoded with the same codec, sample rate and channel count as the track
        it replaces (bit rate: the original's, at least 192k for AAC / 448k for AC-3 and E-AC-3),
        and keeps its language, title and default flag.
        """
        streams = self.probe_audio_streams(original_video_path)
        src = streams[track_index]
        enc = {"aac": "aac", "ac3": "ac3", "eac3": "eac3", "mp3": "libmp3lame", "opus": "libopus",
               "flac": "flac", "vorbis": "libvorbis"}.get(src["codec_name"], "aac")
        floor = {"aac": 192000, "ac3": 448000, "eac3": 448000}.get(enc, 192000)
        rate = max(int(src["bit_rate"] or 0), floor)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", original_video_path, "-i", new_audio_path,
               "-map", "0:v?"]
        for k in range(len(streams)):
            cmd += ["-map", "1:a:0" if k == track_index else f"0:a:{k}"]
        cmd += ["-map", "0:s?", "-map", "0:t?", "-map_metadata", "0", "-c", "copy",
                f"-c:a:{track_index}", enc, f"-ar:a:{track_index}", str(src["sample_rate"]),
                f"-ac:a:{track_index}", str(src["channels"])]
        if enc != "flac":
            cmd += [f"-b:a:{track_index}", str(rate)]
        for k, st in enumerate(streams):
            cmd += [f"-disposition:a:{k}", "default" if st["default"] else "0"]
            if k == track_index:
                for tag in ("language", "title"):
                    if st[tag]:
                        cmd += [f"-metadata:s:a:{k}", f"{tag}={st[tag]}"]
        cmd += ["-cues_to_front", "1", output_video_path] if output_video_path.endswith(".mkv") else [output_video_path]
        print(f"Remuxing: replacing audio track {track_index} ({src['codec_name']}, {src['channels']} ch, {src['sample_rate']} Hz)...")
        subprocess.run(cmd, check=True)

    def extract_change_snippets(self, video_path, occurrences, output_dir, prefix="change", audio_track=0):
        """Extracts 10 s video clips around each modified section for quick verification.

        audio_track selects which audio stream goes into the clips (the edited one).
        """
        os.makedirs(output_dir, exist_ok=True)
        has_video = bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=index",
                                         "-of", "csv=p=0", video_path], capture_output=True, text=True).stdout.strip())
        for i, occ in enumerate(occurrences):
            if not has_video:
                s = max(0, occ["start"] - 5)
                subprocess.run(["ffmpeg", "-ss", str(s), "-i", video_path, "-map", f"0:a:{audio_track}", "-t", "10",
                                "-c:a", "aac", "-b:a", "192k", os.path.join(output_dir, f"{prefix}_{i+1}.m4a"),
                                "-y", "-loglevel", "quiet"], check=True)
                continue
            s = max(0, occ["start"] - 5)
            cmd = ["ffmpeg", "-ss", str(s), "-i", video_path, "-map", "0:v:0?", "-map", f"0:a:{audio_track}", "-t", "10", "-c:v", "libx264", "-crf", "23", "-c:a", "aac", "-b:a", "192k", os.path.join(output_dir, f"{prefix}_{i+1}.mp4"), "-y", "-loglevel", "quiet"]
            subprocess.run(cmd, check=True)
