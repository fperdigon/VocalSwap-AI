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

# Suppress noisy initialization output from third-party libraries
warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("torchcodec").setLevel(logging.ERROR)

# Import WhisperX with stderr redirected to hide non-fatal FFmpeg library warnings
with contextlib.redirect_stderr(open(os.devnull, "w")):
    try:
        import whisperx
    except ImportError:
        # Fallback if already imported or in different environment
        import whisperx

os.environ["COQUI_TOS_AGREED"] = "1"

class WordReplacer:
    """
    VocalSwap AI: Core class for replacing individual words in video audio.
    Uses AI vocal separation (Demucs), AI transcription (WhisperX), and 
    voice cloning (Coqui TTS) to seamlessly replace audio content.
    """
    
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        """Initializes the replacer with a specific computation device (GPU/CPU)."""
        self.device = device
        print(f"Using device: {self.device}")

    def get_video_hash(self, video_path):
        """
        Generates a unique hash for a video file based on its path and size.
        Used to create consistent temporary directories for caching.
        """
        file_stats = os.stat(video_path)
        return hashlib.md5(f"{video_path}_{file_stats.st_size}".encode()).hexdigest()[:10]

    def extract_audio(self, video_path, output_audio_path, reuse=True):
        """
        Extracts the audio track from a video file using FFmpeg.
        
        Args:
            video_path: Path to the source video.
            output_audio_path: Path where the .wav file will be saved.
            reuse: If True, skips extraction if the output file already exists.
        """
        if reuse and os.path.exists(output_audio_path):
            print(f"Reusing existing audio: {output_audio_path}")
            return output_audio_path
            
        print(f"Extracting audio from {video_path}...")
        cmd = [
            "ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", 
            "-ar", "44100", "-ac", "2", output_audio_path, "-y", "-loglevel", "quiet"
        ]
        subprocess.run(cmd, check=True)
        return output_audio_path

    def extract_subtitles(self, video_path, output_path):
        """
        Attempts to extract the first internal subtitle track from a video.
        
        Args:
            video_path: Path to the source video.
            output_path: Path to save the extracted .srt file.
        Returns:
            Path to the SRT file if successful, None otherwise.
        """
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
            pass
        return None

    def _srt_time_to_seconds(self, time_str):
        """Converts SRT timestamp (HH:MM:SS,mmm) to total seconds (float)."""
        time_str = time_str.replace(',', '.')
        parts = time_str.split(':')
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        return 0.0

    def parse_subtitles(self, srt_path):
        """
        Parses an SRT file into a list of dictionaries containing timing and text.
        
        Args:
            srt_path: Path to the SRT file.
        Returns:
            List of segments: [{"start": float, "end": float, "text": str, ...}]
        """
        if not srt_path or not os.path.exists(srt_path):
            return []
        
        segments = []
        try:
            with open(srt_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # Split by double newline to get individual subtitle blocks
            blocks = re.split(r'\n\s*\n', content.strip())
            for block in blocks:
                lines = [l.strip() for l in block.split('\n') if l.strip()]
                if len(lines) < 2: continue
                
                time_line = ""
                text_start_idx = 0
                for i, line in enumerate(lines[:2]):
                    if '-->' in line:
                        time_line = line
                        text_start_idx = i + 1
                        break
                
                if time_line:
                    # Match timestamps using regex
                    time_match = re.search(r'(\d{2}:\d{2}:\d{2}[.,]\d{3}) --> (\d{2}:\d{2}:\d{2}[.,]\d{3})', time_line)
                    if time_match:
                        text = " ".join(lines[text_start_idx:])
                        text = re.sub(r'<[^>]+>', '', text) # Remove HTML-like tags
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
        """
        Replaces a target word in a string with a replacement word while 
        preserving the original casing (Upper, Capitalized, or Lower).
        """
        pattern = re.compile(rf'\b{re.escape(target)}\b', re.IGNORECASE)
        def replace_func(match):
            matched_text = match.group(0)
            if matched_text.isupper(): return replacement.upper()
            if matched_text[0].isupper(): return replacement.capitalize()
            return replacement.lower()
        return pattern.sub(replace_func, text)

    def generate_modified_subtitles(self, input_srt_path, target, replacement, output_srt_path):
        """
        Creates a new SRT file with the target word replaced in every subtitle line.
        
        Args:
            input_srt_path: Original SRT file.
            target: Word to find.
            replacement: Word to insert.
            output_srt_path: Path to save the new SRT.
        """
        segments = self.parse_subtitles(input_srt_path)
        if not segments: return None
        
        print(f"Generating modified subtitles: {output_srt_path}")
        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(segments):
                new_text = self._replace_word_in_text(seg["text"], target, replacement)
                f.write(f"{i+1}\n")
                f.write(f"{seg['start_str']} --> {seg['end_str']}\n")
                f.write(f"{new_text}\n\n")
        return output_srt_path

    def separate_vocals(self, audio_path, output_dir, reuse=True):
        """
        Uses Demucs to separate vocals from background music and noise.
        Tries high-quality htdemucs_ft first, falls back to htdemucs if OOM.
        
        Args:
            audio_path: Path to the input .wav file.
            output_dir: Directory where stems will be saved.
            reuse: If True, uses existing separation files from disk.
        Returns:
            (vocals_path, no_vocals_path)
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
            # Optimized settings for VRAM management
            cmd = [
                sys.executable, "-m", "demucs.separate", 
                "-n", model_name,
                "--two-stems=vocals", 
                "--segment", "7",
                "--shifts", "1",
                audio_path, 
                "-o", output_dir
            ]
            try:
                subprocess.run(cmd, check=True)
                if os.path.exists(v_path) and os.path.exists(nv_path):
                    return v_path, nv_path
                else:
                    # Search for files if standard path naming differs
                    found_v = glob.glob(os.path.join(output_dir, "**", model_name, filename, "vocals.wav"), recursive=True)
                    if found_v:
                        v = found_v[0]
                        nv = v.replace("vocals.wav", "no_vocals.wav")
                        if os.path.exists(nv): return v, nv
            except subprocess.CalledProcessError as e:
                print(f"Model {model_name} failed (likely Out of Memory).")
                if model_name == models_to_try[-1]: raise e
                print("Trying a lighter model...")
        
        return None, None

    def transcribe_and_align(self, vocals_path, model_name="base", reuse=True):
        """
        Uses WhisperX to transcribe the vocal track and align text to precise timestamps.
        Caches results in a JSON file to speed up subsequent runs.
        """
        import json
        cache_path = os.path.join(os.path.dirname(vocals_path), f"alignment_{model_name}.json")
        
        if reuse and os.path.exists(cache_path):
            print(f"Reusing existing WhisperX alignment from cache...")
            with open(cache_path, 'r') as f:
                return json.load(f)

        compute_type = "float32" if self.device == "cuda" else "int8"
        print(f"Transcribing and aligning with WhisperX...")
        print(f"  - Model: {model_name}")
        print(f"  - Precision: {compute_type}")
        
        model = whisperx.load_model(model_name, self.device, compute_type=compute_type)
        audio = whisperx.load_audio(vocals_path)
        result = model.transcribe(audio, batch_size=4)
        
        # Load alignment model to map text to audio at word level
        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=self.device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, self.device, return_char_alignments=False)
        
        with open(cache_path, 'w') as f:
            json.dump(result, f, indent=2)
            
        del model, model_a
        torch.cuda.empty_cache()
        return result

    def _generation_worker(self, task_queue, results, takes_dir, orig_vocals, background, occurrences, replacement_word, interactive, num_takes, ctx_ms, shifts, volumes, front_pads, back_pads):
        """
        Background thread worker that handles the AI voice generation (XTTS v2).
        By running in a thread, it can prepare takes while the user reviews previous ones.
        """
        print("\n[AI] Loading Voice Model for background generation...")
        # XTTS v2 is loaded once per worker session
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        
        while True:
            try:
                task = task_queue.get()
                if task is None: break # Shutdown signal
                
                i = task
                occ = occurrences[i]
                shift_ms = shifts.get(i, 0)
                vol_db = volumes.get(i, 0)
                f_pad = front_pads.get(i, 0)
                b_pad = back_pads.get(i, 0)
                
                # Calculate window to be replaced
                start_ms = int(occ["start"] * 1000) + shift_ms - f_pad
                end_ms = int(occ["end"] * 1000) + shift_ms + b_pad
                target_duration_ms = end_ms - start_ms
                
                # Create voice reference clip (10s window around target)
                orig_start_ms = int(occ["start"] * 1000)
                orig_end_ms = int(occ["end"] * 1000)
                ref_window = 10000
                ref_clip = orig_vocals[max(0, orig_start_ms - ref_window):min(len(orig_vocals), orig_end_ms + ref_window)]
                ref_path = f"tmp_ref_{i}.wav"
                ref_clip.export(ref_path, format="wav")
                
                # Clean Reference: Remove silence from reference clip to help cloning accuracy
                chunks = split_on_silence(ref_clip, min_silence_len=400, silence_thresh=-45)
                clean_ref_path = ref_path
                if chunks:
                    clean_ref = chunks[0]
                    for chunk in chunks[1:]: clean_ref += chunk
                    clean_ref_path = f"tmp_clean_ref_{i}.wav"
                    clean_ref.export(clean_ref_path, format="wav")

                current_takes = []
                gen_text = occ.get("text", replacement_word)
                
                for j in range(num_takes):
                    rep_path = f"tmp_rep_{i}_{j}.wav"
                    # Generate the cloned voice
                    tts.tts_to_file(text=gen_text, speaker_wav=clean_ref_path, language="en", file_path=rep_path)
                    
                    take = AudioSegment.from_file(rep_path)
                    # Trim generated silence
                    take_chunks = split_on_silence(take, min_silence_len=100, silence_thresh=-45)
                    if take_chunks:
                        take = take_chunks[0]
                        for chunk in take_chunks[1:]: take += chunk
                    
                    # Match original volume and apply user adjustment
                    orig_segment = orig_vocals[orig_start_ms:orig_end_ms]
                    take = take + (orig_segment.dBFS - take.dBFS) + vol_db
                    
                    # Time-stretch to fit the original duration perfectly
                    curr_dur = len(take)
                    if curr_dur > target_duration_ms:
                        tmp_s, tmp_o = f"tmp_s_{i}_{j}.wav", f"tmp_o_{i}_{j}.wav"
                        take.export(tmp_s, format="wav")
                        y, sr = librosa.load(tmp_s)
                        y_s = librosa.effects.time_stretch(y, rate=curr_dur/target_duration_ms, n_fft=2048)
                        sf.write(tmp_o, y_s, sr)
                        take = AudioSegment.from_file(tmp_o)
                        for f in [tmp_s, tmp_o]: 
                            if os.path.exists(f): os.remove(f)
                    elif curr_dur < target_duration_ms:
                        # Pad with digital silence to fit
                        total_pad = target_duration_ms - curr_dur
                        actual_f_pad = min(total_pad, f_pad)
                        actual_b_pad = total_pad - actual_f_pad
                        take = AudioSegment.silent(duration=actual_f_pad) + take + AudioSegment.silent(duration=actual_b_pad)

                    # Export review version (Voice + Original Background)
                    if interactive:
                        c_start = max(0, start_ms - ctx_ms)
                        c_end = min(len(orig_vocals), end_ms + ctx_ms)
                        review_vocals = orig_vocals[c_start:start_ms] + take + orig_vocals[end_ms:c_end]
                        review_full = review_vocals.overlay(background[c_start:c_end])
                        take_name = f"occ_{i+1}_take_{j+1}.wav"
                        review_full.export(os.path.join(takes_dir, take_name), format="wav")
                    
                    current_takes.append(take)
                    if os.path.exists(rep_path): os.remove(rep_path)
                
                results[i] = current_takes
                if os.path.exists(ref_path): os.remove(ref_path)
                if os.path.exists(clean_ref_path) and clean_ref_path != ref_path: os.remove(clean_ref_path)
                
                task_queue.task_done()
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"Error in worker thread: {e}")

        del tts
        torch.cuda.empty_cache()

    def process_audio(self, vocals_path, target_word, replacement_word, alignment_result, background_path, output_path, interactive=False, ctx=2.0, num_takes=20, subtitle_path=None, cluster_threshold=1.0):
        """
        Main processing loop. Detects word occurrences, groups them, 
        coordinates AI generation, and handles the interactive user review.
        """
        print(f"Loading isolated vocals and background audio...")
        orig_vocals = AudioSegment.from_file(vocals_path)
        background = AudioSegment.from_file(background_path)
        ctx_ms = int(ctx * 1000)
        
        # --- 1. DETECTION PHASE ---
        print(f"Scanning WhisperX segments for the word: '{target_word}'...")
        raw_occurrences = []
        for segment in alignment_result["segments"]:
            for word in segment.get("words", []):
                if word.get("word", "").lower().strip(".,!?\" ") == target_word.lower():
                    if "start" in word and "end" in word:
                        raw_occurrences.append({
                            "start": word["start"], 
                            "end": word["end"],
                            "method": "WhisperX (AI)"
                        })

        # Fallback: Subtitle Mapping
        if subtitle_path:
            print(f"Checking subtitles for missing instances...")
            sub_segments = self.parse_subtitles(subtitle_path)
            model_a, metadata, audio_aligned = None, None, None
            
            for sub in sub_segments:
                if target_word.lower() in sub["text"].lower():
                    is_covered = False
                    for occ in raw_occurrences:
                        if abs(occ["start"] - sub["start"]) < 0.5:
                            is_covered = True
                            break
                    
                    if not is_covered:
                        # Try AI force-alignment of subtitle text
                        try:
                            if model_a is None:
                                print(f"  - Loading alignment model for subtitle mapping...")
                                model_a, metadata = whisperx.load_align_model(language_code="en", device=self.device)
                                audio_aligned = whisperx.load_audio(vocals_path)
                            
                            temp_seg = [{"text": sub["text"], "start": sub["start"], "end": sub["end"]}]
                            align_result = whisperx.align(temp_seg, model_a, metadata, audio_aligned, self.device)
                            
                            mapped_word = None
                            if "segments" in align_result and len(align_result["segments"]) > 0:
                                for w in align_result["segments"][0].get("words", []):
                                    if w.get("word", "").lower().strip(".,!?\" ") == target_word.lower():
                                        if "start" in w and "end" in w:
                                            mapped_word = w
                                            break
                            
                            if mapped_word:
                                raw_occurrences.append({"start": mapped_word["start"], "end": mapped_word["end"], "method": "Subtitle Mapping (AI)"})
                            else:
                                raw_occurrences.append({"start": sub["start"], "end": sub["end"], "method": "Subtitle Fallback (Raw)"})
                        except Exception as e:
                            print(f"  - Mapping failed for subtitle at {sub['start']:.2f}s: {e}")
                            raw_occurrences.append({"start": sub["start"], "end": sub["end"], "method": "Subtitle Fallback (Raw)"})
            
            if model_a:
                del model_a
                torch.cuda.empty_cache()

            raw_occurrences.sort(key=lambda x: x["start"])
        
        if not raw_occurrences: raise ValueError(f"Word '{target_word}' not found.")

        # --- 2. CLUSTERING PHASE ---
        print(f"Grouping occurrences within {cluster_threshold}s into clusters...")
        clusters = []
        if raw_occurrences:
            current_cluster = [raw_occurrences[0]]
            for i in range(1, len(raw_occurrences)):
                prev, curr = current_cluster[-1], raw_occurrences[i]
                if curr["start"] - prev["end"] < cluster_threshold:
                    current_cluster.append(curr)
                else:
                    clusters.append(current_cluster)
                    current_cluster = [curr]
            clusters.append(current_cluster)

        # Convert clusters to processing units
        occurrences = []
        for cluster in clusters:
            c_start, c_end = cluster[0]["start"], cluster[-1]["end"]
            methods = sorted(list(set([o["method"] for o in cluster])))
            
            # Helper to replace word in text with preservation of case
            def get_rep(matched_text):
                if matched_text.isupper(): return replacement_word.upper()
                if matched_text[0].isupper(): return replacement_word.capitalize()
                return replacement_word.lower()

            window_buffer = 0.05 
            all_aligned_words = []
            for seg in alignment_result["segments"]:
                for w in seg.get("words", []):
                    if "start" in w and "end" in w:
                        if w["start"] >= c_start - window_buffer and w["end"] <= c_end + window_buffer:
                            all_aligned_words.append(w)
            
            if not all_aligned_words:
                final_text = replacement_word
            else:
                parts = []
                for w in all_aligned_words:
                    word_str = w.get("word", "")
                    if word_str.lower().strip(".,!?\" ") == target_word.lower():
                        parts.append(get_rep(word_str))
                    else:
                        parts.append(word_str)
                final_text = " ".join(parts)

            occurrences.append({"start": c_start, "end": c_end, "method": ", ".join(methods), "text": final_text})

        # --- 3. SUMMARY & DUPLICATE DETECTION ---
        audio_hashes = {}
        for idx, occ in enumerate(occurrences):
            s_ms, e_ms = int(occ["start"] * 1000), int(occ["end"] * 1000)
            segment_data = orig_vocals[s_ms:e_ms].raw_data
            h = hashlib.md5(segment_data).hexdigest()
            notes = [f"IDENTICAL to #{audio_hashes[h] + 1}"] if h in audio_hashes else []
            audio_hashes[h] = idx
            occ["summary_notes"] = ", ".join(notes)

        print("\n" + "="*105)
        print(f"{'#':<3} | {'Time (s)':<10} | {'Detection Method(s)':<35} | {'Notes':<30}")
        print("-" * 105)
        for idx, occ in enumerate(occurrences):
            print(f"{idx+1:<3} | {occ['start']:>10.2f} | {occ['method']:<35} | {occ['summary_notes']:<30}")
        print("="*105 + "\n")
        
        # --- 4. GENERATION & REVIEW ---
        final_vocals = AudioSegment.empty()
        last_end_ms = 0
        takes_dir = "review_takes"
        if os.path.exists(takes_dir): shutil.rmtree(takes_dir)
        os.makedirs(takes_dir, exist_ok=True)

        task_queue, results = Queue(), {}
        shifts = {i: 0 for i in range(len(occurrences))}
        volumes = {i: 0 for i in range(len(occurrences))}
        front_pads = {i: 0 for i in range(len(occurrences))}
        back_pads = {i: 0 for i in range(len(occurrences))}
        
        if replacement_word.lower() != "silence":
            print(f"Starting background generation of {num_takes} takes for each occurrence...")
            for i in range(len(occurrences)): task_queue.put(i)
            worker_thread = threading.Thread(
                target=self._generation_worker, 
                args=(task_queue, results, takes_dir, orig_vocals, background, occurrences, replacement_word, interactive, num_takes, ctx_ms, shifts, volumes, front_pads, back_pads),
                daemon=True
            )
            worker_thread.start()

        for i, occ in enumerate(occurrences):
            start_ms, end_ms = int(occ["start"] * 1000), int(occ["end"] * 1000)
            chosen_replacement = None
            
            if replacement_word.lower() == "silence":
                print(f"\n--- Occurrence {i+1}/{len(occurrences)} at {occ['start']:.2f}s ---")
                chosen_replacement = AudioSegment.silent(duration=end_ms - start_ms, frame_rate=orig_vocals.frame_rate)
            else:
                while True:
                    if i in results:
                        current_takes = results[i]
                        s_sec, v_db, f_p, b_p = shifts[i]/1000.0, volumes[i], front_pads[i]/1000.0, back_pads[i]/1000.0
                        print(f"\n--- Occurrence {i+1}/{len(occurrences)} at {occ['start']:.2f}s (Shift: {s_sec:+.2f}s, Vol: {v_db:+.1f}dB, Pad F:{f_p:+.1f}s B:{b_p:+.1f}s) ---")
                        
                        if not interactive:
                            chosen_replacement = current_takes[0]
                            break
                        else:
                            choice = input(f"Take (1-{num_takes}), 's' silence, 'n' nothing, 'r' regenerate, '+/-' shift, 'v+/v-' vol, 'f+/f-' front, 'b+/b-' back: ").strip().lower()
                            if choice == 'r':
                                if i in results: del results[i]
                                task_queue.put(i)
                                import time
                                while i not in results: time.sleep(0.5)
                                continue
                            if choice == '+': shifts[i] += 200
                            elif choice == '-': shifts[i] -= 200
                            elif choice == 'v+': volumes[i] += 2
                            elif choice == 'v-': volumes[i] -= 2
                            elif choice == 'f+': front_pads[i] += 200
                            elif choice == 'f-': front_pads[i] = max(0, front_pads[i] - 200)
                            elif choice == 'b+': back_pads[i] += 200
                            elif choice == 'b-': back_pads[i] = max(0, back_pads[i] - 200)
                            elif choice in ['+', '-', 'v+', 'v-', 'f+', 'f-', 'b+', 'b-']:
                                if i in results: del results[i]
                                task_queue.put(i)
                                import time
                                while i not in results: time.sleep(0.5)
                                continue
                            elif choice == 'n':
                                chosen_replacement, shifts[i] = orig_vocals[int(occ["start"]*1000):int(occ["end"]*1000)], 0
                                break
                            elif choice == 's':
                                chosen_replacement = AudioSegment.silent(duration=end_ms - start_ms, frame_rate=orig_vocals.frame_rate)
                                break
                            try:
                                idx = int(choice) - 1
                                if 0 <= idx < num_takes:
                                    chosen_replacement = current_takes[idx]
                                    break
                            except: pass
                            print("Invalid choice.")
                    else:
                        import time
                        print(f"Waiting for AI takes {i+1}...", end="\r")
                        time.sleep(1)

            # --- 5. MERGE PHASE ---
            s_shifted = int(occ["start"] * 1000) + shifts[i] - front_pads[i]
            e_shifted = int(occ["end"] * 1000) + shifts[i] + back_pads[i]
            final_vocals += orig_vocals[last_end_ms:s_shifted]
            final_vocals += chosen_replacement
            last_end_ms = e_shifted
            occ["start"], occ["end"] = s_shifted / 1000.0, e_shifted / 1000.0

        if replacement_word.lower() != "silence":
            task_queue.put(None)
            worker_thread.join()

        print("\nMerging all chosen replacements with background audio...")
        final_vocals += orig_vocals[last_end_ms:]
        final_audio = final_vocals.overlay(background)
        final_audio.export(output_path, format="wav")
        return occurrences

    def remux_video(self, original_video_path, new_audio_path, output_video_path, new_subtitle_path=None):
        """Combines the processed audio and subtitles back into the original video container."""
        print(f"Combining video stream with new audio and subtitles...")
        if new_subtitle_path and os.path.exists(new_subtitle_path):
            cmd = ["ffmpeg", "-i", original_video_path, "-i", new_audio_path, "-i", new_subtitle_path, "-map", "0:v", "-map", "1:a", "-map", "2:s", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "srt", output_video_path, "-y", "-loglevel", "quiet"]
        else:
            cmd = ["ffmpeg", "-i", original_video_path, "-i", new_audio_path, "-map", "0:v", "-map", "1:a", "-map", "0:s?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "copy", output_video_path, "-y", "-loglevel", "quiet"]
        subprocess.run(cmd, check=True)

    def extract_change_snippets(self, video_path, occurrences, output_dir, prefix="change"):
        """Extracts short video clips around each modified section for quick verification."""
        os.makedirs(output_dir, exist_ok=True)
        for i, occ in enumerate(occurrences):
            s = max(0, occ["start"] - 5)
            cmd = ["ffmpeg", "-ss", str(s), "-i", video_path, "-t", "10", "-c:v", "libx264", "-crf", "23", "-c:a", "aac", "-b:a", "192k", os.path.join(output_dir, f"{prefix}_{i+1}.mp4"), "-y", "-loglevel", "quiet"]
            subprocess.run(cmd, check=True)
