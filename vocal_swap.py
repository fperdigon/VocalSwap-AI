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

# --- Initialization and Suppression ---
# Suppress noisy initialization output from third-party libraries (Lightning, Torchcodec, etc.)
warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("torchcodec").setLevel(logging.ERROR)

# Import WhisperX with stderr redirected to hide non-fatal FFmpeg library warnings
with contextlib.redirect_stderr(open(os.devnull, "w")):
    try:
        import whisperx
    except ImportError:
        import whisperx

# Automatically agree to Coqui TTS license
os.environ["COQUI_TOS_AGREED"] = "1"

class VocalSwapAI:
    """
    VocalSwap AI: Unified class for replacing words or full sentences in video audio.
    
    This class coordinates the entire AI pipeline:
    1. Audio extraction and vocal/background separation (Demucs).
    2. Transcription and precise word-level alignment (WhisperX).
    3. Multi-tiered detection (AI, Subtitle Mapping, Subtitle Fallback).
    4. Voice cloning and generation (Coqui XTTS v2).
    5. Seamless audio merging and final video remuxing (FFmpeg).
    """
    
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        """Initializes the AI engine with a specific computation device (GPU/CPU)."""
        self.device = device
        print(f"Using device: {self.device}")

    def get_video_hash(self, video_path):
        """Generates a unique 10-character hash for a video file based on its path and size."""
        file_stats = os.stat(video_path)
        return hashlib.md5(f"{video_path}_{file_stats.st_size}".encode()).hexdigest()[:10]

    def extract_audio(self, video_path, output_audio_path, reuse=True):
        """
        Extracts the audio track from a video file into a 16-bit PCM WAV file.
        
        Args:
            video_path: Path to the source video file.
            output_audio_path: Destination path for the extracted audio.
            reuse: If True, skips extraction if the file already exists.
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
        """Generates a new SRT file with the target word/phrase replaced globally."""
        segments = self.parse_subtitles(input_srt_path)
        if not segments: return None
        
        print(f"Generating modified subtitles: {output_srt_path}")
        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(segments):
                new_text = self._replace_word_in_text(seg["text"], target, replacement)
                f.write(f"{i+1}\n{seg['start_str']} --> {seg['end_str']}\n{new_text}\n\n")
        return output_srt_path

    def separate_vocals(self, audio_path, output_dir, reuse=True):
        """Uses Demucs to isolate vocals. Tries htdemucs_ft first, then htdemucs as fallback."""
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
            cmd = [sys.executable, "-m", "demucs.separate", "-n", model_name, "--two-stems=vocals", "--segment", "7", "--shifts", "1", audio_path, "-o", output_dir]
            try:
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

    def transcribe_and_align(self, vocals_path, model_name="base", reuse=True):
        """Uses WhisperX to transcribe and align audio. Precision is float32 for accuracy."""
        import json
        cache_path = os.path.join(os.path.dirname(vocals_path), f"alignment_{model_name}.json")
        if reuse and os.path.exists(cache_path):
            print(f"Reusing existing WhisperX alignment from cache...")
            with open(cache_path, 'r') as f: return json.load(f)

        compute_type = "float32" if self.device == "cuda" else "int8"
        print(f"Transcribing and aligning with WhisperX...")
        print(f"  - Model: {model_name}, Precision: {compute_type}")
        
        model = whisperx.load_model(model_name, self.device, compute_type=compute_type)
        audio = whisperx.load_audio(vocals_path)
        result = model.transcribe(audio, batch_size=4)
        
        # Load second alignment model for word-level timestamps
        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=self.device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, self.device, return_char_alignments=False)
        
        with open(cache_path, 'w') as f: json.dump(result, f, indent=2)
        del model, model_a
        torch.cuda.empty_cache()
        return result

    def _find_phrase_in_words(self, words, target_phrase):
        """Finds a sequence of words matching the target phrase and returns start/end times."""
        target_tokens = target_phrase.lower().split()
        if not target_tokens: return []
        
        results = []
        for i in range(len(words) - len(target_tokens) + 1):
            match = True
            for j in range(len(target_tokens)):
                word_clean = words[i+j].get("word", "").lower().strip(".,!?\" ")
                if word_clean != target_tokens[j]:
                    match = False
                    break
            if match:
                start = words[i].get("start")
                end = words[i + len(target_tokens) - 1].get("end")
                if start is not None and end is not None:
                    results.append({"start": start, "end": end})
        return results

    def _generation_worker(self, task_queue, results, takes_dir, orig_vocals, background, occurrences, replacement, interactive, num_takes, ctx_ms, shifts, volumes, f_pads, b_pads, temp_work_dir):
        """Background thread worker for generating AI voice takes using XTTS v2."""
        print("\n[AI] Loading Voice Model for background generation...")
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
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
                ref_clip = orig_vocals[max(0, ref_start - 10000):min(len(orig_vocals), ref_end + 10000)]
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

                current_takes = []
                gen_text = occ.get("text", replacement)
                for j in range(num_takes):
                    rep_p = os.path.join(temp_work_dir, f"tmp_rep_{i}_{j}.wav")
                    tts.tts_to_file(text=gen_text, speaker_wav=clean_ref_path, language="en", file_path=rep_p)
                    take = AudioSegment.from_file(rep_p)
                    # Clean the generated take
                    take_chunks = split_on_silence(take, min_silence_len=100, silence_thresh=-45)
                    if take_chunks:
                        take = take_chunks[0]
                        for chunk in take_chunks[1:]: take += chunk
                    
                    # Normalize volume and apply user adjustment
                    orig_seg = orig_vocals[ref_start:ref_end]
                    take = take + (orig_seg.dBFS - take.dBFS) + volumes[i]
                    
                    # Ensure exact timing via time-stretching or padding
                    if len(take) > tar_dur:
                        tmp_s = os.path.join(temp_work_dir, f"tmp_s_{i}_{j}.wav")
                        tmp_o = os.path.join(temp_work_dir, f"tmp_o_{i}_{j}.wav")
                        take.export(tmp_s, format="wav")
                        y, sr = librosa.load(tmp_s)
                        y_s = librosa.effects.time_stretch(y, rate=len(take)/tar_dur, n_fft=2048)
                        sf.write(tmp_o, y_s, sr)
                        take = AudioSegment.from_file(tmp_o)
                        for f in [tmp_s, tmp_o]: 
                            if os.path.exists(f): os.remove(f)
                    elif len(take) < tar_dur:
                        tot_pad = tar_dur - len(take)
                        take = AudioSegment.silent(duration=min(tot_pad, f_pads[i])) + take + AudioSegment.silent(duration=max(0, tot_pad - f_pads[i]))

                    # Create review snippet (Voice + Original Background)
                    if interactive:
                        c_s, c_e = max(0, s_ms - ctx_ms), min(len(orig_vocals), e_ms + ctx_ms)
                        review = (orig_vocals[c_s:s_ms] + take + orig_vocals[e_ms:c_e]).overlay(background[c_s:c_e])
                        review.export(os.path.join(takes_dir, f"occ_{i+1}_take_{j+1}.wav"), format="wav")
                    current_takes.append(take)
                    if os.path.exists(rep_p): os.remove(rep_p)
                results[i] = current_takes
                if clean_ref_path != ref_path and os.path.exists(clean_ref_path): os.remove(clean_ref_path)
                if os.path.exists(ref_path): os.remove(ref_path)
                task_queue.task_done()
            except Exception as e:
                print(f"Error in AI worker: {e}")
        del tts
        torch.cuda.empty_cache()

    def process_audio(self, vocals_path, target, replacement, alignment_result, background_path, output_path, mode="word", interactive=False, ctx=2.0, num_takes=20, subtitle_path=None, cluster_threshold=1.0, sub_mode="mapping"):
        """Unified processing loop for word/phrase or full sentence replacement."""
        print(f"Loading isolated vocals and background audio...")
        orig_vocals, background = AudioSegment.from_file(vocals_path), AudioSegment.from_file(background_path)
        ctx_ms = int(ctx * 1000)
        
        # 1. DETECTION PHASE
        print(f"Scanning for target: '{target}' in {mode} mode...")
        raw_occurrences = []
        if mode == "word":
            for segment in alignment_result["segments"]:
                # NEW: Support multi-word phrase detection in word mode
                found_phrases = self._find_phrase_in_words(segment.get("words", []), target)
                for ph in found_phrases:
                    raw_occurrences.append({"start": ph["start"], "end": ph["end"], "method": "WhisperX (AI)"})
        else: # sentence mode
            for i, segment in enumerate(alignment_result["segments"]):
                if target.lower() in segment.get("text", "").lower():
                    raw_occurrences.append({"start": segment["start"], "end": segment["end"], "method": "WhisperX (AI)", "text": segment["text"]})

        # Subtitle Fallback & Mapping
        if subtitle_path:
            print(f"Checking subtitles for missing instances (Sub-mode: {sub_mode})...")
            sub_segments = self.parse_subtitles(subtitle_path)
            model_a, metadata, audio_aligned = None, None, None
            for sub in sub_segments:
                if target.lower() in sub["text"].lower():
                    if not any(abs(occ["start"] - sub["start"]) < 0.5 for occ in raw_occurrences):
                        method = "Subtitle Fallback (Raw)"
                        
                        if sub_mode == "mapping":
                            try:
                                if model_a is None:
                                    print(f"  - Loading alignment model for subtitle mapping...")
                                    model_a, metadata = whisperx.load_align_model(language_code="en", device=self.device)
                                    audio_aligned = whisperx.load_audio(vocals_path)
                                temp_seg = [{"text": sub["text"], "start": sub["start"], "end": sub["end"]}]
                                align_res = whisperx.align(temp_seg, model_a, metadata, audio_aligned, self.device)
                                if "segments" in align_res and len(align_res["segments"]) > 0:
                                    # Find phrase/word within aligned subtitle
                                    if mode == "word":
                                        mapped = self._find_phrase_in_words(align_res["segments"][0].get("words", []), target)
                                        if mapped:
                                            sub["start"], sub["end"] = mapped[0]["start"], mapped[0]["end"]
                                            method = "Subtitle Mapping (AI)"
                                    else:
                                        sub["start"], sub["end"] = align_res["segments"][0].get("start", sub["start"]), align_res["segments"][0].get("end", sub["end"])
                                        method = "Subtitle Mapping (AI)"
                            except: pass
                        else:
                            method = "Subtitle Raw (User Choice)"

                        raw_occurrences.append({"start": sub["start"], "end": sub["end"], "method": method, "text": sub["text"] if mode == "sentence" else None})
            if model_a:
                del model_a
                torch.cuda.empty_cache()
            raw_occurrences.sort(key=lambda x: x["start"])
        
        if not raw_occurrences: raise ValueError(f"Target '{target}' not found.")

        # 2. CLUSTERING PHASE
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
                final_text = self._replace_word_in_text(orig_text, target, replacement)
            else:
                # Word mode text reconstruction
                window_buffer, all_aligned_words = 0.05, []
                for seg in alignment_result["segments"]:
                    for w in seg.get("words", []):
                        if "start" in w and "end" in w and w["start"] >= c_start - window_buffer and w["end"] <= c_end + window_buffer: all_aligned_words.append(w)
                if not all_aligned_words: final_text = replacement
                else:
                    # Logic to replace phrase while keeping words around it
                    phrase_tokens = target.lower().split()
                    parts = []
                    ti = 0
                    while ti < len(all_aligned_words):
                        match = True
                        for tj in range(len(phrase_tokens)):
                            if ti + tj >= len(all_aligned_words) or all_aligned_words[ti+tj].get("word", "").lower().strip(".,!?\" ") != phrase_tokens[tj]:
                                match = False; break
                        if match:
                            # Replaced matched phrase
                            matched_text = " ".join([w.get("word", "") for w in all_aligned_words[ti:ti+len(phrase_tokens)]])
                            if matched_text.isupper(): parts.append(replacement.upper())
                            elif matched_text[0].isupper(): parts.append(replacement.capitalize())
                            else: parts.append(replacement.lower())
                            ti += len(phrase_tokens)
                        else:
                            parts.append(all_aligned_words[ti].get("word", ""))
                            ti += 1
                    final_text = " ".join(parts)
            occurrences.append({"start": c_start, "end": c_end, "method": methods, "text": final_text})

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
            occ["summary_notes"] = ", ".join(notes)

        print("\n" + "="*105)
        print(f"{'#':<3} | {'Time (s)':<10} | {'Detection Method(s)':<35} | {'Notes':<30}")
        print("-" * 105)
        for idx, occ in enumerate(occurrences): print(f"{idx+1:<3} | {occ['start']:>10.2f} | {occ['method']:<35} | {occ['summary_notes']:<30}")
        print("="*105 + "\n")
        
        # 4. GENERATION PHASE
        final_vocals, last_end_ms, takes_dir = AudioSegment.empty(), 0, "review_takes"
        if os.path.exists(takes_dir): shutil.rmtree(takes_dir)
        os.makedirs(takes_dir, exist_ok=True)
        task_queue, results = Queue(), {}
        shifts, volumes, f_pads, b_pads = {i: 0 for i in range(len(occurrences))}, {i: 0 for i in range(len(occurrences))}, {i: 0 for i in range(len(occurrences))}, {i: 0 for i in range(len(occurrences))}
        
        if replacement.lower() != "silence":
            print(f"Starting generation of {num_takes} takes...")
            temp_work_dir = os.path.dirname(output_path)
            for i in range(len(occurrences)): task_queue.put(i)
            worker = threading.Thread(target=self._generation_worker, args=(task_queue, results, takes_dir, orig_vocals, background, occurrences, replacement, interactive, num_takes, ctx_ms, shifts, volumes, f_pads, b_pads, temp_work_dir), daemon=True)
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
                        if not interactive: chosen = results[i][0]; break
                        else:
                            choice = input(f"Take (1-{num_takes}), 's' silence, 'n' nothing, 'r' regenerate, '+/-' shift, 'v+/v-' vol, 'f+/f-' front, 'b+/b-' back: ").strip().lower()
                            if choice == 'r': 
                                del results[i]; task_queue.put(i)
                                import time
                                while i not in results: time.sleep(0.5)
                                continue
                            if choice == '+': shifts[i] += 200
                            elif choice == '-': shifts[i] -= 200
                            elif choice == 'v+': volumes[i] += 2
                            elif choice == 'v-': volumes[i] -= 2
                            elif choice == 'f+': f_pads[i] += 200
                            elif choice == 'f-': f_pads[i] = max(0, f_pads[i] - 200)
                            elif choice == 'b+': b_pads[i] += 200
                            elif choice == 'b-': b_pads[i] = max(0, b_pads[i] - 200)
                            elif choice in ['+', '-', 'v+', 'v-', 'f+', 'f-', 'b+', 'b-']:
                                del results[i]; task_queue.put(i)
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
        final_audio.export(output_path, format="wav")
        return occurrences

    def remux_video(self, original_video_path, new_audio_path, output_video_path, new_subtitle_path=None):
        """Combines the processed audio and subtitles back into the original video container."""
        print(f"Remuxing final video...")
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
