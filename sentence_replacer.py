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
import re
from pydub import AudioSegment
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
        import whisperx

# Accept Coqui TTS license automatically
os.environ["COQUI_TOS_AGREED"] = "1"

class SentenceReplacer:
    """
    VocalSwap AI: Specialized class for replacing entire sentences or clusters of speech.
    Unlike WordReplacer, this groups nearby speech segments to ensure natural-sounding
    delivery and proper prosody when replacing context around a target word.
    """
    
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        """Initializes the replacer with a specific computation device (GPU/CPU)."""
        self.device = device
        print(f"Using device: {self.device}")

    def extract_audio(self, video_path, output_audio_path):
        """
        Extracts the audio track from a video file using FFmpeg.
        
        Args:
            video_path: Path to the source video.
            output_audio_path: Path where the .wav file will be saved.
        """
        print(f"Extracting audio from {video_path}...")
        cmd = [
            "ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", 
            "-ar", "44100", "-ac", "2", output_audio_path, "-y", "-loglevel", "quiet"
        ]
        subprocess.run(cmd, check=True)
        return output_audio_path

    def separate_vocals(self, audio_path, output_dir, reuse=True):
        """
        Uses Demucs to separate vocals from background music and noise.
        
        Args:
            audio_path: Path to input .wav.
            output_dir: Directory for stems.
            reuse: Use existing files if found.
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
            print(f"Separating vocals with Demucs ({model_name})...")
            cmd = [
                sys.executable, "-m", "demucs.separate", 
                "-n", model_name,
                "--two-stems=vocals", 
                audio_path, 
                "-o", output_dir
            ]
            try:
                subprocess.run(cmd, check=True)
                v_path = os.path.join(output_dir, model_name, filename, "vocals.wav")
                nv_path = os.path.join(output_dir, model_name, filename, "no_vocals.wav")
                
                if os.path.exists(v_path) and os.path.exists(nv_path):
                    return v_path, nv_path
                else:
                    found_v = glob.glob(os.path.join(output_dir, "**", model_name, filename, "vocals.wav"), recursive=True)
                    if found_v:
                        v = found_v[0]
                        nv = v.replace("vocals.wav", "no_vocals.wav")
                        if os.path.exists(nv): return v, nv
            except subprocess.CalledProcessError:
                print(f"Model {model_name} failed.")
                if model_name == models_to_try[-1]: raise
                print("Trying a lighter model...")

        return None, None

    def transcribe_and_align(self, vocals_path, model_name="base", reuse=True):
        """
        Uses WhisperX to transcribe audio and align text to timestamps.
        Caches results in a JSON file.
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
        
        batch_size = 4
        model = whisperx.load_model(model_name, self.device, compute_type=compute_type)
        audio = whisperx.load_audio(vocals_path)
        result = model.transcribe(audio, batch_size=batch_size)
        
        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=self.device)
        result = whisperx.align(result["segments"], model_a, metadata, audio, self.device, return_char_alignments=False)
        
        with open(cache_path, 'w') as f:
            json.dump(result, f, indent=2)

        del model, model_a
        torch.cuda.empty_cache()
        return result

    def generate_replacement(self, text, reference_audio_path, output_path):
        """
        Generates voice clone for a long string of text using Coqui TTS (XTTS v2).
        
        Args:
            text: The full sentence to generate.
            reference_audio_path: Audio of the original speaker.
            output_path: Where to save the generated .wav.
        """
        print(f"Generating voice clone for text: \"{text}\"")
        # Clean reference audio to improve cloning quality
        from pydub.silence import split_on_silence
        ref = AudioSegment.from_file(reference_audio_path)
        chunks = split_on_silence(ref, min_silence_len=400, silence_thresh=-45)
        if chunks:
            clean_ref = chunks[0]
            for chunk in chunks[1:]: clean_ref += chunk
            clean_ref.export("tmp_clean_ref.wav", format="wav")
            reference_audio_path = "tmp_clean_ref.wav"

        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        tts.tts_to_file(text=text, speaker_wav=reference_audio_path, language="en", file_path=output_path)
        
        del tts
        torch.cuda.empty_cache()
        if os.path.exists("tmp_clean_ref.wav"): os.remove("tmp_clean_ref.wav")
        return output_path

    def extract_subtitles(self, video_path, output_path):
        """Extracts the first internal subtitle track to an SRT file."""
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
        """Converts SRT timestamp to float seconds."""
        time_str = time_str.replace(',', '.')
        parts = time_str.split(':')
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        return 0.0

    def parse_subtitles(self, srt_path):
        """Parses SRT file into timing/text dictionaries."""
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
                        text = re.sub(r'<[^>]+>', '', text)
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

    def generate_modified_subtitles(self, input_srt_path, target, replacement, output_srt_path):
        """Creates a new SRT file with the target word replaced globally."""
        segments = self.parse_subtitles(input_srt_path)
        if not segments: return None
        
        print(f"Generating modified subtitles: {output_srt_path}")
        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(segments):
                new_text = self._replace_word_in_text(seg["text"], target, replacement)
                f.write(f"{i+1}\n{seg['start_str']} --> {seg['end_str']}\n{new_text}\n\n")
        return output_srt_path

    def _replace_word_in_text(self, text, target, replacement):
        """Replaces target word while preserving its original case."""
        pattern = re.compile(rf'\b{re.escape(target)}\b', re.IGNORECASE)
        def replace_func(match):
            matched_text = match.group(0)
            if matched_text.isupper(): return replacement.upper()
            if matched_text[0].isupper(): return replacement.capitalize()
            return replacement.lower()
        return pattern.sub(replace_func, text)

    def process_audio(self, vocals_path, target_word, replacement_word, alignment_result, background_path, output_path, subtitle_path=None, cluster_threshold=1.0):
        """
        Groups nearby occurrences into clusters and replaces the entire cluster text.
        This ensures speech sounds natural rather than like individual word inserts.
        """
        print(f"Loading isolated vocals and background audio...")
        orig_vocals = AudioSegment.from_file(vocals_path)
        background = AudioSegment.from_file(background_path)
        
        # 1. Identify segments containing the target word
        segment_methods = {}
        print(f"Scanning WhisperX segments for the word: '{target_word}'...")
        target_indices = []
        for i, segment in enumerate(alignment_result["segments"]):
            contains = False
            for word in segment.get("words", []):
                if word.get("word", "").lower().strip(".,!?\" ") == target_word.lower():
                    contains = True
                    break
            if contains:
                target_indices.append(i)
                segment_methods[i] = "WhisperX (AI)"

        # Fallback: Subtitle Mapping
        if subtitle_path:
            print(f"Checking subtitles for missing instances...")
            sub_segments = self.parse_subtitles(subtitle_path)
            sub_found_count, model_a, metadata, audio_aligned = 0, None, None, None
            for sub in sub_segments:
                if target_word.lower() in sub["text"].lower():
                    is_covered = False
                    for idx in target_indices:
                        if abs(alignment_result["segments"][idx]["start"] - sub["start"]) < 0.5:
                            is_covered = True
                            break
                    
                    if not is_covered:
                        method = "Subtitle Fallback (Raw)"
                        try:
                            if model_a is None:
                                print(f"  - Loading alignment model for subtitle mapping...")
                                import whisperx
                                model_a, metadata = whisperx.load_align_model(language_code="en", device=self.device)
                                audio_aligned = whisperx.load_audio(vocals_path)
                            
                            temp_seg = [{"text": sub["text"], "start": sub["start"], "end": sub["end"]}]
                            align_result = whisperx.align(temp_seg, model_a, metadata, audio_aligned, self.device)
                            
                            if "segments" in align_result and len(align_result["segments"]) > 0:
                                sub["start"] = align_result["segments"][0].get("start", sub["start"])
                                sub["end"] = align_result["segments"][0].get("end", sub["end"])
                                method = "Subtitle Mapping (AI)"
                        except Exception as e:
                            print(f"  - Mapping failed for subtitle at {sub['start']:.2f}s: {e}")

                        print(f"  [Subtitles] Found word at {sub['start']:.2f}s (Method: {method}).")
                        new_idx = len(alignment_result["segments"])
                        alignment_result["segments"].append({
                            "start": sub["start"], "end": sub["end"], "text": sub["text"],
                            "words": [{"word": target_word, "start": sub["start"], "end": sub["end"]}]
                        })
                        segment_methods[new_idx] = method
                        sub_found_count += 1
            
            if model_a:
                del model_a
                torch.cuda.empty_cache()
            
            if sub_found_count > 0:
                # Re-sort and re-index after adding new segments
                methods_by_time = {alignment_result["segments"][i]["start"]: m for i, m in segment_methods.items()}
                alignment_result["segments"].sort(key=lambda x: x["start"])
                target_indices = []
                segment_methods = {}
                for i, segment in enumerate(alignment_result["segments"]):
                    for word in segment.get("words", []):
                        if word.get("word", "").lower().strip(".,!?\" ") == target_word.lower():
                            target_indices.append(i)
                            segment_methods[i] = methods_by_time.get(segment["start"], "WhisperX (AI)")
                            break
            if sub_found_count == 0: print("  No additional instances found in subtitles.")

        if not target_indices: raise ValueError(f"Target word '{target_word}' not found.")

        # 2. Clustering
        print(f"Clustering nearby sentences (within {cluster_threshold}s) for natural flow...")
        clusters, cluster_methods = [], []
        if target_indices:
            current_cluster = [target_indices[0]]
            for i in range(1, len(target_indices)):
                prev_idx, curr_idx = current_cluster[-1], target_indices[i]
                gap = alignment_result["segments"][curr_idx]["start"] - alignment_result["segments"][prev_idx]["end"]
                if gap < cluster_threshold:
                    for mid_idx in range(prev_idx + 1, curr_idx + 1):
                        if mid_idx not in current_cluster: current_cluster.append(mid_idx)
                else:
                    clusters.append(current_cluster)
                    methods = [segment_methods.get(idx, "WhisperX (AI)") for idx in current_cluster if idx in target_indices]
                    cluster_methods.append(", ".join(sorted(list(set(methods)))))
                    current_cluster = [curr_idx]
            clusters.append(current_cluster)
            methods = [segment_methods.get(idx, "WhisperX (AI)") for idx in current_cluster if idx in target_indices]
            cluster_methods.append(", ".join(sorted(list(set(methods)))))

        # 3. Summary & Hashing
        cluster_hashes, cluster_notes = {}, []
        for idx, cluster in enumerate(clusters):
            first_seg, last_seg = alignment_result["segments"][cluster[0]], alignment_result["segments"][cluster[-1]]
            segment_data = orig_vocals[int(first_seg["start"]*1000):int(last_seg["end"]*1000)].raw_data
            h = hashlib.md5(segment_data).hexdigest()
            
            notes = [f"IDENTICAL to #{cluster_hashes[h] + 1}"] if h in cluster_hashes else []
            cluster_hashes[h] = idx
            
            if idx > 0:
                prev_last_seg = alignment_result["segments"][clusters[idx-1][-1]]
                if first_seg["start"] < prev_last_seg["end"]: notes.append(f"OVERLAPS #{idx}")
                elif first_seg["start"] - prev_last_seg["end"] < 0.5: notes.append(f"NEAR #{idx}")
            cluster_notes.append(", ".join(notes))

        print("\n" + "="*105)
        print(f"{'#':<3} | {'Time (s)':<10} | {'Detection Method(s)':<35} | {'Notes':<40}")
        print("-" * 105)
        for idx, cluster in enumerate(clusters):
            print(f"{idx+1:<3} | {alignment_result['segments'][cluster[0]]['start']:>10.2f} | {cluster_methods[idx]:<35} | {cluster_notes[idx]:<40}")
        print("="*105 + "\n")

        # 4. Processing
        occurrences, final_vocals, last_end_ms = [], AudioSegment.empty(), 0
        from pydub.silence import split_on_silence

        for cluster_idx, indices in enumerate(clusters):
            indices.sort()
            first_seg, last_seg = alignment_result["segments"][indices[0]], alignment_result["segments"][indices[-1]]
            start_ms, end_ms = int(first_seg["start"] * 1000), int(last_seg["end"] * 1000)
            orig_text = " ".join([alignment_result["segments"][i]["text"].strip() for i in indices])
            new_text = self._replace_word_in_text(orig_text, target_word, replacement_word)
            
            print(f"Processing cluster {cluster_idx+1}/{len(clusters)} at {first_seg['start']:.2f}s")
            print(f"  Text: \"{orig_text}\" -> \"{new_text}\"")

            ref_window = 10000
            ref_clip = orig_vocals[max(0, start_ms - ref_window):min(len(orig_vocals), end_ms + ref_window)]
            ref_path, rep_path = f"tmp_ref_{cluster_idx}.wav", f"tmp_rep_{cluster_idx}.wav"
            ref_clip.export(ref_path, format="wav")
            self.generate_replacement(new_text, ref_path, rep_path)
            
            replacement = AudioSegment.from_file(rep_path)
            chunks = split_on_silence(replacement, min_silence_len=150, silence_thresh=-45)
            if chunks:
                replacement = chunks[0]
                for chunk in chunks[1:]: replacement += chunk
            
            orig_segment = orig_vocals[start_ms:end_ms]
            replacement = replacement + (orig_segment.dBFS - replacement.dBFS)
            
            # Fitting Logic
            cur_dur, tar_dur = len(replacement), end_ms - start_ms
            if cur_dur < tar_dur:
                if cur_dur > tar_dur * 0.85:
                    padding = tar_dur - cur_dur
                    replacement = AudioSegment.silent(duration=padding//2) + replacement + AudioSegment.silent(duration=padding - padding//2)
                else:
                    replacement.export(f"tmp_str_{cluster_idx}.wav", format="wav")
                    y, sr = librosa.load(f"tmp_str_{cluster_idx}.wav")
                    y_s = librosa.effects.time_stretch(y, rate=cur_dur/(tar_dur*0.9), n_fft=2048)
                    sf.write(f"tmp_out_{cluster_idx}.wav", y_s, sr)
                    replacement = AudioSegment.from_file(f"tmp_out_{cluster_idx}.wav")
                    if len(replacement) < tar_dur: replacement += AudioSegment.silent(duration=tar_dur-len(replacement))
            elif cur_dur > tar_dur:
                replacement.export(f"tmp_str_{cluster_idx}.wav", format="wav")
                y, sr = librosa.load(f"tmp_str_{cluster_idx}.wav")
                y_s = librosa.effects.time_stretch(y, rate=cur_dur/tar_dur, n_fft=2048)
                sf.write(f"tmp_out_{cluster_idx}.wav", y_s, sr)
                replacement = AudioSegment.from_file(f"tmp_out_{cluster_idx}.wav")
                if len(replacement) > tar_dur: replacement = replacement[:tar_dur]

            final_vocals += orig_vocals[last_end_ms:start_ms] + replacement
            last_end_ms = end_ms
            occurrences.append({"start": first_seg["start"], "end": last_seg["end"]})
            
            for f in [ref_path, rep_path, f"tmp_str_{cluster_idx}.wav", f"tmp_out_{cluster_idx}.wav"]:
                if os.path.exists(f): os.remove(f)

        print("\nMerging all processed clusters with background audio...")
        final_vocals += orig_vocals[last_end_ms:]
        final_audio = final_vocals.overlay(background)
        final_audio.export(output_path, format="wav")
        return occurrences

    def remux_video(self, original_video_path, new_audio_path, output_video_path, new_subtitle_path=None):
        """Combines processed audio and subtitles back into the original video stream."""
        print(f"Combining video stream with new audio and subtitles...")
        if new_subtitle_path and os.path.exists(new_subtitle_path):
            cmd = ["ffmpeg", "-i", original_video_path, "-i", new_audio_path, "-i", new_subtitle_path, "-map", "0:v", "-map", "1:a", "-map", "2:s", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "srt", output_video_path, "-y", "-loglevel", "quiet"]
        else:
            cmd = ["ffmpeg", "-i", original_video_path, "-i", new_audio_path, "-map", "0:v", "-map", "1:a", "-map", "0:s?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "copy", output_video_path, "-y", "-loglevel", "quiet"]
        subprocess.run(cmd, check=True)
        return output_video_path

    def extract_change_snippets(self, video_path, occurrences, output_dir, prefix="change"):
        """Extracts short video segments around the changes for verification."""
        os.makedirs(output_dir, exist_ok=True)
        for i, occ in enumerate(occurrences):
            s = max(0, occ["start"] - 3)
            cmd = ["ffmpeg", "-ss", str(s), "-i", video_path, "-t", str((occ["end"] - occ["start"]) + 6), "-c:v", "libx264", "-crf", "23", "-c:a", "aac", "-b:a", "192k", os.path.join(output_dir, f"{prefix}_{i+1}.mp4"), "-y", "-loglevel", "quiet"]
            subprocess.run(cmd, check=True)
