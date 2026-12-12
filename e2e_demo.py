import os
import random
import subprocess
import glob
import shutil
from moviepy import VideoFileClip
from vocal_swap import VocalSwapAI

"""
VocalSwap AI: Automated Testing Script.
This script picks random segments from a video, identifies words, 
and replaces them with a test word to verify the AI pipeline works correctly.
It follows the same 6-step logic as main.py for consistency.
"""

def get_video_duration(video_path):
    """Returns the duration of a video file in seconds."""
    clip = VideoFileClip(video_path)
    duration = clip.duration
    clip.close()
    return duration

def main():
    # Generic path - user should change this to a local video file
    video_path = "input_video.mkv"
    
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found. Please place a video file named '{video_path}' in the root directory or update e2e_demo.py.")
        return

    output_dir = "test_samples"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    duration = get_video_duration(video_path)
    print(f"Video duration: {duration:.2f}s")
    
    replacer = VocalSwapAI()
    replacement_word = "TEST" # Generic test word
    
    processed_count = 0
    # Test on 5 random segments
    while processed_count < 5:
        print(f"\n\n{'='*80}")
        print(f" TESTING RANDOM SEGMENT {processed_count + 1}/5 ")
        print(f"{'='*80}")
        
        # Pick a random starting point (avoiding very start/end)
        start_time = random.uniform(min(60, duration/2), max(60, duration - 60))
        
        temp_dir = f"temp_test_{processed_count + 1}"
        os.makedirs(temp_dir, exist_ok=True)
        
        try:
            # --- 0. PREPARE TEST CLIP ---
            print("\n[Step 0/6] Cutting 30-second test segment...")
            tmp_seg = os.path.join(temp_dir, "tmp_seg.mp4")
            cmd = [
                "ffmpeg", "-ss", str(start_time), "-i", video_path, "-t", "30",
                "-c:v", "libx264", "-crf", "23", "-c:a", "aac", "-b:a", "192k",
                tmp_seg, "-y", "-loglevel", "quiet"
            ]
            subprocess.run(cmd, check=True)
            
            # --- 1. EXTRACTION ---
            print("\n[Step 1/6] Extracting audio from segment...")
            audio_path = os.path.join(temp_dir, "audio.wav")
            replacer.extract_audio(tmp_seg, audio_path)
            
            # --- 2. SEPARATION ---
            print("\n[Step 2/6] Separating vocals from background...")
            v_path, b_path = replacer.separate_vocals(audio_path, temp_dir)
            
            # --- 3. SUBTITLES ---
            print("\n[Step 3/6] Extracting subtitles from segment (if any)...")
            srt_path = os.path.join(temp_dir, "subtitles.srt")
            sub_file = replacer.extract_subtitles(tmp_seg, srt_path)

            # --- 4. TRANSCRIPTION ---
            print("\n[Step 4/6] Transcribing and selecting a random word...")
            alignment = replacer.transcribe_and_align(v_path, model_name="base")
            
            candidate_words = []
            for segment in alignment["segments"]:
                for word_info in segment["words"]:
                    if "word" in word_info and "start" in word_info:
                        word_text = word_info["word"].strip(".,!?\" ")
                        if len(word_text) >= 3: # Only pick substantial words
                            candidate_words.append(word_info)
            
            if not candidate_words:
                print("No suitable words found in this segment. Skipping...")
                shutil.rmtree(temp_dir)
                continue
            
            # Select target word randomly
            target_info = random.choice(candidate_words)
            target_word = target_info["word"].strip(".,!?\" ")
            target_start = target_info["start"]
            print(f"  Selected target word: '{target_word}' found at {target_start:.2f}s")
            
            # --- 5. GENERATION ---
            print("\n[Step 5/6] Generating AI voice replacement...")
            processed_audio = os.path.join(temp_dir, "processed.wav")
            # We run in non-interactive mode for automated testing
            occurrences = replacer.process_audio(
                v_path, target_word, replacement_word, alignment, b_path, processed_audio,
                mode="word", interactive=False, subtitle_path=sub_file
            )
            
            # --- 6. REMUXING & SUBTITLE REPLACEMENT ---
            print("\n[Step 6/6] Finalizing test video and subtitles...")
            # Prepare names
            clean_word = "".join(x for x in target_word if x.isalnum())
            ts_str = f"{target_start:.2f}".replace(".", "-")
            orig_name = f"seg_{processed_count+1}_orig_{clean_word}_{ts_str}.mp4"
            mod_name = f"seg_{processed_count+1}_modified_{replacement_word}_{ts_str}.mp4"
            
            orig_final_path = os.path.join(output_dir, orig_name)
            mod_final_path = os.path.join(output_dir, mod_name)
            
            # Move the original cut segment to output dir
            shutil.move(tmp_seg, orig_final_path)
            
            # Generate modified subtitles for the test segment
            modified_srt = None
            if sub_file:
                modified_srt_path = os.path.join(temp_dir, "modified_subtitles.srt")
                modified_srt = replacer.generate_modified_subtitles(sub_file, target_word, replacement_word, modified_srt_path)

            # Final remux
            replacer.remux_video(orig_final_path, processed_audio, mod_final_path, new_subtitle_path=modified_srt)
            
            # Extract comparison snippets
            snippet_dir = os.path.join(output_dir, f"seg_{processed_count+1}_snippets")
            replacer.extract_change_snippets(orig_final_path, occurrences, snippet_dir, prefix="original")
            replacer.extract_change_snippets(mod_final_path, occurrences, snippet_dir, prefix="modified")
            
            print(f"\nTEST SUCCESS: Result saved as {mod_name}")
            processed_count += 1
            
        except Exception as e:
            print(f"\nTEST FAILED: {e}")
        finally:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    print(f"\n{'='*80}")
    print(f" ALL TESTS COMPLETED. CHECK THE '{output_dir}/' FOLDER. ")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()
