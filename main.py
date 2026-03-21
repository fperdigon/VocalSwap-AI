import argparse
import os
import shutil
import glob
from word_replacer import WordReplacer

def main():
    parser = argparse.ArgumentParser(description="VocalSwap AI: Replace words in a video using AI voice cloning.")
    parser.add_argument("--video", required=True, help="Path to the input video file")
    parser.add_argument("--target", required=True, help="The word to replace")
    parser.add_argument("--replacement", required=True, help="The new word to insert")
    parser.add_argument("--output", default="VocalSwap_Output.mkv", help="Path to the output video file")
    parser.add_argument("--model", default="base", help="Whisper model name (tiny, base, small, medium, large-v3). Default: base")
    parser.add_argument("--interactive", action="store_true", help="Generate multiple takes per word and choose the best one")
    parser.add_argument("--ctx", type=float, default=2.0, help="Context in seconds for review chunks (default: 2.0)")
    parser.add_argument("--takes", type=int, default=20, help="Number of takes to generate in interactive mode (default: 20)")
    parser.add_argument("--cluster", type=float, default=1.0, help="Cluster nearby occurrences within this many seconds (default: 1.0)")
    parser.add_argument("--no-reuse", action="store_true", help="Force re-extraction and re-separation of audio")
    
    args = parser.parse_args()
    
    if os.path.abspath(args.video) == os.path.abspath(args.output):
        print("Error: Input video and output video cannot be the same file.")
        return
    
    # Use a specific temp folder per video to allow easy reuse
    video_filename = os.path.splitext(os.path.basename(args.video))[0]
    temp_dir = os.path.join("temp_data", video_filename)
    os.makedirs(temp_dir, exist_ok=True)
    
    reuse = not args.no_reuse
    
    try:
        replacer = WordReplacer()
        
        # 1. Extract Audio (Reusable)
        print("\n[Step 1/6] Extracting audio from video...")
        audio_path = os.path.join(temp_dir, "original_audio.wav")
        replacer.extract_audio(args.video, audio_path, reuse=reuse)
        
        # 2. Separate Vocals (Reusable & High Quality)
        print("\n[Step 2/6] Separating vocals from background music/noise...")
        v_path, b_path = replacer.separate_vocals(audio_path, temp_dir, reuse=reuse)
        
        # 2.5 Extract Subtitles (Fallback)
        print("\n[Step 3/6] Extracting subtitles for fallback word detection...")
        srt_path = os.path.join(temp_dir, "subtitles.srt")
        sub_file = replacer.extract_subtitles(args.video, srt_path)
        
        # 3. Transcribe & Align
        print("\n[Step 4/6] Transcribing and aligning audio with WhisperX...")
        alignment = replacer.transcribe_and_align(v_path, model_name=args.model, reuse=reuse)
        
        # 4. Process Audio (with take selection & background generation)
        print("\n[Step 5/6] Generating new voice and processing occurrences...")
        final_audio_path = os.path.join(temp_dir, "final_audio.wav")
        occurrences = replacer.process_audio(
            v_path, 
            args.target, 
            args.replacement, 
            alignment, 
            b_path, 
            final_audio_path,
            interactive=args.interactive,
            ctx=args.ctx,
            num_takes=args.takes,
            subtitle_path=sub_file,
            cluster_threshold=args.cluster
        )
        
        # 5. Remux Video
        print("\n[Step 6/6] Finalizing video: Combining new audio with original video...")
        modified_srt = None
        if sub_file:
            modified_srt_path = os.path.join(temp_dir, "modified_subtitles.srt")
            modified_srt = replacer.generate_modified_subtitles(sub_file, args.target, args.replacement, modified_srt_path)
            
        replacer.remux_video(args.video, final_audio_path, args.output, new_subtitle_path=modified_srt)
        
        # 6. Snippets
        snippet_dir = os.path.join(os.path.dirname(args.output), "change_snippets")
        replacer.extract_change_snippets(args.output, occurrences, snippet_dir, prefix="final")
        
        print(f"\nSuccessfully created: {args.output}")
        if args.interactive:
            print(f"Takes generated during process can be reviewed in 'review_takes/' folder.")
        
    finally:
        # We don't delete temp_dir anymore to allow reuse
        pass

if __name__ == "__main__":
    main()
