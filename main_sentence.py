import argparse
import os
import shutil
import glob
from sentence_replacer import SentenceReplacer

def main():
    parser = argparse.ArgumentParser(description="VocalSwap AI: Replace full sentences containing a target word using AI.")
    parser.add_argument("--video", required=True, help="Path to the input video file")
    parser.add_argument("--target", required=True, help="The word to find the sentence")
    parser.add_argument("--replacement", required=True, help="The new word to insert into the sentence")
    parser.add_argument("--output", default="VocalSwap_Sentence_Output.mkv", help="Path to the output video file")
    parser.add_argument("--model", default="base", help="Whisper model name (tiny, base, small, medium, large-v3). Default: base")
    parser.add_argument("--cluster", type=float, default=1.0, help="Cluster nearby sentences within this many seconds (default: 1.0)")
    parser.add_argument("--no-reuse", action="store_true", help="Force re-extraction and re-separation of audio")
    
    args = parser.parse_args()
    
    if os.path.abspath(args.video) == os.path.abspath(args.output):
        print("Error: Input video and output video cannot be the same file.")
        return
    
    temp_dir = "temp_sentence_processing"
    os.makedirs(temp_dir, exist_ok=True)
    
    reuse = not args.no_reuse
    
    try:
        replacer = SentenceReplacer()
        
        # 1. Extract Audio
        print("\n[Step 1/6] Extracting audio from video...")
        audio_path = os.path.join(temp_dir, "original_audio.wav")
        replacer.extract_audio(args.video, audio_path)
        
        # 2. Separate Vocals
        print("\n[Step 2/6] Separating vocals from background music/noise...")
        vocals_path, background_path = replacer.separate_vocals(audio_path, temp_dir, reuse=reuse)
        
        # 2.5 Extract Subtitles
        print("\n[Step 3/6] Extracting subtitles to find the target sentences...")
        srt_path = os.path.join(temp_dir, "subtitles.srt")
        sub_file = replacer.extract_subtitles(args.video, srt_path)
        
        if not vocals_path or not background_path:
            raise RuntimeError("Vocal separation failed to produce results.")

        print(f"Vocals isolated: {vocals_path}")
        print(f"Background isolated: {background_path}")
        
        # 3. Transcribe & Align
        print("\n[Step 4/6] Transcribing and aligning audio with WhisperX...")
        alignment = replacer.transcribe_and_align(vocals_path, model_name=args.model, reuse=reuse)
        
        # 4. Process Audio (Replace Sentence)
        print("\n[Step 5/6] Generating new voice and processing sentence clusters...")
        final_audio_path = os.path.join(temp_dir, "final_audio.wav")
        occurrences = replacer.process_audio(
            vocals_path, 
            args.target, 
            args.replacement, 
            alignment, 
            background_path, 
            final_audio_path, 
            subtitle_path=sub_file,
            cluster_threshold=args.cluster
        )
        
        # 5. Remux Video
        print("\n[Step 6/6] Finalizing video: Combining new audio with original video...")
        modified_srt = None
        if sub_file:
            # We use Step 1's temp_dir
            modified_srt_path = os.path.join(temp_dir, "modified_subtitles.srt")
            modified_srt = replacer.generate_modified_subtitles(sub_file, args.target, args.replacement, modified_srt_path)
            
        replacer.remux_video(args.video, final_audio_path, args.output, new_subtitle_path=modified_srt)
        
        # 6. Extract Change Snippets
        snippet_dir = os.path.join(os.path.dirname(args.output), "sentence_change_snippets")
        # Original clips
        replacer.extract_change_snippets(args.video, occurrences, snippet_dir, prefix="original")
        # Modified clips
        replacer.extract_change_snippets(args.output, occurrences, snippet_dir, prefix="modified")
        
        print(f"\nSuccessfully created: {args.output}")
        print(f"Snippets saved in: {snippet_dir}")
        print(f"Total sentences modified: {len(occurrences)}")
        
    finally:
        # Keep temp for debugging if needed, or uncomment below
        # shutil.rmtree(temp_dir)
        pass

if __name__ == "__main__":
    main()
