import argparse
import os
import shutil
import glob
from vocal_swap import VocalSwapAI
from subs_edit import parse_target_variants, build_subtitle_output, add_to_report
import targets as tv

def main():
    """Command-line entry point: parses the options and runs the whole pipeline.

    Steps: extract the audio (for a track with more than 2 channels and --surround centre, only
    its centre channel), separate vocals, transcribe and align, generate and merge replacements,
    then remux (surround: splice the processed centre into the original multichannel PCM and
    re-encode only that track). Writes --output, change snippets and the optional --report.
    """
    parser = argparse.ArgumentParser(description="VocalSwap AI: Replace words or full sentences in a video using AI voice cloning.")
    parser.add_argument("--mode", choices=["word", "sentence"], default="word", help="Replacement mode: 'word' or 'sentence' (default: word)")
    parser.add_argument("--video", required=True, help="Path to the input video file")
    parser.add_argument("--target", help="The word (or sentence/phrase) to replace")
    parser.add_argument("--target-file", help="Read the target from this file instead of --target (keeps it out of shell history and logs). One variant per line; blank lines and '#' lines are ignored; the first line is the canonical target")
    parser.add_argument("--target-alt", help="Extra spellings/forms of the target, separated by '|' (e.g. \"variant one|variant two\"); each may be several words")
    parser.add_argument("--variant-fuzzy", type=float, default=None, metavar="THRESHOLD", help="Also accept transcript words of 4+ characters whose phonetic key is this similar (0-1, e.g. 0.85) to a variant; every fuzzy hit is logged. Default: off")
    parser.add_argument("--hide-target", action="store_true", help="Do not print the target in logs or the JSON report")
    parser.add_argument("--replacement", help="The new text to insert")
    parser.add_argument("--silence", action="store_true", help="Silence the target instead of replacing it with new text")
    parser.add_argument("--output", default="VocalSwap_Output.mkv", help="Path to the output video file")
    parser.add_argument("--model", default="base", help="Whisper model name (tiny, base, small, medium, large-v3). Default: base")
    parser.add_argument("--interactive", action="store_true", help="Generate multiple takes per replacement and choose the best one")
    parser.add_argument("--ctx", type=float, default=2.0, help="Context in seconds for review chunks (default: 2.0)")
    parser.add_argument("--takes", type=int, default=20, help="Number of takes to generate in interactive mode (default: 20)")
    parser.add_argument("--cluster", type=float, default=1.0, help="Group nearby occurrences within this many seconds (default: 1.0)")
    parser.add_argument("--sub-mode", choices=["mapping", "raw", "locate"], default="mapping", help="How to use subtitles if Whisper misses a word: 'mapping' (AI alignment), 'raw' (subtitle timestamps) or 'locate' (subtitles in another language: each cue with the target is only a time window to re-transcribe; needs --whisper-backend api). Default: mapping")
    parser.add_argument("--no-reuse", action="store_true", help="Force re-extraction and re-separation of audio and regeneration of takes (ignore caches)")
    parser.add_argument("--language", default="en", help="ISO 639-1 language of the speech being edited, used for alignment, TTS and transcription (default: en)")
    parser.add_argument("--audio-track", help="Edit only this audio track: index (0, 1, ...) or language tag (e.g. spa). Other tracks, video and subtitles are copied untouched")
    parser.add_argument("--whisper-backend", choices=["local", "api"], default="local", help="'local' runs WhisperX here; 'api' uses an OpenAI-compatible endpoint from WHISPER_API_BASE / WHISPER_API_KEY / WHISPER_API_MODEL")
    parser.add_argument("--aligner", choices=["auto", "whisperx", "torchaudio"], default="auto", help="Word-alignment backend: 'whisperx', 'torchaudio' (MMS forced aligner, no WhisperX needed) or 'auto' (WhisperX if installed, else torchaudio). Default: auto")
    parser.add_argument("--whisper-prompt", help="Optional decoder prompt for the API backend")
    parser.add_argument("--subs", help="External SRT used for the subtitle fallback (instead of the first embedded track)")
    parser.add_argument("--subs-offset", type=float, default=0.0, help="Seconds added to every cue of --subs (to match the edited track)")
    parser.add_argument("--auto-select", action="store_true", help="Pick the take whose pitch and cadence best match the original speech (non-interactive)")
    parser.add_argument("--verify-api", action="store_true", help="With --auto-select, require the Whisper API to hear the replacement in the chosen take")
    parser.add_argument("--mix", choices=["full", "splice"], default="full", help="'full' rebuilds the whole track from separated stems; 'splice' only replaces short windows around each change (rest of the track untouched)")
    parser.add_argument("--map-min-score", type=float, default=0.5, help="Minimum alignment score to accept a word placed from subtitles (default: 0.5)")
    parser.add_argument("--template-search", action="store_true", help="For subtitle hits that cannot be aligned, search the word acoustically using confirmed occurrences as templates")
    parser.add_argument("--keep-unverified", choices=["original", "silence", "best"], default="original", help="With --verify-api: when no take is understood in context, keep the original audio (default), mute the voice keeping the background (silence), or use the best take anyway")
    parser.add_argument("--detect-only", action="store_true", help="Only detect and report occurrences (no generation, no output file)")
    parser.add_argument("--final-scan", choices=["off", "report", "mute"], default="off", help="After editing, re-transcribe the finished track and look for leftover target occurrences: 'report' lists them (stdout + report), 'mute' also replaces them with the background stem, up to 3 passes (default: off)")
    parser.add_argument("--final-scan-threshold", type=float, default=0.8, help="Similarity (0-1) for a word or word group to count as a leftover target (default: 0.8)")
    parser.add_argument("--report", help="Write detections, per-take metrics and choices to this JSON file")
    parser.add_argument("--edit-subs", action="append", default=[], metavar="FILE[:LANG[:TITLE]]", help="Edit this external SRT (target -> replacement) and add it to the output as a subtitle track; repeatable")
    parser.add_argument("--edit-subs-offset", type=float, default=0.0, help="Seconds added to every cue of the --edit-subs files (default: 0)")
    parser.add_argument("--edit-embedded-subs", action="store_true", help="Edit every text-based subtitle track of the input (subrip/ass/mov_text) and replace them in the output, keeping language, title and flags; bitmap tracks are copied with a warning")
    parser.add_argument("--subs-phonetic", type=float, metavar="THRESHOLD", help="With subtitle editing, also replace single words that sound like the target (similarity 0-1, e.g. 0.85)")
    parser.add_argument("--review-dir", help="Write before/after MP3 clips and an offline index.html for every change to this folder")
    parser.add_argument("--surround", choices=["centre", "downmix"], default="centre", help="Tracks with more than 2 channels (5.1, 7.1): 'centre' edits only the dialogue channel FC and splices it back into the original multichannel audio (default); 'downmix' is the old behaviour (analyse and rebuild the track from a stereo downmix)")
    parser.add_argument("--surround-bleed", choices=["keep", "duck"], default="keep", help="Surround: 'keep' leaves FL/FR untouched (default); 'duck' attenuates FL/FR inside each changed window to mask dialogue bleeding into the fronts")
    parser.add_argument("--surround-duck-db", type=float, default=12.0, help="Surround: attenuation of FL/FR in dB with --surround-bleed duck (default: 12)")
    parser.add_argument("--carrier", choices=["off", "on", "mix"], default="off", help="Word mode: synthesise the replacement inside its own sentence and cut it out ('on'), for half of the takes ('mix'), or on its own ('off', default)")
    
    args = parser.parse_args()
    
    variants = []
    if args.target_file:
        with open(args.target_file, encoding="utf-8") as f:
            variants = tv.parse_target_text(f.read())
    variants = tv.merge_variants(variants or args.target, tv.split_alt(args.target_alt))
    args.target = variants[0] if variants else None
    if not args.target:
        print("Error: provide --target or --target-file.")
        return
    if args.variant_fuzzy is not None and not 0 < args.variant_fuzzy <= 1:
        print("Error: --variant-fuzzy must be between 0 and 1.")
        return
    target_variants = variants
    if not args.replacement and not args.silence:
        print("Error: You must provide either --replacement text or use the --silence flag.")
        return
        
    if args.silence:
        args.replacement = "silence"
    
    if os.path.abspath(args.video) == os.path.abspath(args.output):
        print("Error: Input video and output video cannot be the same file.")
        return
    
    # Use a specific temp folder per video to allow easy reuse
    video_filename = os.path.splitext(os.path.basename(args.video))[0]
    temp_dir = os.path.join("temp_data", video_filename)
    os.makedirs(temp_dir, exist_ok=True)
    
    reuse = not args.no_reuse
    
    try:
        replacer = VocalSwapAI(language=args.language, aligner=args.aligner)
        if args.hide_target:
            replacer.display_target = "<hidden>"
        track = replacer.resolve_audio_track(args.video, args.audio_track) if args.audio_track is not None else None
        
        # Surround (>2 channels): only the centre channel is analysed and edited (see surround.py)
        surround_info = None
        if args.surround == "centre":
            import surround
            surround_info = surround.probe_track(args.video, track or 0)
            if surround_info["channels"] <= 2:
                surround_info = None
            else:
                if track is None:
                    print("Surround track: only this audio track is replaced; video, other tracks and subtitles are copied")
                    track = 0
                if args.mix == "full":
                    print("Surround track: splicing the centre channel only inside the changed windows (--mix ignored)")

        # 1. Extract Audio
        print("\n[Step 1/6] Extracting audio from video...")
        native_path = None
        if surround_info:
            audio_path = os.path.join(temp_dir, f"centre_a{track}_stereo.wav")
            surround.extract_centre(args.video, track, surround_info, os.path.join(temp_dir, f"centre_a{track}.wav"),
                                    audio_path, reuse=reuse)
        else:
            audio_path = os.path.join(temp_dir, f"original_audio{'' if track is None else f'_a{track}'}.wav")
            replacer.extract_audio(args.video, audio_path, reuse=reuse, stream=track or 0)
        if args.mix == "splice" and not surround_info:
            native_path = os.path.join(temp_dir, f"native_a{track or 0}.wav")
            if not (reuse and os.path.exists(native_path)):
                import subprocess
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", args.video, "-map", f"0:a:{track or 0}",
                                "-c:a", "pcm_s16le", native_path], check=True)
        
        # 2. Separate Vocals
        print("\n[Step 2/6] Separating vocals from background music/noise...")
        v_path, b_path = replacer.separate_vocals(audio_path, temp_dir, reuse=reuse)
        
        # 3. Extract Subtitles (Fallback)
        print("\n[Step 3/6] Extracting subtitles for fallback word detection...")
        srt_path = os.path.join(temp_dir, "subtitles.srt")
        if args.subs:
            sub_file = replacer.shift_subtitles(args.subs, args.subs_offset, srt_path)
        else:
            sub_file = replacer.extract_subtitles(args.video, srt_path)
        
        if not v_path or not b_path:
            raise RuntimeError("Vocal separation failed to produce results.")
            
        # 4. Transcribe & Align
        print("\n[Step 4/6] Transcribing and aligning audio...")
        alignment = replacer.transcribe_and_align(v_path, model_name=args.model, reuse=reuse,
                                                  backend=args.whisper_backend, prompt=args.whisper_prompt)
        
        # 5. Process Audio (with take selection & background generation)
        print(f"\n[Step 5/6] Generating new voice and processing occurrences in '{args.mode}' mode...")
        final_audio_path = os.path.join(temp_dir, "final_audio.wav")
        occurrences = replacer.process_audio(
            v_path, 
            args.target, 
            args.replacement, 
            alignment, 
            b_path, 
            final_audio_path,
            mode=args.mode,
            interactive=args.interactive,
            ctx=args.ctx,
            num_takes=args.takes,
            subtitle_path=sub_file,
            cluster_threshold=args.cluster,
            sub_mode=args.sub_mode,
            map_min_score=args.map_min_score,
            template_search=args.template_search,
            detect_only=args.detect_only,
            keep_unverified=args.keep_unverified,
            cue_retranscribe=(args.whisper_backend == "api"),
            auto_select=args.auto_select,
            verify_api=args.verify_api,
            mix="full" if surround_info else args.mix,
            original_audio_path=native_path,
            report_path=args.report,
            final_scan_opts=None if args.final_scan == "off" else {
                "mode": args.final_scan, "threshold": args.final_scan_threshold,
                "backend": args.whisper_backend, "model": args.model, "prompt": args.whisper_prompt},
            variants=variants,
            variant_fuzzy=args.variant_fuzzy,
            carrier=args.carrier,
            reuse_takes=reuse
        )
        
        if args.detect_only:
            print(f"\nDetection only: {len(occurrences)} occurrences, report in {args.report}")
            return

        # 6. Remux Video and Update Subtitles
        print("\n[Step 6/6] Finalizing video: Combining new audio with original video...")
        edit_subs = bool(args.edit_subs or args.edit_embedded_subs)
        final_output = args.output
        if edit_subs:
            # Build the audio-edited video first, then rebuild its subtitle tracks into the real output
            stage_output = os.path.join(temp_dir, "stage_av" + os.path.splitext(args.output)[1])
            args.output = stage_output
        if surround_info:
            # The processed centre goes back into the original multichannel PCM, windows only
            native_raw = surround.extract_native_pcm(args.video, track, surround_info,
                                                     os.path.join(temp_dir, f"native_a{track}.s16le"), reuse=reuse)
            spliced_raw = os.path.join(temp_dir, f"final_a{track}.s16le")
            s_report = surround.splice_centre(native_raw, surround_info, final_audio_path, occurrences, spliced_raw,
                                              bleed=args.surround_bleed, duck_db=args.surround_duck_db)
            s_report["encode"] = surround.remux_replace_surround(args.video, spliced_raw, track, surround_info, args.output)
            surround.add_to_report(args.report, s_report)
            for raw in (spliced_raw, native_raw):  # several GB for a feature-length 7.1 track; cheap to redo
                os.remove(raw)
        elif track is not None:
            # Only the chosen audio track changes; embedded subtitles are copied as they are
            replacer.remux_replace_track(args.video, final_audio_path, track, args.output)
        else:
            modified_srt = None
            if sub_file:
                modified_srt_path = os.path.join(temp_dir, "modified_subtitles.srt")
                modified_srt = replacer.generate_modified_subtitles(sub_file, variants, args.replacement, modified_srt_path)
            replacer.remux_video(args.video, final_audio_path, args.output, new_subtitle_path=modified_srt)
        
        if edit_subs:
            args.output = final_output
            entries = build_subtitle_output(stage_output, args.video, final_output, target_variants, args.replacement,
                                            os.path.join(temp_dir, "subs_edit"), external=args.edit_subs,
                                            edit_embedded=args.edit_embedded_subs, external_offset=args.edit_subs_offset,
                                            phonetic_threshold=args.subs_phonetic)
            for e in entries:
                print(f"Subtitle track {e['track']}: {e['replacements']} replacement(s)")
            add_to_report(args.report, entries)

        if args.review_dir:
            from review import export_review
            index = export_review(native_path or audio_path, final_audio_path, occurrences, args.review_dir)
            print(f"Review page: {index}")

        # 7. Extract Snippets
        snippet_dir = os.path.join(os.path.dirname(args.output), "change_snippets")
        # Extract original and final comparison
        replacer.extract_change_snippets(args.video, occurrences, snippet_dir, prefix="original", audio_track=track or 0)
        replacer.extract_change_snippets(args.output, occurrences, snippet_dir, prefix="final", audio_track=track or 0)
        
        print(f"\nSuccessfully created: {args.output}")
        print(f"Snippets saved in: {snippet_dir}")
        print(f"Total replacements made: {len(occurrences)}")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"An error occurred: {e}")
        raise SystemExit(1)

if __name__ == "__main__":
    main()
