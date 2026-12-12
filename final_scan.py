"""Final scan: re-transcribe the finished track, find leftover occurrences of the target and mute them.

Detection can miss a few spoken occurrences of the target. This module transcribes the whole edited
audio, looks for words (and 2-3 consecutive words joined) that match the target, locates each hit
with word-level timing, and (in "mute" mode) replaces just that span with the background stem
(music/effects kept, voice removed). The cycle repeats until no hit remains or max_passes is reached.

Everything except the Whisper/WhisperX calls is pure Python so it can be tested with stubs:
`run_final_scan` accepts `transcribe_fn` and `locate_fn` to replace the model-backed steps.
"""
import difflib
import os
import re
import unicodedata


# ---------------------------------------------------------------- target parsing

def parse_target_variants(text):
    """Splits a target text into its variants, one per line.

    Input: the target string, possibly the content of a target file with several lines.
    Blank lines and lines starting with '#' are ignored. The first remaining line is the canonical
    form; every remaining line (canonical included) is a variant. A single-line text yields itself.
    Output: (canonical, variants) where variants is a de-duplicated list in file order.
    Returns ("", []) when nothing usable is found.
    """
    variants = []
    for line in (text or "").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line not in variants:
            variants.append(line)
    return (variants[0] if variants else ""), variants


# ---------------------------------------------------------------- text matching

def _default_clean(word):
    """Fallback word normaliser (lower-case, strip surrounding punctuation). Input: str. Output: str."""
    return re.sub(r"^\W+|\W+$", "", word.lower())


def _default_phonetic(word):
    """Fallback phonetic key (accent folding and a few sound-alike merges). Input: str. Output: str."""
    w = "".join(c for c in unicodedata.normalize("NFD", word.lower()) if unicodedata.category(c) != "Mn")
    for a, b in (("ph", "f"), ("qu", "k"), ("ce", "se"), ("ci", "si"), ("c", "k"), ("z", "s"), ("v", "b"),
                 ("y", "i"), ("h", ""), ("ll", "i")):
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", w)


class Matcher:
    """Compares candidate word groups with target variants.

    Inputs: variants (list of str), threshold (0..1), clean/phonetic callables (default to local
    copies; vocal_swap passes VocalSwapAI._clean_word and VocalSwapAI._phonetic), optional
    `exclude` list of strings (e.g. the replacement) that must not be flagged.
    """

    def __init__(self, variants, threshold=0.8, clean=None, phonetic=None, exclude=None):
        """Stores the normalised variants. Inputs as in the class docstring. Output: none."""
        self.clean = clean or _default_clean
        self.phonetic = phonetic or _default_phonetic
        self.threshold = threshold
        self.targets = []  # (joined, token_count)
        for v in variants:
            toks = [self.clean(t) for t in v.split() if self.clean(t)]
            if toks:
                self.targets.append(("".join(toks), len(toks)))
        self.exclude = []
        for v in exclude or []:
            toks = [self.clean(t) for t in v.split() if self.clean(t)]
            if toks:
                self.exclude.append("".join(toks))

    def similarity(self, cand, tgt):
        """Similarity of two joined, cleaned strings. Inputs: str, str. Output: float 0..1
        (1.0 if equal, else the better of plain and phonetic difflib ratios)."""
        if not cand or not tgt:
            return 0.0
        if cand == tgt:
            return 1.0
        return max(difflib.SequenceMatcher(None, cand, tgt).ratio(),
                   difflib.SequenceMatcher(None, self.phonetic(cand), self.phonetic(tgt)).ratio())

    def score(self, cand):
        """Best similarity of a joined candidate to any target variant, or 0.0 if the candidate is
        at least as close to an excluded string (the replacement). Input: str. Output: float."""
        best = max((self.similarity(cand, t) for t, _ in self.targets), default=0.0)
        if best and any(self.similarity(cand, e) >= best for e in self.exclude):
            return 0.0
        return best

    def find(self, tokens):
        """Finds target-like spans in a token list.

        Input: list of words (str). For each variant of n tokens, groups of n-1..n+1 consecutive
        words (at least 1, at most 3 for single-word variants) are joined and scored.
        Output: non-overlapping matches [(first_index, last_index_inclusive, score)] chosen greedily
        from the best score down, those with score >= threshold only, sorted by position.
        """
        cleaned = [self.clean(t) for t in tokens]
        cands = []
        sizes = set()
        for _, n in self.targets:
            sizes.update(range(max(1, n - 1), n + 2))
        for i in range(len(cleaned)):
            for size in sorted(sizes):
                if i + size > len(cleaned):
                    break
                joined = "".join(cleaned[i:i + size])
                s = self.score(joined)
                if s >= self.threshold:
                    cands.append((s, size, i, i + size - 1))
        cands.sort(reverse=True)
        taken, out = set(), []
        for s, _, a, b in cands:
            if any(k in taken for k in range(a, b + 1)):
                continue
            taken.update(range(a, b + 1))
            out.append((a, b, s))
        return sorted(out)


def find_suspect_segments(segments, matcher):
    """Flags transcript segments that contain a target-like word group.

    Inputs: segments [{"start","end","text"}], a Matcher. Output: list of
    {"start","end","text","score","tokens":[(first,last)...]} for each flagged segment.
    """
    out = []
    for seg in segments:
        toks = seg.get("text", "").split()
        hits = matcher.find(toks)
        if hits:
            out.append({"start": float(seg["start"]), "end": float(seg["end"]), "text": seg.get("text", ""),
                        "score": max(h[2] for h in hits), "tokens": [(h[0], h[1]) for h in hits]})
    return out


def pick_word_spans(words, matcher):
    """Turns aligned words into time spans of the target.

    Inputs: words [{"word","start","end"}] (words without timing are skipped), a Matcher.
    Output: [{"start","end","score","text"}] in seconds, one per matched word group.
    """
    words = [w for w in words if w.get("start") is not None and w.get("end") is not None]
    spans = []
    for a, b, s in matcher.find([w["word"] for w in words]):
        spans.append({"start": float(words[a]["start"]), "end": float(words[b]["end"]), "score": round(s, 3),
                      "text": " ".join(w["word"] for w in words[a:b + 1])})
    return spans


# ---------------------------------------------------------------- audio fix

def mute_spans(audio, background, spans, margin_ms=60, fade_ms=40):
    """Replaces spans of `audio` with the same stretch of `background` (voice removed, music kept).

    Inputs: audio and background as pydub AudioSegments, spans [{"start","end"}] in seconds, margin
    added on both sides, and the crossfade length. The background is converted to the audio's
    rate/channels/width and padded with silence if shorter. Overlapping or close windows (< 3 fades
    apart) are merged. Each window is joined with an equal-length crossfade on both sides, so the
    total length is exactly preserved. Output: new AudioSegment, same length as `audio`.
    """
    from pydub import AudioSegment
    bg = background.set_frame_rate(audio.frame_rate).set_channels(audio.channels).set_sample_width(audio.sample_width)
    if len(bg) < len(audio):
        bg += AudioSegment.silent(duration=len(audio) - len(bg), frame_rate=audio.frame_rate).set_channels(
            audio.channels).set_sample_width(audio.sample_width)
    wins = []
    for sp in sorted(spans, key=lambda s: s["start"]):
        a = max(2 * fade_ms, int(sp["start"] * 1000) - margin_ms)
        b = min(len(audio) - 2 * fade_ms, int(sp["end"] * 1000) + margin_ms)
        if b <= a:
            continue
        if wins and a - wins[-1][1] < 3 * fade_ms:
            wins[-1][1] = max(wins[-1][1], b)
        else:
            wins.append([a, b])
    if not wins:
        return audio
    out = audio[:wins[0][0]]
    for k, (a, b) in enumerate(wins):
        out = out.append(bg[a - fade_ms:b + fade_ms], crossfade=fade_ms)
        nxt = wins[k + 1][0] if k + 1 < len(wins) else len(audio)
        out = out.append(audio[b:nxt], crossfade=fade_ms)
    assert abs(len(out) - len(audio)) <= 1, (len(out), len(audio))
    return out


# ---------------------------------------------------------------- model-backed steps

def to_16k_mono(audio):
    """Converts a pydub AudioSegment to a float32 numpy array at 16 kHz mono. Input: AudioSegment.
    Output: numpy array in [-1, 1]."""
    import numpy as np
    a = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    return np.array(a.get_array_of_samples(), dtype=np.float32) / 32768.0


class ModelSteps:
    """Whisper/WhisperX-backed steps, loaded lazily and kept behind this one class.

    Inputs: language (ISO 639-1), backend ("api" or "local"), model_name (local Whisper model),
    prompt (API decoder prompt), device ("cuda"/"cpu").
    """

    def __init__(self, language="en", backend="local", model_name="base", prompt=None, device="cpu", aligner_backend="auto"):
        """Stores settings; nothing is loaded yet. aligner_backend is passed to aligner.Aligner. Output: none."""
        self.language, self.backend, self.model_name = language, backend, model_name
        self.aligner_backend = aligner_backend
        self.prompt, self.device = prompt, device
        self._align = None

    def transcribe_full(self, audio_path, audio16k):
        """Transcribes the whole edited track.

        Inputs: path of the WAV and the same audio as a 16 kHz mono array. Uses
        whisper_api.transcribe_long for backend "api", otherwise a local WhisperX model.
        Output: list of segments [{"start","end","text"}] with absolute seconds.
        """
        if self.backend == "api":
            import whisper_api
            return whisper_api.transcribe_long(audio_path, language=self.language, prompt=self.prompt)["segments"]
        import whisperx
        import torch
        compute = "float32" if self.device == "cuda" else "int8"
        model = whisperx.load_model(self.model_name, self.device, compute_type=compute)
        try:
            res = model.transcribe(audio16k, batch_size=4, language=self.language)
        finally:
            del model
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in res["segments"]]

    def align(self, segments, audio16k):
        """Force-aligns segments against the full audio with aligner.Aligner (the single alignment hook).

        Inputs: segments [{"start","end","text"}], 16 kHz mono array. Output: list of words
        [{"word","start","end"}] with absolute seconds (words that could not be timed are dropped).
        """
        from aligner import Aligner
        if self._align is None:
            self._align = Aligner(self.language, self.device, self.aligner_backend)
        res = self._align.align(segments, audio16k)
        return [w for sg in res.get("segments", []) for w in sg.get("words", []) if "start" in w and "end" in w]

    def locate_words(self, suspect, audio16k, pad=1.0):
        """Gets word-level timing for one suspect segment.

        With the API backend a short window (segment +/- pad seconds) is re-transcribed first, which
        usually gives a cleaner reading than the long-form pass; on any failure, or with the local
        backend, the original segment text is aligned directly.
        Inputs: suspect dict (start, end, text), 16 kHz mono array. Output: list of timed words.
        """
        segs = [{"start": suspect["start"], "end": suspect["end"], "text": suspect["text"]}]
        if self.backend == "api":
            try:
                import whisper_api
                sr = 16000
                a = max(0.0, suspect["start"] - pad)
                b = min(len(audio16k) / sr, suspect["end"] + pad)
                res = whisper_api.transcribe_file_array(audio16k[int(a * sr):int(b * sr)], sr,
                                                        language=self.language, prompt=self.prompt)
                win = [{"start": a + float(x["start"]), "end": min(b, a + float(x["end"])), "text": x["text"]}
                       for x in res.get("segments", []) if x.get("text", "").strip()]
                if win:
                    segs = win
            except Exception as e:
                print(f"  - final scan: window re-transcription failed ({e}); aligning the segment text")
        return self.align(segs, audio16k)


# ---------------------------------------------------------------- driver

def run_final_scan(audio_path, background_path, output_path, target, replacement=None, mode="report",
                   threshold=0.8, max_passes=3, hide_target=False, language="en", backend="local",
                   model_name="base", prompt=None, device="cpu", clean=None, phonetic=None,
                   transcribe_fn=None, locate_fn=None, margin_ms=60, fade_ms=40, aligner_backend="auto"):
    """Scans the finished track for residual target occurrences and optionally mutes them.

    Inputs: audio_path (edited WAV), background_path (Demucs no_vocals stem), output_path (where
    the fixed WAV is written in "mute" mode; may equal audio_path), target (text, one variant per
    line), replacement (text never flagged), mode "report" or "mute", threshold (0..1), max_passes
    (fix passes), hide_target (mask the target text as *** in stdout and the report), language,
    backend ("api"/"local"), model_name, prompt, device, clean/phonetic (helper callables, usually
    VocalSwapAI._clean_word / _phonetic). transcribe_fn(audio_path, audio16k) -> segments and
    locate_fn(suspect, audio16k) -> timed words replace the Whisper steps (for tests).
    aligner_backend ("auto"/"whisperx"/"torchaudio") selects the aligner.Aligner backend.
    Flow: transcribe, flag suspect segments, locate the word span of each, (mute mode) replace the
    spans with background and repeat, up to max_passes fix passes plus one verification scan.
    Output: report dict {"mode","threshold","passes":[{"pass","hits","spans":[...]}],
    "spans_muted","remaining","unlocated"}; spans carry start/end/score (and text unless hidden).
    """
    from pydub import AudioSegment
    canonical, variants = parse_target_variants(target)
    report = {"mode": mode, "threshold": threshold, "passes": [], "spans_muted": 0, "remaining": 0,
              "unlocated": 0}
    if not variants:
        return report
    repl = [r for r in parse_target_variants(replacement)[1] if r.lower() != "silence"] if replacement else []
    matcher = Matcher(variants, threshold, clean, phonetic, exclude=repl)
    steps = None
    if transcribe_fn is None or locate_fn is None:
        steps = ModelSteps(language, backend, model_name, prompt, device, aligner_backend)
        transcribe_fn = transcribe_fn or steps.transcribe_full
        locate_fn = locate_fn or steps.locate_words
    shown = "***" if hide_target else canonical
    audio = AudioSegment.from_file(audio_path)
    background = AudioSegment.from_file(background_path) if mode == "mute" else None
    total_passes = max_passes + 1 if mode == "mute" else 1  # last one only verifies
    cur_path = audio_path
    for n in range(1, total_passes + 1):
        a16 = to_16k_mono(audio)
        segs = transcribe_fn(cur_path, a16)
        suspects = find_suspect_segments(segs, matcher)
        spans, unlocated = [], 0
        for sus in suspects:
            found = pick_word_spans(locate_fn(sus, a16), matcher)
            # keep only spans that fall in or touch the suspect segment (+ slack) to avoid duplicates
            found = [f for f in found if f["end"] >= sus["start"] - 1.0 and f["start"] <= sus["end"] + 1.0]
            if not found:
                unlocated += 1
            spans.extend(found)
        uniq = []
        for sp in sorted(spans, key=lambda s: s["start"]):
            if not uniq or sp["start"] >= uniq[-1]["end"]:
                uniq.append(sp)
        entry = {"pass": n, "hits": len(suspects), "unlocated": unlocated,
                 "spans": [{k: v for k, v in sp.items() if not (k == "text" and hide_target)} for sp in uniq]}
        report["passes"].append(entry)
        print(f"[Final scan] pass {n}: {len(suspects)} suspect segment(s) for '{shown}', "
              f"{len(uniq)} span(s) located, {unlocated} not located")
        for sp in uniq:
            print(f"  - {sp['start']:.2f}-{sp['end']:.2f}s score {sp['score']}"
                  + ("" if hide_target else f" '{sp['text']}'"))
        report["remaining"], report["unlocated"] = len(suspects), unlocated
        if mode != "mute" or not uniq or n == total_passes:
            break
        audio = mute_spans(audio, background, uniq, margin_ms, fade_ms)
        audio.export(output_path, format="wav")
        cur_path = output_path
        report["spans_muted"] += len(uniq)
        entry["muted"] = True
    if mode == "mute" and report["spans_muted"]:
        print(f"[Final scan] muted {report['spans_muted']} span(s); {report['remaining']} suspect segment(s) remain")
    return report
