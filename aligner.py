"""Word-level forced alignment behind one small interface.

Two backends produce the same result shape that ``whisperx.align`` returns:

    {"segments": [{"text", "start", "end",
                   "words": [{"word", "start", "end", "score"}, ...]}, ...]}

Words that could not be timed carry only ``"word"`` (no ``start``/``end``/``score``), exactly
like WhisperX does, so downstream code that checks ``"start" in w`` keeps working.

* ``whisperx``: wraps ``whisperx.load_align_model`` + ``whisperx.align`` (imported lazily).
* ``torchaudio``: torchaudio's multilingual MMS forced aligner (``torchaudio.pipelines.MMS_FA``
  + ``torchaudio.functional.forced_align``, torchaudio >= 2.1). The MMS dictionary only knows
  lower-case Latin letters and the apostrophe, so text is romanised first (accents stripped,
  ``ñ`` -> ``n``, ...). Words that cannot be romanised (digits, other scripts without a
  romaniser installed) are covered by the wildcard ``*`` token and left untimed.
* ``auto``: ``whisperx`` if it can be imported, otherwise ``torchaudio``.

Only ``numpy`` is imported at module level; torch/torchaudio/whisperx load on first use.
"""
import contextlib
import os
import subprocess
import unicodedata

import numpy as np

SAMPLE_RATE = 16000

# Languages written without spaces between words: every character is treated as a word
# (the same convention WhisperX uses).
LANGUAGES_WITHOUT_SPACES = {"ja", "zh"}

# Letters that Unicode decomposition does not reduce to ASCII.
_EXTRA_FOLD = {
    "ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "ł": "l", "đ": "d", "ð": "d", "þ": "th",
    "ı": "i", "ħ": "h", "ŋ": "ng", "ñ": "n",
    "’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'",
}


def load_audio(path, sr=SAMPLE_RATE):
    """Decodes any audio/video file to a mono float32 waveform with ffmpeg.

    Same behaviour as ``whisperx.load_audio``: resampled to `sr` (16 kHz by default), values in
    [-1, 1). Args: path of the file, target sample rate. Returns: 1-D float32 numpy array.
    Raises RuntimeError if ffmpeg fails.
    """
    cmd = ["ffmpeg", "-nostdin", "-threads", "0", "-i", path, "-f", "s16le", "-ac", "1",
           "-acodec", "pcm_s16le", "-ar", str(sr), "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode(errors='ignore')}") from e
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def import_whisperx():
    """Imports WhisperX with stderr silenced (it prints non-fatal FFmpeg warnings on import).

    Returns: the ``whisperx`` module. Raises ImportError if it is not installed.
    """
    with contextlib.redirect_stderr(open(os.devnull, "w")):
        import whisperx
    return whisperx


def whisperx_available():
    """True if WhisperX can be imported in this environment (the import is attempted once)."""
    try:
        import_whisperx()
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------------
# Text normalisation and token mapping (pure Python, no torch needed)
# --------------------------------------------------------------------------------------------

_ROMANIZER = None


def _external_romanizer():
    """Returns a callable romanising non-Latin text, or None if no romaniser is installed.

    Tries the ``uroman`` package (the romaniser MMS was trained with), then ``unidecode``.
    The result is cached; returns a function str -> str.
    """
    global _ROMANIZER
    if _ROMANIZER is None:
        _ROMANIZER = False
        try:
            import uroman
            u = uroman.Uroman()
            _ROMANIZER = lambda s: str(u.romanize_string(s))
        except Exception:
            try:
                from unidecode import unidecode
                _ROMANIZER = unidecode
            except Exception:
                pass
    return _ROMANIZER or None


def romanize(text):
    """Lower-cases text and folds it to plain ASCII letters where possible.

    Steps: lower-case, fold letters NFD cannot decompose (ß, æ, ø, ...; typographic apostrophes
    become "'"), NFKD decomposition with combining marks removed (á -> a, ñ -> n, ü -> u, and
    compatibility forms such as ligatures), then, if non-ASCII letters remain (another
    script), an optional external romaniser (uroman or unidecode) if installed.
    Args: text (str). Returns: str (may still contain characters outside the MMS dictionary;
    those are dropped by `word_tokens`).
    """
    s = "".join(_EXTRA_FOLD.get(c, c) for c in text.lower())
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    if any(ord(c) > 127 and c.isalpha() for c in s):
        rom = _external_romanizer()
        if rom is not None:
            try:
                s = romanize_ascii(rom(s))
            except Exception:
                pass
    return s


def romanize_ascii(text):
    """Second pass after an external romaniser: lower-case and strip marks again.

    Args: text (str). Returns: str.
    """
    s = unicodedata.normalize("NFKD", text.lower())
    return "".join(_EXTRA_FOLD.get(c, c) for c in s if unicodedata.category(c) != "Mn")


def split_words(text, language):
    """Splits segment text into the words that will be reported.

    Whitespace split (original spelling and punctuation kept, as WhisperX reports them); for
    languages without spaces (ja, zh) every non-space character is a word.
    Args: text, ISO 639-1 language code. Returns: list of str.
    """
    if language in LANGUAGES_WITHOUT_SPACES:
        return [c for c in text if not c.isspace()]
    return text.split()


def word_tokens(word, dictionary, star="*", blank="-"):
    """Maps one word to MMS token ids.

    The word is romanised and every character found in `dictionary` (except the blank and the
    star) is kept. A word is alignable only if it keeps at least one letter, so a lone
    apostrophe does not count.
    Args: word (original spelling), dictionary {label: id}, star/blank labels.
    Returns: list of int ids (empty if the word cannot be aligned).
    """
    chars = [c for c in romanize(word) if c in dictionary and c not in (star, blank)]
    if not any(c.isalpha() for c in chars):
        return []
    return [dictionary[c] for c in chars]


def build_targets(words, dictionary, star="*", blank="-", edge_star=True):
    """Builds the flat CTC target sequence for one segment, remembering which word owns each token.

    Words with letters or digits that cannot be mapped (numbers, unknown scripts) are replaced by
    one wildcard star token so their speech does not get pulled into a neighbour; consecutive
    stars collapse into one. With edge_star, a star is also put at both ends so speech that
    falls in the crop padding (or outside an approximate segment) is absorbed. Pure-punctuation
    words add nothing. Stars are only used if `star` is in the dictionary.
    Args: list of word strings, dictionary {label: id}, star/blank labels, edge_star flag.
    Returns: (targets, owners): list of token ids, and for each token the index of its word or
    None for a star.
    """
    star_id = dictionary.get(star) if star else None
    targets, owners = [], []

    def add_star():
        """Appends one star token unless the previous token already is one."""
        if star_id is not None and (not owners or owners[-1] is not None):
            targets.append(star_id)
            owners.append(None)

    if edge_star:
        add_star()
    for wi, w in enumerate(words):
        ids = word_tokens(w, dictionary, star, blank)
        if ids:
            targets.extend(ids)
            owners.extend([wi] * len(ids))
        elif any(c.isalnum() for c in w):
            add_star()
    if edge_star:
        add_star()
    return targets, owners


# --------------------------------------------------------------------------------------------
# CTC alignment helpers
# --------------------------------------------------------------------------------------------

def min_frames(targets):
    """Minimum emission length CTC needs for a target: one frame per token plus a blank between
    identical neighbours. Args: list of ids. Returns: int."""
    return len(targets) + sum(1 for a, b in zip(targets, targets[1:]) if a == b)


def ctc_forced_align_numpy(log_probs, targets, blank=0):
    """Viterbi CTC forced alignment in numpy (reference implementation and fallback).

    Args: log_probs (T, C) array of log-probabilities, targets list of ids, blank id.
    Returns: (path, frame_scores): per-frame label ids (int array, length T) and the log-prob
    of the chosen label at each frame. Raises ValueError if T is too short for the targets.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    if not targets or T < min_frames(targets):
        raise ValueError("emission too short for the transcript")
    ext = [blank]
    for t in targets:
        ext += [t, blank]
    ext = np.array(ext)
    S = len(ext)
    skip = np.zeros(S, dtype=bool)  # may jump from s-2 to s
    for s in range(2, S):
        skip[s] = ext[s] != blank and ext[s] != ext[s - 2]
    neg = -np.inf
    dp = np.full((T, S), neg)
    bp = np.zeros((T, S), dtype=np.int64)
    dp[0, 0] = lp[0, ext[0]]
    dp[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        stay = dp[t - 1]
        step = np.concatenate(([neg], dp[t - 1, :-1]))
        jump = np.concatenate(([neg, neg], dp[t - 1, :-2]))
        jump = np.where(skip, jump, neg)
        cand = np.stack([stay, step, jump])
        k = np.argmax(cand, axis=0)
        dp[t] = cand[k, np.arange(S)] + lp[t, ext]
        bp[t] = np.arange(S) - k
    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if not np.isfinite(dp[T - 1, s]):
        raise ValueError("no valid alignment")
    states = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s = bp[t, s]
    path = ext[states]
    return path, lp[np.arange(T), path]


def merge_path(path, frame_scores, blank=0):
    """Collapses a frame-level CTC path into token spans.

    A span is a run of identical non-blank labels (CTC puts a blank between repeated tokens, so
    every run is one target token).
    Args: path (per-frame ids), frame_scores (per-frame log-probs), blank id.
    Returns: list of (token, start_frame, end_frame_exclusive, mean_probability).
    """
    path = list(int(p) for p in path)
    probs = np.exp(np.asarray(frame_scores, dtype=np.float64))
    spans, i, T = [], 0, len(path)
    while i < T:
        j = i
        while j + 1 < T and path[j + 1] == path[i]:
            j += 1
        if path[i] != blank:
            spans.append((path[i], i, j + 1, float(probs[i:j + 1].mean())))
        i = j + 1
    return spans


def spans_to_words(words, owners, spans, frame_to_sec, segment):
    """Builds the WhisperX-shaped segment from token spans.

    Args: words (original strings), owners (word index or None per target token), spans (one per
    target token, from merge_path), frame_to_sec (callable frame -> absolute seconds), segment
    (input dict with text/start/end). Word start = first token's first frame, end = last
    token's end frame, score = mean of its tokens' mean probabilities.
    Returns: {"text", "start", "end", "words"}; untimed words carry only "word". Segment
    start/end come from the first/last timed word, else the input bounds.
    """
    per_word = {}
    for (tok, a, b, p), wi in zip(spans, owners):
        if wi is None:
            continue
        per_word.setdefault(wi, []).append((a, b, p))
    out_words = []
    for wi, w in enumerate(words):
        sp = per_word.get(wi)
        if not sp:
            out_words.append({"word": w})
            continue
        out_words.append({"word": w, "start": round(frame_to_sec(sp[0][0]), 3),
                          "end": round(frame_to_sec(sp[-1][1]), 3),
                          "score": round(float(np.mean([p for _, _, p in sp])), 3)})
    timed = [w for w in out_words if "start" in w]
    return {"text": segment.get("text", ""),
            "start": timed[0]["start"] if timed else segment.get("start"),
            "end": timed[-1]["end"] if timed else segment.get("end"),
            "words": out_words}


def align_segment_with_emission(segment, log_probs, offset, seconds_per_frame, dictionary,
                                language="en", star="*", blank="-", forced_align=None):
    """Aligns one segment's text to a precomputed emission matrix.

    Args: segment dict (text, start, end), log_probs (T, C) log-probabilities for the cropped
    audio, offset (absolute seconds of frame 0), seconds_per_frame, dictionary {label: id},
    language code, star/blank labels, forced_align callable (log_probs, targets, blank) ->
    (path, frame_scores); defaults to the numpy implementation.
    Returns: WhisperX-shaped segment dict. If the text has nothing alignable or the alignment
    fails, every word is returned untimed with the input segment bounds.
    """
    forced_align = forced_align or ctc_forced_align_numpy
    words = split_words(segment.get("text", ""), language)
    targets, owners = build_targets(words, dictionary, star, blank)
    blank_id = dictionary[blank]
    untimed = {"text": segment.get("text", ""), "start": segment.get("start"),
               "end": segment.get("end"), "words": [{"word": w} for w in words]}
    if all(o is None for o in owners):
        return untimed
    if np.asarray(log_probs).shape[0] < min_frames(targets) and star in dictionary:
        # Too little audio for the edge stars: try once more without them.
        targets, owners = build_targets(words, dictionary, star, blank, edge_star=False)
    try:
        path, scores = forced_align(log_probs, targets, blank_id)
    except Exception:
        return untimed
    spans = merge_path(path, scores, blank_id)
    if len(spans) != len(targets):
        return untimed
    return spans_to_words(words, owners, spans, lambda f: offset + f * seconds_per_frame, segment)


def _torch_forced_align(log_probs, targets, blank):
    """forced_align through torchaudio (falls back to numpy if the function is unavailable).

    Args: log_probs (T, C) torch tensor or numpy array on CPU, targets list of ids, blank id.
    Returns: (path, frame_scores) as numpy arrays.
    """
    import torch
    try:
        from torchaudio.functional import forced_align
    except ImportError:
        return ctc_forced_align_numpy(np.asarray(log_probs), targets, blank)
    em = torch.as_tensor(log_probs, dtype=torch.float32).unsqueeze(0)
    tg = torch.tensor([targets], dtype=torch.int32)
    path, scores = forced_align(em, tg, blank=blank)
    return path[0].numpy(), scores[0].numpy()


# --------------------------------------------------------------------------------------------
# Aligner
# --------------------------------------------------------------------------------------------

class Aligner:
    """Word-level aligner with a WhisperX-compatible output, for one language.

    Usage: ``Aligner("es", "cuda", "auto").align(segments, audio)`` where segments are dicts with
    text/start/end (seconds) and audio is a 16 kHz mono float32 array (see `load_audio`).
    The model is loaded by `load()` or on first `align()`, and can be dropped with `release()` (it reloads lazily).
    """

    BACKENDS = ("auto", "whisperx", "torchaudio")

    def __init__(self, language="en", device="cpu", backend="auto", pad=0.25):
        """Args: ISO 639-1 language, torch device string, backend ("auto", "whisperx",
        "torchaudio"), pad = seconds of audio added on each side of a segment before aligning
        (torchaudio backend; the wildcard star tokens absorb whatever speech it adds).
        Raises ValueError for an unknown backend.
        """
        if backend not in self.BACKENDS:
            raise ValueError(f"Unknown aligner backend '{backend}' (choose from {self.BACKENDS})")
        self.language = language
        self.device = device
        self.requested = backend
        self.pad = pad
        if backend == "auto":
            backend = "whisperx" if whisperx_available() else "torchaudio"
        self.backend = backend
        self._model = None
        self._meta = None

    def load(self):
        """Loads the backend's model if not loaded yet.

        With backend "auto" resolved to WhisperX, a language WhisperX has no default alignment
        model for falls back to torchaudio MMS. Returns: None.
        """
        if self._model is not None:
            return
        if self.backend == "whisperx":
            wx = import_whisperx()
            try:
                self._model, self._meta = wx.load_align_model(language_code=self.language, device=self.device)
                return
            except Exception as e:
                if self.requested != "auto":
                    raise
                print(f"  - WhisperX has no alignment model for '{self.language}' ({e}); using torchaudio MMS")
                self.backend = "torchaudio"
        import torchaudio
        bundle = torchaudio.pipelines.MMS_FA
        self._model = bundle.get_model(with_star=True).to(self.device)
        self._model.eval()
        self._meta = {"dictionary": bundle.get_dict(star="*"), "sample_rate": bundle.sample_rate}

    def release(self):
        """Frees the loaded model (and the CUDA cache) so other models get the memory."""
        self._model, self._meta = None, None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def align(self, segments, audio):
        """Aligns transcript segments to audio and returns word timings.

        Args: segments (list of {"text", "start", "end"} in absolute seconds), audio (16 kHz mono
        float32 numpy array of the whole track). Returns: {"segments": [...]} in the WhisperX
        shape (see module docstring). The WhisperX backend may raise on a failed alignment
        exactly as before; the torchaudio backend returns untimed words instead.
        """
        self.load()
        if self.backend == "whisperx":
            wx = import_whisperx()
            return wx.align(segments, self._model, self._meta, audio, self.device,
                            return_char_alignments=False)
        return {"segments": [self._align_one_mms(seg, audio) for seg in segments]}

    def _align_one_mms(self, seg, audio):
        """Aligns one segment with MMS: crops the audio (+pad), computes the emission once and
        forced-aligns the romanised text. Returns: WhisperX-shaped segment dict."""
        import torch
        sr = self._meta["sample_rate"]
        dur = len(audio) / sr
        a = max(0.0, float(seg.get("start", 0.0)) - self.pad)
        b = min(dur, float(seg.get("end", dur)) + self.pad)
        crop = np.asarray(audio[int(a * sr):int(b * sr)], dtype=np.float32)
        words = split_words(seg.get("text", ""), self.language)
        if len(crop) < sr // 10:  # under 0.1 s: nothing to align
            return {"text": seg.get("text", ""), "start": seg.get("start"), "end": seg.get("end"),
                    "words": [{"word": w} for w in words]}
        with torch.inference_mode():
            wave = torch.from_numpy(crop).unsqueeze(0).to(self.device)
            emission, _ = self._model(wave)
        log_probs = emission[0].float().cpu()
        spf = len(crop) / log_probs.shape[0] / sr
        return align_segment_with_emission(seg, log_probs.numpy(), a, spf, self._meta["dictionary"],
                                           self.language, forced_align=_torch_forced_align)
