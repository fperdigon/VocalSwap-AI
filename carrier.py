"""Carrier-phrase generation: synthesise the replacement inside its own sentence.

A voice-cloning model renders a word spoken in isolation with flat, unnatural prosody and no
coarticulation. Here the replacement is synthesised inside a short "carrier" sentence built from
the words around the occurrence (with the target replaced), then the replacement is located in
the synthesised audio by forced alignment and cut out, with cut points snapped to quiet frames.

Workflow, per take:
  1. build_carrier(...)       once per occurrence: carrier text + where the replacement sits in it
  2. render_take(...)         synthesise the carrier, align it, cut the replacement out;
                              falls back to plain generation of the replacement if anything fails

The aligner is pluggable (set_aligner) so another implementation can be plugged in; by default it uses aligner.Aligner.
Heavy libraries (whisperx, librosa, soundfile, pydub) are imported lazily, only when audio is
actually processed, so the text logic can be used and tested without them.
"""
import contextlib
import os
import re

import numpy as np

# Sentence-final punctuation (Latin, Spanish/CJK full-width variants, ellipsis).
_SENTENCE_END = re.compile(r"[.!?…。！？]+[\"'”’)\]]*$")
CARRIER_MODES = ("off", "on", "mix")


def clean_word(word):
    """Lower-cases a word and strips punctuation on both sides.

    Input: one token as transcribed (may carry punctuation). Output: the bare lower-case word.
    """
    return re.sub(r"^\W+|\W+$", "", word.lower())


def _edge_punct(word):
    """Splits the leading and trailing punctuation off a token.

    Input: one token. Output: (leading punctuation, trailing punctuation), each possibly "".
    """
    lead = re.match(r"^\W*", word).group(0)
    trail = re.search(r"\W*$", word).group(0)
    return (lead, trail) if lead != word else ("", trail)


def _cased_like(sample, text):
    """Returns text cased like `sample` (ALL CAPS, Capitalised or lower).

    Inputs: the original matched text and the text to case. Output: the re-cased text.
    """
    bare = re.sub(r"\W", "", sample)
    if bare.isupper() and len(bare) > 1:
        return text.upper()
    if bare[:1].isupper():
        return text[:1].upper() + text[1:]
    return text


def replace_phrase_in_tokens(tokens, target, replacement):
    """Replaces every occurrence of a (multi-word) target phrase in a token list.

    Matching ignores case and edge punctuation; the replacement takes the casing of the first
    matched token and keeps the leading/trailing punctuation of the matched span.
    Inputs: list of tokens (str), target phrase, replacement phrase.
    Output: new list of tokens (the replacement may have a different word count).
    """
    tgt = [clean_word(t) for t in target.split() if clean_word(t)]
    if not tgt:
        return list(tokens)
    out, k = [], 0
    while k < len(tokens):
        if [clean_word(t) for t in tokens[k:k + len(tgt)]] == tgt:
            lead, _ = _edge_punct(tokens[k])
            _, trail = _edge_punct(tokens[k + len(tgt) - 1])
            rep = _cased_like(tokens[k], replacement).split()
            if rep:
                rep[0], rep[-1] = lead + rep[0], rep[-1] + trail
            out.extend(rep)
            k += len(tgt)
        else:
            out.append(tokens[k])
            k += 1
    return out


def _word_sides(words, start, end):
    """Labels each word of a segment as before, inside or after the occurrence span.

    Timed words are labelled by their midpoint relative to [start, end]. Words without
    timestamps (the aligner skips e.g. numbers) inherit the label of the previous timed word,
    or of the next timed word when the previous one is inside the span.
    Inputs: list of WhisperX word dicts, span start/end in seconds.
    Output: list of "before" / "inside" / "after", one per word.
    """
    timed = [("start" in w and "end" in w) for w in words]
    sides = [None] * len(words)
    for k, w in enumerate(words):
        if timed[k]:
            mid = (w["start"] + w["end"]) / 2.0
            sides[k] = "before" if mid < start else ("after" if mid > end else "inside")
    for k in range(len(words)):
        if sides[k] is not None:
            continue
        prev = next((sides[p] for p in range(k - 1, -1, -1) if timed[p]), "before")
        if prev != "inside":
            sides[k] = prev
        else:
            sides[k] = next((sides[n] for n in range(k + 1, len(words)) if timed[n]), "after")
    return sides


def build_carrier(alignment_result, start, end, gen_text, target, replacement, max_words=12):
    """Builds the carrier sentence for one occurrence.

    The transcript segment covering [start, end] is split into the words before the span, the
    words inside it and the words after it. The inside words are replaced by gen_text (the text
    the occurrence must say, already containing the replacement); other occurrences of the
    target in the context are replaced too. Context is cut at sentence boundaries and trimmed
    to at most max_words words in total, keeping the words nearest to the span (alternating
    before/after).
    Inputs: WhisperX alignment result (dict with "segments" -> "words"), occurrence start/end
    in seconds, gen_text, target and replacement phrases, maximum carrier length in words.
    Output: dict {"text", "rep_text", "rep_start", "rep_len", "n_words"} where rep_start/rep_len
    are word indices of the replacement inside text.split(); or None when there is no usable
    context (caller then generates the replacement on its own).
    """
    rep_tokens = gen_text.split()
    if not rep_tokens:
        return None
    segs = [s for s in alignment_result.get("segments", []) if "start" in s and "end" in s and s.get("words")]
    hit = [s for s in segs if s["start"] - 0.3 <= start and s["end"] + 0.3 >= end]
    if not hit:
        return None
    words = hit[0]["words"]
    sides = _word_sides(words, start, end)
    tok = lambda side: [w.get("word", "").strip() for w, sd in zip(words, sides) if sd == side and w.get("word", "").strip()]
    before, inside, after = tok("before"), tok("inside"), tok("after")

    # Keep the punctuation that framed the replaced span (e.g. "Rex," -> "Max,").
    if inside:
        lead, _ = _edge_punct(inside[0])
        _, trail = _edge_punct(inside[-1])
        if lead and rep_tokens[0][:1].isalnum():
            rep_tokens[0] = lead + rep_tokens[0]
        if trail and rep_tokens[-1][-1:].isalnum():
            rep_tokens[-1] = rep_tokens[-1] + trail

    # Stay inside the occurrence's sentence.
    cut = max([k for k, t in enumerate(before) if _SENTENCE_END.search(t)], default=-1)
    before = before[cut + 1:]
    if _SENTENCE_END.search(rep_tokens[-1]):
        after = []
    else:
        stop = next((k for k, t in enumerate(after) if _SENTENCE_END.search(t)), len(after) - 1)
        after = after[:stop + 1]

    # Trim to the word budget, nearest words first.
    budget = max(0, max_words - len(rep_tokens))
    nb = na = 0
    while nb + na < budget and (nb < len(before) or na < len(after)):
        if nb < len(before) and (nb <= na or na >= len(after)):
            nb += 1
        elif na < len(after):
            na += 1
    before = before[len(before) - nb:] if nb else []
    after = after[:na]
    if not before and not after:
        return None

    before = replace_phrase_in_tokens(before, target, replacement)
    after = replace_phrase_in_tokens(after, target, replacement)
    tokens = before + rep_tokens + after
    return {"text": " ".join(tokens), "rep_text": " ".join(rep_tokens), "rep_start": len(before),
            "rep_len": len(rep_tokens), "n_words": len(tokens)}


def uses_carrier(mode, take_index):
    """Decides whether one take is generated through the carrier.

    Inputs: carrier mode ("off", "on", "mix") and the 0-based take index.
    Output: True for every take with "on", for even takes with "mix", never with "off".
    """
    if mode == "on":
        return True
    if mode == "mix":
        return take_index % 2 == 0
    return False


# --- Forced alignment (pluggable) -------------------------------------------------------------

_ALIGN_MODELS = {}
_BACKEND = "auto"


def set_backend(backend):
    """Chooses the aligner.Aligner backend ("auto", "whisperx" or "torchaudio") for carriers.

    Input: backend name. Output: none; cached models of another backend are released.
    """
    global _BACKEND
    if backend != _BACKEND:
        release_aligner()
        _BACKEND = backend


def default_aligner(y16, text, language, device):
    """Default aligner: forced alignment of a known text to a 16 kHz mono clip via aligner.Aligner.

    Inputs: float32 mono array at 16 kHz, the text spoken in it, ISO 639-1 language, device.
    Output: list of word dicts ({"word", "start", "end", "score"}, start/end in seconds; words
    the aligner could not place have no "start"). One Aligner is cached per language/device.
    """
    from aligner import Aligner
    k = (language, device, _BACKEND)
    if k not in _ALIGN_MODELS:
        _ALIGN_MODELS[k] = Aligner(language, device, _BACKEND)
    seg = [{"text": text, "start": 0.0, "end": len(y16) / 16000.0}]
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        res = _ALIGN_MODELS[k].align(seg, y16)
    return [w for s in res.get("segments", []) for w in s.get("words", [])]


_aligner = default_aligner


def set_aligner(fn):
    """Replaces the aligner used to locate the replacement in synthesised carriers.

    Input: callable fn(y16, text, language, device) -> list of word dicts as default_aligner
    returns. Output: the previous aligner (so it can be restored).
    """
    global _aligner
    prev, _aligner = _aligner, fn
    return prev


def release_aligner():
    """Releases cached alignment models (frees GPU memory). No inputs, no output."""
    for a in _ALIGN_MODELS.values():
        try:
            a.release()
        except Exception:
            pass
    _ALIGN_MODELS.clear()


# --- Cutting ----------------------------------------------------------------------------------

def locate_span(words, carrier):
    """Finds the replacement's time span in aligned carrier words.

    Inputs: aligned word dicts for the whole carrier, the carrier dict from build_carrier.
    Output: (start_s, end_s, prev_end_s or None, next_start_s or None) where prev_end/next_start
    are the edges of the neighbouring context words; None if the word count does not match the
    carrier (e.g. languages written without spaces) or the span has no usable timestamps.
    """
    if len(words) != carrier["n_words"]:
        return None
    a, b = carrier["rep_start"], carrier["rep_start"] + carrier["rep_len"] - 1
    s, e = words[a].get("start"), words[b].get("end")
    if s is None or e is None or e - s < 0.05:
        return None
    prev_end = next((words[k]["end"] for k in range(a - 1, -1, -1) if "end" in words[k]), None)
    next_start = next((words[k]["start"] for k in range(b + 1, len(words)) if "start" in words[k]), None)
    return float(s), float(e), prev_end, next_start


def quietest_point(y, sr, lo_s, hi_s, prefer_s, frame_ms=10):
    """Finds the quietest 10 ms frame inside a window, to place a cut where it clips nothing.

    Frame energies are compared in whole dB; ties go to the frame nearest prefer_s.
    Inputs: mono float array, sample rate, window [lo_s, hi_s] and preferred time in seconds.
    Output: the cut position as a sample index (centre of the chosen frame).
    """
    n = max(1, int(sr * frame_ms / 1000))
    lo, hi = max(0, int(lo_s * sr)), min(len(y), int(hi_s * sr))
    if hi - lo < n:
        return int(min(max(prefer_s * sr, 0), len(y)))
    best = None
    for f in range(lo, hi - n + 1, n):
        db = round(10 * np.log10(np.mean(y[f:f + n] ** 2) + 1e-12))
        key = (db, abs(f + n // 2 - prefer_s * sr))
        if best is None or key < best[0]:
            best = (key, f + n // 2)
    return best[1]


def cut_replacement(y, sr, span, pad_ms=40, snap_ms=50, fade_ms=5):
    """Cuts the replacement out of the synthesised carrier.

    Each edge is padded by pad_ms, then moved to the quietest 10 ms frame within +/- snap_ms
    (never past the word itself, never into the neighbouring word's aligned time), so word-edge
    consonants are not clipped. Short linear fades remove clicks.
    Inputs: mono float array, sample rate, span from locate_span, padding/snap/fade in ms.
    Output: float32 mono array with the replacement.
    """
    s, e, prev_end, next_start = span
    pad, snap, dur = pad_ms / 1000.0, snap_ms / 1000.0, len(y) / sr
    lo = max(0.0, s - pad - snap, prev_end if prev_end is not None and prev_end < s else 0.0)
    a = quietest_point(y, sr, lo, max(lo, min(s, s - pad + snap)), s - pad)
    hi = min(dur, e + pad + snap, next_start if next_start is not None and next_start > e else dur)
    b = quietest_point(y, sr, min(hi, max(e, e + pad - snap)), hi, e + pad)
    piece = np.array(y[a:max(b, a + 1)], dtype=np.float32)
    nf = min(int(sr * fade_ms / 1000), len(piece) // 2)
    if nf > 0:
        ramp = np.linspace(0.0, 1.0, nf, dtype=np.float32)
        piece[:nf] *= ramp
        piece[-nf:] *= ramp[::-1]
    return piece


def extract_replacement(wav_path, carrier, language, device):
    """Locates and cuts the replacement out of a synthesised carrier file.

    Inputs: path of the synthesised carrier WAV, carrier dict, language, device.
    Output: (mono float32 array, sample rate), or None if the alignment failed.
    """
    import librosa
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    try:
        words = _aligner(y16, carrier["text"], language, device)
    except Exception as e:
        print(f"  [Carrier] alignment error: {e}")
        return None
    span = locate_span(words, carrier)
    if span is None:
        return None
    return cut_replacement(y, sr, span), sr


def render_take(tts, text, carrier, use_carrier, speaker_wav, language, device, speed, temperature, path):
    """Synthesises one take, through the carrier sentence when asked and possible.

    Inputs: loaded XTTS (TTS.api.TTS) model, plain text to say, carrier dict or None, whether
    this take should use the carrier, speaker reference WAV, language, device, XTTS speed and
    temperature, and a scratch WAV path (overwritten).
    Output: (pydub AudioSegment, source) where source is "carrier", "plain" or
    "plain (carrier fallback)" when the carrier could not be aligned.
    """
    from pydub import AudioSegment
    source = "plain"
    if use_carrier and carrier:
        try:
            tts.tts_to_file(text=carrier["text"], speaker_wav=speaker_wav, language=language, file_path=path,
                            speed=speed, temperature=temperature)
            cut = extract_replacement(path, carrier, language, device)
        except Exception as e:
            print(f"  [Carrier] synthesis error: {e}")
            cut = None
        if cut is not None:
            import soundfile as sf
            sf.write(path, cut[0], cut[1])
            return AudioSegment.from_file(path), "carrier"
        source = "plain (carrier fallback)"
    tts.tts_to_file(text=text, speaker_wav=speaker_wav, language=language, file_path=path,
                    speed=speed, temperature=temperature)
    return AudioSegment.from_file(path), source
