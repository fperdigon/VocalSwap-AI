"""Automatic choice of the best generated take.

Every take is compared with the ORIGINAL speech it replaces (the isolated vocals in the same
time slot), so the winner is the take whose pitch and cadence sound most like the original
speaker at that moment. Metrics, all "lower is better" after normalisation:

  pitch_median   |median F0 of take - median F0 of original| in semitones
  pitch_range    |F0 range (p90 - p10) difference| in semitones (how animated the voice is)
  contour        1 - correlation of the two F0 contours resampled to the same length (intonation)
  stretch        |log(natural take duration / slot duration)| (how much time-stretching is needed)
  rhythm         1 - correlation of the two energy envelopes resampled to the slot length (cadence)
  timbre         1 - cosine similarity of mean MFCCs (cheap speaker-similarity proxy)

The weighted sum ranks the takes acoustically. An optional intelligibility check (a speech
recogniser must hear the replacement word) is applied in ranking order by `pick_best`.
"""
import difflib
import math
import unicodedata

import librosa
import numpy as np

SR = 16000
WEIGHTS = {"pitch_median": 1 / 2.0, "pitch_range": 1 / 4.0, "contour": 1 / 1.0,
           "stretch": 1 / 0.25, "rhythm": 1 / 1.0, "timbre": 1 / 0.15}


def to_mono16k(seg):
    """Convert a pydub AudioSegment to a float32 mono numpy array at 16 kHz."""
    seg = seg.set_channels(1)
    y = np.array(seg.get_array_of_samples()).astype(np.float32) / float(1 << (8 * seg.sample_width - 1))
    return librosa.resample(y, orig_sr=seg.frame_rate, target_sr=SR) if seg.frame_rate != SR else y


def features(y):
    """Acoustic features of a mono 16 kHz clip.

    Input: float array. Output: dict with voiced log-F0 contour in semitones (may be empty),
    RMS energy envelope (10 ms hop), mean MFCC vector and duration in seconds.
    """
    if len(y) < SR // 10:
        y = np.pad(y, (0, SR // 10 - len(y)))
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=700, sr=SR, frame_length=1024, hop_length=160)
    f0 = f0[voiced & ~np.isnan(f0)] if voiced is not None else np.array([])
    semis = 12 * np.log2(f0 / 55.0) if len(f0) else np.array([])
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20).mean(axis=1)
    return {"semis": semis, "rms": rms, "mfcc": mfcc, "dur": len(y) / SR}


def _resample(v, n):
    """Linearly resample a 1-D array to n points (returns zeros for an empty input)."""
    if len(v) == 0:
        return np.zeros(n)
    return np.interp(np.linspace(0, len(v) - 1, n), np.arange(len(v)), v)


def _corr(a, b):
    """Pearson correlation of two equal-length arrays, 0 when either is flat."""
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def compare(orig, take, slot_dur):
    """Distance metrics between the original slot and one take.

    Inputs: feature dicts from `features` for the original and the take, and the slot length in
    seconds the take must fill. Output: dict of metric -> value plus "score" (weighted sum).
    """
    m = {}
    if len(orig["semis"]) >= 3 and len(take["semis"]) >= 3:
        m["pitch_median"] = abs(float(np.median(take["semis"]) - np.median(orig["semis"])))
        rng = lambda s: float(np.percentile(s, 90) - np.percentile(s, 10))
        m["pitch_range"] = abs(rng(take["semis"]) - rng(orig["semis"]))
        m["contour"] = 1 - _corr(_resample(orig["semis"], 30), _resample(take["semis"], 30))
    else:  # unvoiced or too short to track pitch: neutral but not free
        m.update(pitch_median=2.0, pitch_range=2.0, contour=1.0)
    m["stretch"] = abs(math.log(max(take["dur"], 0.05) / max(slot_dur, 0.05)))
    n = max(10, len(orig["rms"]))
    m["rhythm"] = 1 - _corr(_resample(orig["rms"], n), _resample(take["rms"], n))
    a, b = orig["mfcc"][1:], take["mfcc"][1:]
    m["timbre"] = 1 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    m["score"] = round(sum(WEIGHTS[k] * m[k] for k in WEIGHTS), 4)
    return {k: round(v, 4) for k, v in m.items()}


def _norm_text(s):
    """Lower-case, strip accents and non-letters, for fuzzy word matching."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if c.isalpha() or c == " ")


def heard(text, expected, threshold=0.75):
    """True if any word (or word pair) of a transcript fuzzily matches the expected text."""
    words, target = _norm_text(text).split(), _norm_text(expected).replace(" ", "")
    cands = words + ["".join(words[i:i + 2]) for i in range(len(words) - 1)]
    return any(difflib.SequenceMatcher(None, w, target).ratio() >= threshold for w in cands)


def pick_best(scored, check=None, max_checks=6):
    """Choose a take.

    Inputs: list of (index, metrics) for each take, and an optional callable check(index) ->
    (bool, transcript) that verifies intelligibility. Takes are tried in ascending score order;
    the first one that passes wins. Output: (index, report) where report lists what was tried.
    If none of the first max_checks passes, the best acoustic take is returned, flagged.
    """
    ranked = sorted(scored, key=lambda t: t[1]["score"])
    report = []
    if check is None:
        return ranked[0][0], {"checked": [], "verified": None}
    for idx, _ in ranked[:max_checks]:
        ok, txt = check(idx)
        report.append({"take": idx + 1, "heard": txt, "ok": ok})
        if ok:
            return idx, {"checked": report, "verified": True}
    return ranked[0][0], {"checked": report, "verified": False}
