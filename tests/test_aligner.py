"""Pure-Python tests for aligner.py: text normalisation, token mapping and the alignment output
shape, using a synthetic emission matrix (no torch, torchaudio or WhisperX needed).

Run: python -m unittest discover -s tests
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import aligner  # noqa: E402

# The torchaudio MMS_FA label set (bundle.get_labels(star="*")): blank first, star last.
MMS_LABELS = ("-", "a", "i", "e", "n", "o", "u", "t", "s", "r", "m", "k", "l", "d", "g", "h", "y",
              "b", "p", "w", "c", "v", "j", "z", "f", "'", "q", "x", "*")
DICT = {c: i for i, c in enumerate(MMS_LABELS)}


def fake_emission(token_frames, total, n_labels=len(MMS_LABELS), peak=0.9):
    """Builds a (total, C) log-prob matrix: blank everywhere except the given frames.

    Args: token_frames list of (frame, token id), total frames. Returns: numpy array.
    """
    p = np.full((total, n_labels), (1 - peak) / (n_labels - 1))
    p[:, 0] = peak
    for f, tok in token_frames:
        p[f, :] = (1 - peak) / (n_labels - 1)
        p[f, tok] = peak
    return np.log(p)


class NormalisationTests(unittest.TestCase):
    """romanize / word_tokens / split_words."""

    def test_spanish(self):
        """Accents, ñ and inverted punctuation are folded or dropped."""
        self.assertEqual(aligner.romanize("¡Señor!"), "¡senor!")
        self.assertEqual(aligner.romanize("canción"), "cancion")
        self.assertEqual(aligner.romanize("pingüino"), "pinguino")
        ids = aligner.word_tokens("¿Año?", DICT)
        self.assertEqual("".join(MMS_LABELS[i] for i in ids), "ano")

    def test_english_and_others(self):
        """Apostrophes are kept (typographic ones normalised); ß, æ, ø and ligatures fold."""
        self.assertEqual("".join(MMS_LABELS[i] for i in aligner.word_tokens("Don’t", DICT)), "don't")
        self.assertEqual(aligner.romanize("Straße"), "strasse")
        self.assertEqual(aligner.romanize("Ærø"), "aero")
        self.assertEqual(aligner.romanize("ﬁn"), "fin")

    def test_unalignable(self):
        """Pure punctuation, digits and a lone apostrophe give no tokens."""
        for w in ("—", "...", "42", "'", "¿?"):
            self.assertEqual(aligner.word_tokens(w, DICT), [], w)

    def test_split_words(self):
        """Whitespace split keeps punctuation; ja/zh split per character."""
        self.assertEqual(aligner.split_words("¡Hola, amigo!", "es"), ["¡Hola,", "amigo!"])
        self.assertEqual(aligner.split_words("こんに ちは", "ja"), ["こ", "ん", "に", "ち", "は"])


class TargetTests(unittest.TestCase):
    """build_targets and min_frames."""

    def test_stars_and_owners(self):
        """Edge stars, a star for a number, nothing for punctuation; owners point at words."""
        words = ["Tengo", "3", "—", "años"]
        targets, owners = aligner.build_targets(words, DICT)
        star = DICT["*"]
        self.assertEqual(targets[0], star)
        self.assertEqual(targets[-1], star)
        self.assertEqual(owners.count(None), 3)  # start, the number, end
        self.assertEqual([o for o in owners if o is not None], [0] * 5 + [3] * 4)

    def test_consecutive_stars_collapse(self):
        """Two unalignable words in a row share one star."""
        targets, owners = aligner.build_targets(["1", "2"], DICT)
        self.assertEqual(owners, [None])

    def test_min_frames(self):
        """Repeated neighbours need a blank in between."""
        self.assertEqual(aligner.min_frames([1, 2, 3]), 3)
        self.assertEqual(aligner.min_frames([12, 12, 5]), 4)


class AlignTests(unittest.TestCase):
    """End to end on a fake emission: shapes, timing and untimed words."""

    def test_align_segment(self):
        """Every alignable word gets start/end/score at the planted frames; the number does not."""
        seg = {"text": "¡Hola señor, tengo 3 años!", "start": 10.0, "end": 12.0}
        plan = {"hola": 5, "senor": 25, "tengo": 45, "anos": 75}
        frames = []
        for word, f0 in plan.items():
            for k, c in enumerate(word):
                frames.append((f0 + 2 * k, DICT[c]))
        em = fake_emission(frames, 100)
        spf = 0.02
        out = aligner.align_segment_with_emission(seg, em, 9.75, spf, DICT, "es")
        self.assertEqual(set(out), {"text", "start", "end", "words"})
        words = out["words"]
        self.assertEqual([w["word"] for w in words], ["¡Hola", "señor,", "tengo", "3", "años!"])
        self.assertNotIn("start", words[3])
        for w, key in zip([words[0], words[1], words[2], words[4]], plan):
            self.assertAlmostEqual(w["start"], round(9.75 + plan[key] * spf, 3), places=3)
            last = plan[key] + 2 * (len(key) - 1)
            self.assertAlmostEqual(w["end"], round(9.75 + (last + 1) * spf, 3), places=3)
            self.assertTrue(0.0 < w["score"] <= 1.0)
            self.assertLess(w["start"], w["end"])
        self.assertEqual(out["start"], words[0]["start"])
        self.assertEqual(out["end"], words[4]["end"])

    def test_zero_cost_star_does_not_move_words(self):
        """MMS appends the star with log-prob 0 (always 'likely'); edge and number stars must
        still leave every word on its planted frames."""
        seg = {"text": "¡Hola señor, tengo 3 años!", "start": 0.0, "end": 2.2}
        plan = {"hola": 15, "senor": 35, "tengo": 55, "anos": 85}
        frames = [(f0 + 2 * k, DICT[c]) for w, f0 in plan.items() for k, c in enumerate(w)]
        em = fake_emission(frames, 110)
        em[:, DICT["*"]] = 0.0
        out = aligner.align_segment_with_emission(seg, em, 0.0, 0.02, DICT, "es")
        starts = [w["start"] for w in out["words"] if "start" in w]
        self.assertEqual(starts, [round(f * 0.02, 3) for f in plan.values()])

    def test_too_short_is_untimed(self):
        """An emission shorter than the transcript returns untimed words with input bounds."""
        seg = {"text": "a very long sentence here", "start": 1.0, "end": 1.1}
        out = aligner.align_segment_with_emission(seg, fake_emission([], 5), 1.0, 0.02, DICT, "en")
        self.assertEqual(out["start"], 1.0)
        self.assertTrue(all(set(w) == {"word"} for w in out["words"]))

    def test_nothing_alignable(self):
        """A segment of only digits/punctuation is returned untimed."""
        seg = {"text": "1984 ...", "start": 2.0, "end": 3.0}
        out = aligner.align_segment_with_emission(seg, fake_emission([], 50), 2.0, 0.02, DICT, "en")
        self.assertEqual([set(w) for w in out["words"]], [{"word"}, {"word"}])

    def test_numpy_viterbi_matches_brute_force(self):
        """The numpy CTC Viterbi finds the best path on a tiny random case (checked exhaustively)."""
        import itertools
        rng = np.random.default_rng(0)
        T, C, targets = 6, 4, [1, 2, 2]
        lp = np.log(rng.dirichlet(np.ones(C), size=T))
        path, scores = aligner.ctc_forced_align_numpy(lp, targets, blank=0)

        def collapse(p):
            """CTC collapse: merge repeats, drop blanks."""
            out, prev = [], None
            for x in p:
                if x != prev and x != 0:
                    out.append(x)
                prev = x
            return out

        best = max((sum(lp[t, p[t]] for t in range(T)), p)
                   for p in itertools.product(range(C), repeat=T) if collapse(p) == targets)
        self.assertAlmostEqual(float(scores.sum()), best[0], places=9)
        self.assertEqual(collapse(list(path)), targets)

    def test_backend_validation(self):
        """Unknown backends are rejected; 'torchaudio' needs nothing at construction time."""
        with self.assertRaises(ValueError):
            aligner.Aligner("en", "cpu", "nope")
        a = aligner.Aligner("es", "cpu", "torchaudio")
        self.assertEqual(a.backend, "torchaudio")


if __name__ == "__main__":
    unittest.main()
