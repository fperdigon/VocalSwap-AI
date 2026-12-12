"""Tests for subtitle parsing/shifting and word-matching helpers of VocalSwapAI."""
import pytest

pytest.importorskip("librosa")  # vocal_swap imports it at module level
from helpers import make_engine  # noqa: E402

SRT = """1
00:00:01,000 --> 00:00:03,500
Rex, come here!

2
00:00:05,250 --> 00:00:07,000
<i>Good boy.</i>
Sit down.

3
00:01:00,000 --> 00:01:02,000
Nothing to see
"""


@pytest.fixture
def eng():
    return make_engine()


@pytest.fixture
def srt(tmp_path):
    p = tmp_path / "a.srt"
    p.write_text(SRT, encoding="utf-8")
    return str(p)


def test_parse_subtitles(eng, srt):
    segs = eng.parse_subtitles(srt)
    assert len(segs) == 3
    assert segs[0]["text"] == "Rex, come here!"
    assert segs[0]["start"] == 1.0 and segs[0]["end"] == 3.5
    assert segs[1]["text"] == "Good boy. Sit down."  # tags stripped, lines joined
    assert segs[2]["start"] == 60.0
    assert segs[0]["start_str"] == "00:00:01,000"


def test_parse_subtitles_missing_file(eng, tmp_path):
    assert eng.parse_subtitles(str(tmp_path / "none.srt")) == []
    assert eng.parse_subtitles(None) == []


def test_shift_positive(eng, srt, tmp_path):
    out = eng.shift_subtitles(srt, 1.5, str(tmp_path / "b.srt"))
    segs = eng.parse_subtitles(out)
    assert [round(s["start"], 3) for s in segs] == [2.5, 6.75, 61.5]
    assert segs[0]["text"] == "Rex, come here!"


def test_shift_negative_clamped_at_zero(eng, srt, tmp_path):
    out = eng.shift_subtitles(srt, -2.0, str(tmp_path / "c.srt"))
    segs = eng.parse_subtitles(out)
    assert segs[0]["start"] == 0.0          # 1.0 - 2.0 clamped
    assert segs[0]["end"] == pytest.approx(1.5)
    assert segs[1]["start"] == pytest.approx(3.25)


def test_clean_word_spanish_punctuation(eng):
    assert eng._clean_word("¡Hola!") == "hola"
    assert eng._clean_word("¿Dónde?") == "dónde"
    assert eng._clean_word('"Rex,"') == "rex"
    assert eng._clean_word("don't") == "don't"


def test_phonetic_equal_for_variants(eng):
    assert eng._phonetic("Vamos") == eng._phonetic("bamos")
    assert eng._phonetic("Hola") == eng._phonetic("ola")
    assert eng._phonetic("Cesar") == eng._phonetic("sesar")
    assert eng._phonetic("Rex") != eng._phonetic("Luna")


def test_cue_has_target(eng):
    assert eng._cue_has_target("Rex, come here!", "rex")          # verbatim
    assert eng._cue_has_target("Where is Cesar?", "Sesar")        # phonetic variant
    assert eng._cue_has_target("Where is Bamos?", "Vamos")        # v/b folded
    assert not eng._cue_has_target("The weather is nice today", "Rex")
    assert not eng._cue_has_target("Good boy, sit down", "Cesar")
    # multi-word targets only match verbatim
    assert not eng._cue_has_target("big dogs", "big dog x")


def _words(*items):
    return [{"word": w, "start": s, "end": e, "score": sc} for w, s, e, sc in items]


def test_find_phrase_single_with_punctuation(eng):
    words = _words(("Hello", 0, 0.5, 0.9), ("Rex,", 0.6, 1.0, 0.8), ("come", 1.1, 1.4, 0.9))
    hits = eng._find_phrase_in_words(words, "rex")
    assert hits == [{"start": 0.6, "end": 1.0, "score": 0.8}]


def test_find_phrase_multi_word_min_score(eng):
    words = _words(("Come", 0, 0.3, 0.9), ("here,", 0.4, 0.8, 0.5), ("boy!", 0.9, 1.2, 0.7),
                   ("come", 2, 2.3, 0.9), ("here", 2.4, 2.8, 0.9), ("now", 2.9, 3.1, 0.9))
    hits = eng._find_phrase_in_words(words, "Come here")
    assert len(hits) == 2
    assert hits[0] == {"start": 0, "end": 0.8, "score": 0.5}
    assert hits[1]["start"] == 2 and hits[1]["end"] == 2.8


def test_find_phrase_no_match_or_empty(eng):
    words = _words(("Hello", 0, 0.5, 0.9))
    assert eng._find_phrase_in_words(words, "rex") == []
    assert eng._find_phrase_in_words(words, "   ") == []


def test_find_phrase_skips_words_without_times(eng):
    words = [{"word": "Rex"}]
    assert eng._find_phrase_in_words(words, "rex") == []


def test_mapping_plausible(eng):
    hit = {"start": 1.0, "end": 1.5, "score": 0.9}
    clear = {"segments": [{"words": [{"word": "Rex", "start": 1.0, "end": 1.5}]}]}
    assert eng._mapping_plausible(hit, clear, "Rex", 0.5)
    other = {"segments": [{"words": [{"word": "banana", "start": 1.0, "end": 1.5}]}]}
    assert not eng._mapping_plausible(hit, other, "Rex", 0.5)
    short_other = {"segments": [{"words": [{"word": "no", "start": 1.0, "end": 1.5}]}]}
    assert eng._mapping_plausible(hit, short_other, "Rex", 0.5)  # under 3 letters ignored
    edge = {"segments": [{"words": [{"word": "banana", "start": 1.4, "end": 2.0}]}]}
    assert eng._mapping_plausible(hit, edge, "Rex", 0.5)         # overlap below half the slot
    assert not eng._mapping_plausible({**hit, "score": 0.2}, clear, "Rex", 0.5)
    assert eng._mapping_plausible(hit, {"segments": [{"words": [{"word": "x"}]}]}, "Rex", 0.5)
