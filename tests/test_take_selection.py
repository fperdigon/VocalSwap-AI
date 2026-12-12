"""Tests for take_selection.heard and pick_best."""
import pytest

pytest.importorskip("librosa")
import take_selection as ts  # noqa: E402


def test_heard_exact_and_fuzzy():
    assert ts.heard("come here Rex now", "Rex")
    assert ts.heard("Come here, Réx!", "rex")          # accent and punctuation ignored
    assert ts.heard("look at maria luisa", "MariaLuisa")  # word pair joined
    assert ts.heard("where is cezar", "Cesar")


def test_heard_rejects_unrelated():
    assert not ts.heard("the weather is nice", "Rex")
    assert not ts.heard("", "Rex")


def _scored():
    return [(0, {"score": 3.0}), (1, {"score": 1.0}), (2, {"score": 2.0})]


def test_pick_best_without_check_returns_lowest_score():
    idx, rep = ts.pick_best(_scored())
    assert idx == 1 and rep == {"checked": [], "verified": None}


def test_pick_best_with_check_takes_first_passing_in_rank_order():
    seen = []

    def check(i):
        seen.append(i)
        return (i == 2), f"take{i}"

    idx, rep = ts.pick_best(_scored(), check=check)
    assert idx == 2 and seen == [1, 2]
    assert rep["verified"] is True
    assert rep["checked"][0] == {"take": 2, "heard": "take1", "ok": False}


def test_pick_best_falls_back_to_best_acoustic_when_none_pass():
    idx, rep = ts.pick_best(_scored(), check=lambda i: (False, ""))
    assert idx == 1 and rep["verified"] is False and len(rep["checked"]) == 3


def test_pick_best_respects_max_checks():
    seen = []
    ts.pick_best(_scored(), check=lambda i: (seen.append(i), (False, ""))[1], max_checks=2)
    assert len(seen) == 2


def test_compare_and_features_synthetic():
    np = pytest.importorskip("numpy")
    t = np.arange(ts.SR) / ts.SR
    y = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    f = ts.features(y)
    m_same = ts.compare(f, f, 1.0)
    m_long = ts.compare(f, {**f, "dur": 3.0}, 1.0)
    assert m_same["stretch"] == 0.0
    assert m_long["stretch"] > m_same["stretch"]
    assert m_long["score"] > m_same["score"]
