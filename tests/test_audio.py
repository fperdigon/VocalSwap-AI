"""Tests for _splice and _separate_in_chunks using synthetic audio."""
import os
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from helpers import make_engine, write_tone

pytest.importorskip("librosa")  # vocal_swap imports it at module level
pydub = pytest.importorskip("pydub")
from pydub import AudioSegment  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not available")

SR = 16000


def _samples(seg):
    """Return a pydub segment as an (n, channels) int array."""
    a = np.array(seg.get_array_of_samples())
    return a.reshape(-1, seg.channels)


def test_splice_length_and_content(tmp_path):
    path = tmp_path / "orig.wav"
    write_tone(path, seconds=4.0, sr=SR, channels=2, freq=220)
    orig = AudioSegment.from_file(str(path))
    # processed audio: a different, louder tone at a different rate/channel count
    proc_path = tmp_path / "proc.wav"
    write_tone(proc_path, seconds=4.0, sr=22050, channels=1, freq=880)
    proc = AudioSegment.from_file(str(proc_path))

    occ = [{"start": 1.5, "end": 2.0}]
    out = make_engine()._splice(str(path), proc, occ, margin_ms=60, fade_ms=40)

    assert len(out) == len(orig)
    assert out.frame_rate == orig.frame_rate and out.channels == orig.channels
    assert occ[0]["splice_window"] == [1.44, 2.06]

    o, r = _samples(orig), _samples(out)
    assert o.shape == r.shape
    fade = int(0.040 * SR)
    a, b = int(1.44 * SR), int(2.06 * SR)
    # bit-identical outside the crossfade zones
    assert np.array_equal(o[: a - fade], r[: a - fade])
    assert np.array_equal(o[b + fade:], r[b + fade:])
    # window core comes from the processed audio, not the original
    p = _samples(proc.set_frame_rate(SR).set_channels(2).set_sample_width(orig.sample_width))
    core = slice(a + 1, b - 1)
    assert np.array_equal(r[core], p[core])
    assert not np.array_equal(r[core], o[core])


def test_splice_merges_close_windows_and_no_occurrences(tmp_path):
    path = tmp_path / "orig.wav"
    write_tone(path, seconds=3.0, sr=SR, channels=1)
    proc = AudioSegment.from_file(str(path)).apply_gain(-6)
    eng = make_engine()
    occs = [{"start": 1.0, "end": 1.2}, {"start": 1.25, "end": 1.4}]
    out = eng._splice(str(path), proc, occs)
    assert len(out) == 3000
    assert occs[0]["splice_window"] == occs[1]["splice_window"]
    assert len(eng._splice(str(path), proc, [])) == 3000


def test_splice_rejects_multichannel(tmp_path):
    path = tmp_path / "six.wav"
    write_tone(path, seconds=1.0, sr=SR, channels=6)
    with pytest.raises(ValueError):
        make_engine()._splice(str(path), AudioSegment.silent(1000), [{"start": 0.3, "end": 0.5}])


def test_separate_in_chunks_stitching(tmp_path, monkeypatch):
    """A fake demucs writes vocals=input and no_vocals=input/2; stitching must rebuild both."""
    import vocal_swap

    src = tmp_path / "mix.wav"
    rng = np.random.default_rng(0)
    sr, secs = 8000, 10
    data = (0.4 * rng.standard_normal((sr * secs, 2))).clip(-1, 1).astype(np.float32)
    sf.write(str(src), data, sr, subtype="FLOAT")
    ref = sf.read(str(src), dtype="float32", always_2d=True)[0]

    calls = []

    def fake_run(cmd, check=True, **kw):
        cpath, outdir = cmd[-3], cmd[-1]
        model = cmd[cmd.index("-n") + 1]
        calls.append(cpath)
        x, rate = sf.read(cpath, dtype="float32", always_2d=True)
        d = os.path.join(outdir, model, os.path.splitext(os.path.basename(cpath))[0])
        os.makedirs(d, exist_ok=True)
        sf.write(os.path.join(d, "vocals.wav"), x, rate, subtype="FLOAT")
        sf.write(os.path.join(d, "no_vocals.wav"), x / 2, rate, subtype="FLOAT")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(vocal_swap.subprocess, "run", fake_run)
    v, nv = make_engine()._separate_in_chunks(str(src), str(tmp_path / "out"), "fake", chunk_s=4, overlap_s=1)

    assert len(calls) == 3  # starts at 0, 4, 8 s
    vo, _ = sf.read(v, dtype="float32", always_2d=True)
    no, _ = sf.read(nv, dtype="float32", always_2d=True)
    assert vo.shape == ref.shape and no.shape == ref.shape
    assert np.abs(vo - ref).max() < 1e-3   # PCM_16 output quantisation only
    assert np.abs(no - ref / 2).max() < 1e-3
    assert not os.path.exists(tmp_path / "out" / "chunks_fake")
