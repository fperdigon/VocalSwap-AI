"""Tests for whisper_api: environment config and chunked transcription merge (requests mocked)."""
import shutil
import subprocess

import pytest

import whisper_api


def test_api_config_requires_base(monkeypatch):
    monkeypatch.delenv("WHISPER_API_BASE", raising=False)
    with pytest.raises(RuntimeError):
        whisper_api.api_config()


def test_api_config_from_env(monkeypatch):
    monkeypatch.setenv("WHISPER_API_BASE", "http://proxy.example:4000/")
    monkeypatch.setenv("WHISPER_API_KEY", "k")
    monkeypatch.setenv("WHISPER_API_MODEL", "whisper-large-v3")
    assert whisper_api.api_config() == ("http://proxy.example:4000", "k", "whisper-large-v3")


def test_api_config_defaults(monkeypatch):
    monkeypatch.setenv("WHISPER_API_BASE", "http://proxy.example:4000")
    monkeypatch.delenv("WHISPER_API_KEY", raising=False)
    monkeypatch.delenv("WHISPER_API_MODEL", raising=False)
    assert whisper_api.api_config() == ("http://proxy.example:4000", "", "whisper-1")


def test_iso1():
    assert whisper_api._iso1("Spanish") == "es"
    assert whisper_api._iso1("es") == "es"
    assert whisper_api._iso1(None) is None


def test_transcribe_file_posts_expected_request(monkeypatch, tmp_path):
    monkeypatch.setenv("WHISPER_API_BASE", "http://proxy.example:4000")
    monkeypatch.setenv("WHISPER_API_KEY", "secret")
    f = tmp_path / "a.flac"
    f.write_bytes(b"x")
    captured = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"text": "hi", "segments": []}

    def fake_post(url, headers, data, files, timeout):
        captured.update(url=url, headers=headers, data=data)
        return Resp()

    monkeypatch.setattr(whisper_api.requests, "post", fake_post)
    out = whisper_api.transcribe_file(str(f), language="es", prompt="Rex")
    assert out["text"] == "hi"
    assert captured["url"] == "http://proxy.example:4000/v1/audio/transcriptions"
    assert captured["headers"] == {"Authorization": "Bearer secret"}
    assert captured["data"]["language"] == "es" and captured["data"]["prompt"] == "Rex"


def test_transcribe_long_merges_and_drops_overlap(monkeypatch, tmp_path):
    """Two chunks of 10 s with 2 s overlap; the segment repeated inside the overlap is dropped."""
    audio = tmp_path / "in.wav"
    audio.write_bytes(b"")
    real_run = subprocess.run

    def fake_run(cmd, **kw):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout="15.0\n")
        return subprocess.CompletedProcess(cmd, 0)  # pretend ffmpeg wrote the chunk

    responses = iter([
        {"language": "spanish", "segments": [
            {"start": 0.0, "end": 4.0, "text": " First. "},
            {"start": 8.5, "end": 11.5, "text": "Overlap line"},
            {"start": 5.0, "end": 5.0, "text": "   "}]},
        {"language": "spanish", "segments": [
            {"start": 0.0, "end": 1.5, "text": "Overlap line"},   # absolute 10.0-11.5, covered
            {"start": 2.0, "end": 4.0, "text": "Last one"}]},     # absolute 12.0-14.0
    ])
    monkeypatch.setattr(whisper_api.subprocess, "run", fake_run)
    monkeypatch.setattr(whisper_api, "transcribe_file", lambda *a, **k: next(responses))
    res = whisper_api.transcribe_long(str(audio), chunk_s=10, overlap_s=2)

    assert res["language"] == "es"
    assert [s["text"] for s in res["segments"]] == ["First.", "Overlap line", "Last one"]
    assert res["segments"][2]["start"] == pytest.approx(12.0)
    assert res["segments"][2]["end"] == pytest.approx(14.0)
    assert real_run is not None
