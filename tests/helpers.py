"""Shared helpers for the tests."""
import numpy as np
import soundfile as sf


def make_engine():
    """Return a VocalSwapAI instance on CPU (heavy modules are stubbed by conftest)."""
    from vocal_swap import VocalSwapAI
    return VocalSwapAI(device="cpu", language="en")


def write_tone(path, seconds=3.0, sr=16000, channels=2, freq=220.0):
    """Write a synthetic sine tone WAV (16-bit) and return the float32 samples read back."""
    t = np.arange(int(seconds * sr)) / sr
    y = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    data = np.stack([y] * channels, axis=1) if channels > 1 else y
    sf.write(str(path), data, sr, subtype="PCM_16")
    return sf.read(str(path), dtype="float32", always_2d=True)[0]
