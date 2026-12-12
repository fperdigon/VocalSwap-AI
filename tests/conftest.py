"""Pytest setup: stub the heavy GPU/ML modules so the pure helpers can be imported without them."""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _stub(name, **attrs):
    """Register a stub module `name` in sys.modules (with parent packages) unless it is importable."""
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def _install_stubs():
    """Install lightweight stand-ins for torch, whisperx, TTS and demucs."""
    cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    class Tensor:
        """Stand-in so libraries that probe torch.Tensor (scipy) keep working."""

    _stub("torch", cuda=cuda, Tensor=Tensor, device=lambda *a, **k: "cpu")
    _stub("whisperx")
    _stub("demucs")
    _stub("demucs.separate")
    _stub("TTS")

    class FakeTTS:
        """Placeholder for TTS.api.TTS; never actually used by the tested helpers."""

        def __init__(self, *args, **kwargs):
            pass

        def to(self, *args, **kwargs):
            return self

    _stub("TTS.api", TTS=FakeTTS)


_install_stubs()
