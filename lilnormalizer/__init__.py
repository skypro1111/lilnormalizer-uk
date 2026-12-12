"""lilnormalizer-uk: pure-neural Ukrainian TTS text normalizer (12.7M params, zero preprocessing)."""
from __future__ import annotations

from . import taxonomy
from .vocab import Vocab
from .windowing import MAX_LEN, OVERLAP, Window, merge_spans, plan_windows, splice

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "Vocab",
    "taxonomy",
    "Window",
    "MAX_LEN",
    "OVERLAP",
    "plan_windows",
    "merge_spans",
    "splice",
    "Normalizer",
    "OnnxNormalizer",
    "ModelConfig",
    "TextNormalizer",
]


def __getattr__(name: str):
    if name == "OnnxNormalizer":
        from .onnx_infer import OnnxNormalizer
        return OnnxNormalizer
    if name == "Normalizer":
        from .infer import Normalizer
        return Normalizer
    if name in ("ModelConfig", "TextNormalizer"):
        from . import model
        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
