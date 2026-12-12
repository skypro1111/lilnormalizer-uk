"""Command-line interface for lilnormalizer-uk (`lilnorm`)."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="lilnorm",
        description="Normalize Ukrainian text for TTS using lilnormalizer-uk (ONNX or PyTorch).",
    )
    p.add_argument("text", nargs="*", help="Text to normalize (reads lines from stdin if omitted)")
    p.add_argument(
        "--model",
        default="skypro1111/lilnormalizer-uk",
        help="HF repo ID, local checkpoint (.pt), or local ONNX directory (default: skypro1111/lilnormalizer-uk)",
    )
    p.add_argument("--backend", choices=["auto", "onnx", "pytorch"], default="auto")
    p.add_argument("--device", default="cpu", help="PyTorch device (cpu/cuda/mps)")
    p.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op threads")
    p.add_argument("--beam", type=int, default=1, help="Beam size (PyTorch backend only)")
    p.add_argument("--analyze", action="store_true", help="Output JSON with detected spans & morphology")
    a = p.parse_args(argv)

    backend = a.backend
    if backend == "auto":
        if a.model.endswith(".pt"):
            backend = "pytorch"
        else:
            try:
                import onnxruntime  # noqa: F401
                backend = "onnx"
            except ImportError:
                backend = "pytorch"

    if backend == "onnx":
        from .onnx_infer import OnnxNormalizer
        nz = OnnxNormalizer.from_pretrained(a.model, threads=a.threads)
    else:
        from .infer import Normalizer
        if a.model.endswith(".pt"):
            nz = Normalizer.from_checkpoint(a.model, device=a.device)
        else:
            nz = Normalizer.from_pretrained(a.model, device=a.device)

    lines = [" ".join(a.text)] if a.text else [line.rstrip("\n") for line in sys.stdin]
    for line in lines:
        if not line.strip():
            print("" if not a.analyze else json.dumps({"output": "", "spans": []}, ensure_ascii=False))
            continue
        if backend == "onnx":
            res = nz.analyze(line)
        else:
            res = nz.analyze_batch([line], beam_size=a.beam)[0]
        if a.analyze:
            print(json.dumps(res, ensure_ascii=False))
        else:
            print(res["output"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
