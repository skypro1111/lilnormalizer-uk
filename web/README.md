# Browser WASM Demo (`web/`)

This directory contains the standalone static frontend deployed at [normalize.skravchenko.dev](https://normalize.skravchenko.dev/).
It runs the 3 KV-cached FP32 ONNX graphs (`encoder.onnx`, `spans.onnx`, `decoder_step.onnx` + `config.json`, 52.15 MB total) **100% locally in the browser** inside a Web Worker via `onnxruntime-web` (WASM SIMD, 4 threads with `SharedArrayBuffer` when COOP/COEP headers are present, falling back cleanly to 1 thread otherwise).

## Quick Local Setup

1. Download the ONNX model bundle into `web/model/` (either from Hugging Face or by exporting a PyTorch checkpoint):

```bash
# Option A: download pre-exported ONNX files from Hugging Face
python3 -c '
from huggingface_hub import snapshot_download
from pathlib import Path
import shutil
snap = Path(snapshot_download("skypro1111/lilnormalizer-uk", allow_patterns=["onnx/*"]))
out = Path("web/model"); out.mkdir(parents=True, exist_ok=True)
for f in (snap / "onnx").iterdir():
    shutil.copy2(f, out / f.name)
'

# Option B: export from a local checkpoint
python3 scripts/export_onnx.py --ckpt runs/v6_ft/best.pt --out-dir web/model --version v6_ft
```

2. Download `onnxruntime-web` (`1.20.1`) WASM runtime into `web/vendor/ort/`:

```bash
mkdir -p web/vendor/ort-1.20.1
for f in ort.wasm.min.js ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  curl -fsSL "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/$f" -o "web/vendor/ort-1.20.1/$f"
done
```

3. Serve `web/` with COOP/COEP headers enabled (required by browsers for multi-threaded WASM `SharedArrayBuffer`):

```bash
python3 - <<'PY'
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os

os.chdir("web")

class CoiHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

print("Serving http://127.0.0.1:8080")
ThreadingHTTPServer(("127.0.0.1", 8080), CoiHandler).serve_forever()
PY
```

Open `http://127.0.0.1:8080` in your browser.
