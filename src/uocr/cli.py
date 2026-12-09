"""`uv run ocr` entry point.

Detects the GPU vendor, then re-launches the server inside the matching uv extra
(`rocm` or `cuda`) so the correct torch wheel is installed on first run.

The project folder may live in a synced directory, so nothing large is stored in it:
the per-backend environment goes to ~/.cache/uocr/venv-<backend> (override with
UV_PROJECT_ENVIRONMENT) and the models stay in the Hugging Face cache (~/.cache/huggingface,
override with HF_HOME).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from . import device


def cache_root() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "uocr"


def main() -> None:
    ap = argparse.ArgumentParser(prog="ocr", description="PaddleOCR-VL-1.8 web interface")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000, help="first port to try (default 8000)")
    ap.add_argument("--backend", choices=["rocm", "cuda"], help="override auto-detection")
    ap.add_argument("--model", default="PaddlePaddle/PaddleOCR-VL-1.8", help="HF repo id or local path")
    ap.add_argument("--dpi", type=int, default=200, help="PDF render resolution")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()

    try:
        backend = args.backend or device.detect_backend()
    except RuntimeError as e:
        sys.exit(f"ocr: {e}")
    if backend == "rocm":
        device.apply_rocm_quirks()
    print(f"ocr: detected backend: {backend}", flush=True)

    uv = shutil.which("uv")
    if not uv:
        sys.exit("ocr: `uv` not found on PATH")
    venv = os.environ.get("UV_PROJECT_ENVIRONMENT") or str(cache_root() / f"venv-{backend}")
    print(f"ocr: environment: {venv}", flush=True)
    env = dict(os.environ, UOCR_BACKEND=backend, UV_PROJECT_ENVIRONMENT=venv,
               PYTHONPYCACHEPREFIX=os.environ.get("PYTHONPYCACHEPREFIX") or str(cache_root() / "pycache"))
    env.pop("VIRTUAL_ENV", None)  # set by the outer `uv run`; points at the stub .venv
    cmd = [uv, "run", "--extra", backend, "python", "-m", "uocr.server",
           "--host", args.host, "--port", str(args.port), "--model", args.model,
           "--dpi", str(args.dpi)]
    if args.no_browser:
        cmd.append("--no-browser")
    if os.name == "nt":  # Windows has no real exec: run the server as a child and pass on its exit code
        import subprocess
        try:
            sys.exit(subprocess.call(cmd, env=env))
        except KeyboardInterrupt:
            sys.exit(130)
    os.execvpe(uv, cmd, env)


if __name__ == "__main__":
    main()
