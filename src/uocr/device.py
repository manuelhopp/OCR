"""Hardware detection: decide whether the ROCm or the CUDA build of torch is needed.

This module must stay importable *without* torch: the launcher (`uv run ocr`) uses
it before the right torch wheel has been installed.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path


def _run(cmd: list[str], timeout: float = 8.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def has_nvidia() -> bool:
    if shutil.which("nvidia-smi") and "GPU" in _run(["nvidia-smi", "-L"]):
        return True
    return Path("/proc/driver/nvidia/gpus").is_dir() and any(Path("/proc/driver/nvidia/gpus").iterdir())


def amd_gfx_targets() -> list[str]:
    """gfx ids of the AMD GPUs visible to ROCm, e.g. ['gfx1103'].

    Read from the amdgpu kernel driver, so no ROCm installation is needed (the torch wheel
    brings its own ROCm libraries); rocminfo is only the fallback."""
    ids = []
    for props in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties")):
        m = re.search(r"^gfx_target_version (\d+)$", props.read_text(errors="ignore"), re.M)
        v = int(m.group(1)) if m else 0
        if v:  # e.g. 110003 -> gfx1103 (major 11, minor 0, stepping 3); 0 means a CPU node
            ids.append(f"gfx{v // 10000}{v // 100 % 100:x}{v % 100:x}")
    if ids:
        return ids
    for exe in ("rocminfo", "/opt/rocm/bin/rocminfo"):
        if shutil.which(exe) or Path(exe).exists():
            ids = re.findall(r"Name:\s+(gfx[0-9a-f]+)", _run([exe]))
            if ids:
                return ids
    return []


def has_amd() -> bool:
    return Path("/dev/kfd").exists() and bool(amd_gfx_targets())


def detect_backend() -> str:
    """Return 'cuda' or 'rocm'. Raises RuntimeError when no supported GPU is found."""
    forced = os.environ.get("UOCR_BACKEND", "").lower()
    if forced in ("cuda", "rocm"):
        return forced
    if has_nvidia():
        return "cuda"
    if has_amd():
        return "rocm"
    raise RuntimeError(
        "No NVIDIA (CUDA) or AMD (ROCm) GPU found. Pass --backend rocm|cuda to force one."
    )


# Consumer RDNA3 iGPUs (e.g. Radeon 780M = gfx1103) are not in the official ROCm kernel
# set; ROCm runs them fine when they masquerade as gfx1100.
_GFX_OVERRIDES = {"gfx1103": "11.0.0"}


def apply_rocm_quirks() -> None:
    # MIOpen's default exhaustive kernel search takes minutes for every new image
    # shape; FAST mode picks a good kernel immediately.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    if os.environ.get("HSA_OVERRIDE_GFX_VERSION"):
        return
    for gfx in amd_gfx_targets():
        if gfx in _GFX_OVERRIDES:
            os.environ["HSA_OVERRIDE_GFX_VERSION"] = _GFX_OVERRIDES[gfx]
            return
