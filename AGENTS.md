# AGENTS.md

Instructions for a coding agent to check a machine, install what is missing, and run the
local OCR app (`uocr`) on the user's behalf.

Always inspect the system first and summarize what is present and what is missing before
installing anything. Do not run `sudo`, install tools, relocate caches, or delete files
without the user's confirmation.

## 1. Check the system

Run these read-only checks first. Stop early on unsupported hardware rather than downloading
~17 GB of packages and models.

### Operating system and GPU

Supported combinations:
- Linux + NVIDIA GPU (CUDA 13.0, driver 580 or newer)
- Windows + NVIDIA GPU (CUDA 13.0, driver 580 or newer)
- Linux + AMD GPU (ROCm 7.2, `amdgpu` kernel driver + read/write access to `/dev/kfd`)

Unsupported (stop and tell the user; there is no CPU mode):
- macOS
- Windows + AMD GPU
- Machines without an NVIDIA or AMD GPU

Check the GPU:
- **NVIDIA (Linux or Windows)**:
  ```bash
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
  ```
  Verify driver version 580 or newer and ~3 GB of free GPU memory. Do not install the CUDA
  toolkit; the PyTorch wheel includes its own CUDA libraries.
- **AMD (Linux only)**:
  ```bash
  if [ ! -e /dev/kfd ]; then echo "kfd: missing"; elif [ -r /dev/kfd ] && [ -w /dev/kfd ]; then echo "kfd: ok"; else echo "kfd: no rw access ($(stat -c '%G' /dev/kfd))"; fi
  grep -h '^gfx_target_version ' /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | grep -v ' 0$'
  ```
  (Matches `src/uocr/device.py`; `rocminfo` is only a fallback and does not need to be
  installed. Do not install ROCm; the PyTorch wheel includes ROCm 7.2 libraries.)
  - If `/dev/kfd` exists without read/write access, check the user's groups (`id`) and tell
    the user they need membership in the device's group (usually `render`, e.g.
    `sudo usermod -aG render "$USER"`) plus a new login session before continuing.

### Disk space

First-time setup needs ~20 GB free on the filesystem holding the caches (~15 GB for PyTorch
and Python packages, ~2 GB for the Hugging Face models, plus the `uv` download cache):
- Linux: `df -h "${XDG_CACHE_HOME:-$HOME/.cache}" 2>/dev/null || df -h "$HOME"`
- Windows (PowerShell): `Get-PSDrive -PSProvider FileSystem`

If space is insufficient, ask the user for a directory on another drive and set
`XDG_CACHE_HOME` (moves `uocr/venv-<backend>`), `HF_HOME` (models), and `UV_CACHE_DIR`
(uv wheels) when running commands. Keep large files out of the repository directory, which
may live in a synced folder.

### Repository, tools, and existing caches

- **Repository**: check whether the current directory is already the `OCR` repo
  (`pyproject.toml` with `name = "uocr"`). If not, check `git --version`.
- **`uv`**: check `uv --version`. If not on `PATH`, check `~/.local/bin/uv` or
  `~/.cargo/bin/uv` (Linux), or `%USERPROFILE%\.local\bin\uv.exe` (Windows). Do not install
  Python manually; `uv` fetches Python 3.12 automatically per `.python-version`.
- **Existing install**: check whether `~/.cache/uocr/venv-<backend>` (Windows:
  `%USERPROFILE%\.cache\uocr\venv-<backend>`) and the two model folders under
  `~/.cache/huggingface/hub` (`models--PaddlePaddle--PaddleOCR-VL-1.8` and
  `models--PaddlePaddle--PP-DocLayoutV4_safetensors`) already exist.

## 2. Install what is missing

Perform only the steps missing from step 1.

1. **Clone the repository** (if not already inside it; confirm target directory if unclear):
   ```bash
   git clone https://github.com/manuelhopp/OCR.git
   cd OCR
   ```
2. **Install `uv`** (only if missing; ask the user first, or use their preferred package
   manager):
   - Linux:
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     export PATH="$HOME/.local/bin:$PATH"
     ```
   - Windows (PowerShell):
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
     ```
3. **Initialize the environment and models**:
   - Let `uv run ocr` create the backend cache environment (`~/.cache/uocr/venv-<backend>`)
     and download the models automatically on first start. Do not run bare
     `uv sync --extra ...` (that installs ~15 GB into `./.venv` inside the repository), and
     do not export `UV_PROJECT_ENVIRONMENT` globally before calling `uv run ocr` (the outer
     launcher expects its own small `.venv` stub).
   - Tell the user beforehand if the cache venv or models are not yet present, since the
     first start downloads ~17 GB and takes several minutes.
   - Start `uv run ocr` (add `--no-browser` if the user only asked for setup or is headless)
     and wait until `GET <url>/api/status` reports `"status": "ready"` or `"error"`.
   - If `"status"` is `"error"`, report `"error"` verbatim. `Engine.load()` checks
     `torch.cuda.is_available()` before downloading models; if no GPU is seen, recheck driver
     version (>= 580 on NVIDIA) or `/dev/kfd` permissions and `HSA_OVERRIDE_GFX_VERSION` on
     AMD (`src/uocr/device.py` auto-overrides `gfx1103` to `11.0.0`).
   - If the user only asked to set up the app without keeping it running, stop the server
     once `/api/status` reports `"ready"`.

## 3. Running the app

### Start the web app

1. Check if `uocr.server` is already running (check active processes for `uocr.server`, or
   verify `GET http://127.0.0.1:8000/api/status` returns JSON with `backend` and `model`).
   Do not launch a second copy unless asked; each instance holds ~3 GB of GPU memory.
2. Start `uv run ocr` in the background from the repository root, passing only the flags the
   user requested:
   - `--port` (default `8000`; automatically tries `port..port+49` if busy)
   - `--host` (default `127.0.0.1`; do not bind `0.0.0.0` or non-loopback addresses unless
     the user explicitly asks, as the server has no authentication)
   - `--backend {rocm,cuda}` (override auto-detection)
   - `--dpi` (default `200`, PDF render resolution)
   - `--model` (default `PaddlePaddle/PaddleOCR-VL-1.8`)
   - `--no-browser` (do not open a browser tab)
3. Read stdout for `ocr: serving on http://...` to get the actual URL and port.
4. Poll `GET <url>/api/status` until `"status"` is `"ready"` or `"error"`, then report the
   URL and hardware summary (or the error).

### Stop the web app

Stop only the `uocr.server` process (SIGINT or SIGTERM, by PID if you started it) to release
GPU memory. Do not kill unrelated `python` or `uv` processes.

### Transcribe a file directly

If the user asks you to OCR a local PDF or image directly:
1. Ensure the server is running (if not, start `uv run ocr --no-browser` in the background
   and wait until `GET <url>/api/status` reports `"status": "ready"`).
2. Upload the file (up to 200 MB) to `POST <url>/api/transcribe` as multipart form field
   `file`. The endpoint streams Server-Sent Events:
   - `meta`: `{"pages", "filename", "job"}`
   - `page`: `{"index", "total", "preview", "regions"}`
   - `block`: `{"style", "region"}` (`title`, `heading`, `caption`, `table`, `formula`, `text`)
   - `text`: `{"text", "tokens", "elapsed", "rate"}`
   - `figure`: `{"src", "w", "h", "label"}` (`src` is a base64 data URL)
   - `done` / `cancelled` / `error`

   Parse the SSE stream in a small script rather than printing raw output (`page` and
   `figure` events include base64 image data). Only one document runs at a time; a new upload
   cancels any active run.
3. For a searchable PDF, download `GET <url>/api/job/<job>/pdf` using the `job` ID from
   `meta` (only the last 3 jobs are kept in memory).
4. Stop the server afterward if you started it solely for that file.

## 4. Cleanup

Never delete caches unless the user explicitly asks to free disk space. Even then, only
remove files belonging to this app unless the user asks to clear shared caches:
- App environment: `~/.cache/uocr` (Windows: `%USERPROFILE%\.cache\uocr`)
- App models only: `models--PaddlePaddle--PaddleOCR-VL-1.8` and
  `models--PaddlePaddle--PP-DocLayoutV4_safetensors` inside `~/.cache/huggingface/hub`
  (Windows: `%USERPROFILE%\.cache\huggingface\hub`). Do not delete all of
  `~/.cache/huggingface` (it may hold other apps' models and auth tokens) or `~/.cache/uv`
  (shared across all `uv` projects; use `uv cache clean` only if asked).
