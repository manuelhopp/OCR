# OCR

A local web app that turns PDFs and images into text. Drop a file into the browser page,
and the text streams in next to the original page as the model reads it. Plots and
pictures are cropped out as image files, tables keep their rows and columns, and formulas
come out as LaTeX. Everything runs on your own GPU; no file leaves your computer.

The app uses two models from PaddlePaddle:
[PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors) detects
the regions on a page, and
[PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) (0.9B parameters)
reads them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/workflow-dark.svg">
  <img alt="A PDF or image goes to layout detection (PP-DocLayoutV4). Text, tables and formulas are read by PaddleOCR-VL-1.8; plots and pictures are saved as images. Output: Markdown or ZIP, and a searchable PDF." src="docs/workflow-light.svg" width="100%">
</picture>

## Requirements

| GPU | Linux | Windows |
|---|---|---|
| NVIDIA (CUDA 13.0) | yes | yes |
| AMD (ROCm 7.2) | yes | no |

On both Linux and Windows, you need:

- [uv](https://docs.astral.sh/uv/), the Python package manager (installs Python 3.12
  automatically).
- ~20 GB of free disk space (~15 GB for PyTorch and other Python packages, ~2 GB for the
  models, plus the uv download cache).
- ~3 GB of free GPU memory.

Depending on your GPU, you also need:

- NVIDIA (Linux or Windows): a driver recent enough for CUDA 13.0 (driver 580 or newer).
  You do not need to install the CUDA toolkit.
- AMD (Linux only): the `amdgpu` kernel driver (included in current Linux kernels) and
  read/write access to `/dev/kfd`. On most distributions, membership in the `render` group
  grants that access. You do not need to install ROCm.

Tested on Linux with an AMD Radeon 780M. The CUDA path and Windows have not been tested
yet.

## Quickstart

### With an agent

If you use a coding agent, point it at [AGENTS.md](AGENTS.md). It walks the agent through
checking your GPU, driver, and free disk space, installing what is missing, and starting or
running the app when you ask.

To install from scratch, give the agent:

> Set up and start `https://github.com/manuelhopp/OCR` following `AGENTS.md`.

Inside an existing clone, most coding agents read `AGENTS.md` automatically; ask the agent to
set up or start the app.

### Linux

1. Install uv:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository:

   ```bash
   git clone https://github.com/manuelhopp/OCR.git
   ```

3. Start the app:

   ```bash
   cd OCR && uv run ocr
   ```

### Windows

1. Install uv in PowerShell:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Clone the repository:

   ```powershell
   git clone https://github.com/manuelhopp/OCR.git
   ```

3. Start the app:

   ```powershell
   cd OCR; uv run ocr
   ```

The first start takes several minutes while uv installs PyTorch and the app downloads the
models. Your browser opens http://127.0.0.1:8000 automatically. If port 8000 is already in
use, the app picks the next free port and prints it.

## Using the app

Drop a PDF or an image onto the page, or click the drop area to choose a file (up to
200 MB). You can drop a file while the models are still loading; reading starts once they
are ready. Dropping a new file stops the current run, and so does the Stop button.

Each page shows the original on the left with boxes around the detected regions and the
text on the right as it is read. The Show original toggle hides or shows the page preview.
The view follows the newest text until you scroll up, and resumes following once you
scroll back to the bottom.

Three buttons export the result:

| Button | Result |
|---|---|
| Copy | Copies the text as Markdown to the clipboard. |
| Save .md / Save .zip | Downloads a Markdown file, or a `.zip` with the Markdown file and a `figures/` folder once a document with figures finishes. |
| Save PDF | Downloads the original document with an invisible text layer for search and text selection. |

Each extracted figure also has a Save image link underneath it.

Save PDF adds the text layer only to pages without embedded text, such as scans. Pages
that already contain selectable text are left untouched so search hits and copy-paste do
not appear twice.

## Options

| Option | Meaning | Default |
|---|---|---|
| `--port` | First port to try | `8000` |
| `--host` | Address to listen on | `127.0.0.1` |
| `--backend {rocm,cuda}` | Skip GPU detection | auto |
| `--dpi` | Resolution at which PDF pages are rendered | `200` |
| `--no-browser` | Do not open a browser tab | off |
| `--model` | Hugging Face model ID or local folder for the reading model | `PaddlePaddle/PaddleOCR-VL-1.8` |

Example: `uv run ocr --port 9000 --no-browser`.

## Where files are stored

The project folder stays small so it can sit in a synced folder such as Dropbox. Large
files go into your user cache folder:

| What | Linux | Windows | Change with |
|---|---|---|---|
| PyTorch and other packages | `~/.cache/uocr/venv-<backend>` | `%USERPROFILE%\.cache\uocr\venv-<backend>` | `UV_PROJECT_ENVIRONMENT` |
| Models | `~/.cache/huggingface` | `%USERPROFILE%\.cache\huggingface` | `HF_HOME` |
| uv download cache | `~/.cache/uv` | `%LOCALAPPDATA%\uv\cache` | `UV_CACHE_DIR` |

`uv run ocr` still creates a `.venv` folder inside the project, but it holds only the
launcher stub. The launcher detects the GPU and starts the server using the packages from
the cache folder. To free the disk space, delete the `uocr` cache folder (and the Hugging
Face or uv cache folders to remove downloaded models and wheels); the next start rebuilds
them.

## How it works

`uv run ocr` checks for an NVIDIA GPU (`nvidia-smi` or `/proc/driver/nvidia/gpus`) first
and then for an AMD GPU (`/dev/kfd`). It installs the matching PyTorch build (CUDA 13.0 or
ROCm 7.2) into the cached environment and starts the server.

Each page goes through two steps. First, PP-DocLayoutV4 finds the regions of the page
(paragraphs, headings, tables, formulas, captions, plots, and pictures) and their reading
order. Second, PaddleOCR-VL-1.8 reads each text, table, and formula region in that order,
while plots and pictures are cropped out instead of read. Headers, footers, page numbers,
and text inside figures are skipped. If layout detection finds no regions, the whole page
is read as one block.

The layout model sometimes reports the same text twice, for example a whole reference list
and each entry in it. The app deduplicates those detections so each block is read once.
Before a region is read, neighboring regions are masked out in white so a line from an
adjacent block cannot bleed into it. If the reading model gets stuck in a repetition loop,
the app stops that region and marks the cut with `[…]`.

On AMD GPUs, the launcher sets `MIOPEN_FIND_MODE=FAST` before PyTorch starts to skip a
kernel search that otherwise takes several minutes for every new image size. On `gfx1103`
(Radeon 780M), it also sets `HSA_OVERRIDE_GFX_VERSION=11.0.0` (unless already set) because
ROCm does not list `gfx1103` as officially supported.

The app reads one document at a time and keeps the last three runs in memory for the
Save PDF download.

## License

The code in this repository is licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md). You may use, change and share it for
any noncommercial purpose, such as personal projects, research, teaching, or work at a
charity, school, public research institution, or government agency. Commercial use needs
the author's permission.

The models are not part of this repository. The app downloads them from Hugging Face, and
their own licenses apply; see the model pages linked at the top.
