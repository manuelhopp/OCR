# OCR

A local web app that turns PDFs and images into text. You drop a file into the browser
page, and the text appears word by word next to the original page while the model reads
it. Plots and pictures are cut out as image files, tables keep their rows and columns,
and formulas come out as LaTeX. Everything runs on your own GPU; no file leaves your
computer.

The app uses two models from PaddlePaddle: [PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors)
finds the regions of a page, and [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)
(0.9 billion parameters) reads them.

## Requirements

| | Linux | Windows |
|---|---|---|
| NVIDIA GPU (CUDA 13.0) | yes | yes |
| AMD GPU (ROCm 7.2) | yes | no |

You need the following on either system:

- [uv](https://docs.astral.sh/uv/), the Python package manager. It installs the right
  Python version (3.12) by itself.
- About 20 GB of free disk space: about 15 GB for PyTorch and the other packages, and about
  2 GB for the models.
- About 3 GB of free GPU memory.
- An NVIDIA GPU needs a driver recent enough for CUDA 13.0 (driver version 580 or newer).
  You do not need to install the CUDA toolkit.
- An AMD GPU needs the `amdgpu` kernel driver, which ships with current Linux kernels, and
  read and write access to `/dev/kfd`. On most distributions, membership in the `render`
  group gives that access. You do not need to install ROCm.

The app has been tested on Linux with an AMD Radeon 780M. The CUDA path and Windows have
not been tested yet.

## Quickstart

### Linux

1. Install uv:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Download the app:

   ```bash
   git clone https://github.com/manuelhopp/OCR.git
   ```

3. Start it:

   ```bash
   cd OCR && uv run ocr
   ```

### Windows

1. Install uv in PowerShell:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Download the app:

   ```powershell
   git clone https://github.com/manuelhopp/OCR.git
   ```

3. Start it:

   ```powershell
   cd OCR; uv run ocr
   ```

The first start takes several minutes, because uv downloads PyTorch and the app downloads
the models. Your browser opens
http://127.0.0.1:8000 by itself. If another program already uses port 8000, the app takes
the next free port and prints it.

## Using the app

Drop a PDF or an image onto the page, or click the drop area to choose a file. You can
drop a file while the models are still loading; reading starts once they are ready. A new
file stops the one that is running, and so does the Stop button.

The left half of each page shows the original with boxes around the detected regions.
The right half shows the text as it is read. The view follows the newest text until you
scroll up, and follows again once you scroll back to the end.

When reading is done, four buttons export the result:

| Button | Result |
|---|---|
| Copy | The text as Markdown on the clipboard. |
| Save .md | A Markdown file. |
| Save .zip | The Markdown file plus a `figures/` folder; replaces Save .md when the document has figures. |
| Save PDF | The original document with an invisible text layer, so it can be searched and the text can be selected. |

Save PDF adds the text layer only to pages without text of their own, such as scans.
Pages of a PDF that was made on a computer already contain their text, and a second copy
would make every search hit appear twice.

## Options

| Option | Meaning | Default |
|---|---|---|
| `--port` | First port to try | 8000 |
| `--host` | Address to listen on | 127.0.0.1 |
| `--backend rocm` or `--backend cuda` | Skip GPU detection | detected |
| `--dpi` | Resolution at which PDF pages are rendered | 200 |
| `--no-browser` | Do not open a browser tab | off |
| `--model` | Hugging Face model id or local folder of the reading model | PaddleOCR-VL-1.8 |

Example: `uv run ocr --port 9000 --no-browser`.

## Where files are stored

The project folder stays small, about 300 KB, so it can sit in a synced folder such as
Dropbox. Everything large goes into your user cache folder:

| What | Linux | Windows | Change with |
|---|---|---|---|
| PyTorch and other packages | `~/.cache/uocr/venv-<backend>` | `%USERPROFILE%\.cache\uocr\venv-<backend>` | `UV_PROJECT_ENVIRONMENT` |
| Models | `~/.cache/huggingface` | `%USERPROFILE%\.cache\huggingface` | `HF_HOME` |
| uv download cache | `~/.cache/uv` | `%LOCALAPPDATA%\uv\cache` | `UV_CACHE_DIR` |

`uv run ocr` still creates a `.venv` folder inside the project, but that folder holds only
the small launcher. The launcher detects the GPU and then starts the app with the
packages from the cache folder. To free the disk space, delete the `uocr` cache folder; the
next start rebuilds it.

## How it works

`uv run ocr` first checks for an NVIDIA GPU (`nvidia-smi`) and then for an AMD GPU
(`/dev/kfd`). It then installs the matching PyTorch build, CUDA 13.0 or ROCm 7.2, and
starts the server.

Each page goes through two steps. First, PP-DocLayoutV4 finds the regions of the page
(paragraphs, headings, tables, formulas, captions, plots and pictures) and their reading
order. Second, PaddleOCR-VL-1.8 reads each text, table and formula region in that order.
Plots and pictures are cut out instead of read. Headers, footers, page numbers and text
inside figures are skipped. If the first step finds no regions, the whole page is read as
one block.

The layout model sometimes reports the same text twice, for example a whole reference
list and each entry in it. The app reads such text once. Before a region is read,
neighbouring regions are blanked out of its image, so a line from the next paragraph
cannot slip into it. If the reading model starts to repeat the same words without end, the
app stops that region and marks the cut with `[…]`.

On AMD GPUs the app sets two variables before PyTorch starts. `MIOPEN_FIND_MODE=FAST`
skips a kernel search that otherwise takes several minutes for every new page size.
`HSA_OVERRIDE_GFX_VERSION=11.0.0` lets ROCm run on the Radeon 780M (gfx1103), which ROCm
does not list as supported.

The app reads one document at a time and keeps the last three results in memory for the
PDF download.
