"""FastAPI server: upload a PDF/image, stream the transcription as server-sent events."""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps

from . import device, pdfout

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 200 * 2**20
MAX_SIDE = 2400  # longest edge of a rendered page; the model downsizes further

app = FastAPI(title="uocr")
state: dict = {"engine": None, "status": "loading", "error": None, "dpi": 200}
models_ready = threading.Event()  # set when loading finished, successfully or not
job_lock = threading.Lock()
running: dict = {"cancel": None}  # cancel event of the job holding job_lock
jobs: OrderedDict[str, dict] = OrderedDict()  # recent jobs, kept for the searchable-PDF download
KEEP_JOBS = 3


def _load_model(model_id: str, backend: str) -> None:
    try:
        from .engine import Engine
        eng = Engine(model_id, backend)
        eng.load()
        state["engine"] = eng
        state["status"] = "ready"
    except Exception as e:  # surfaced in the UI
        state["status"] = "error"
        state["error"] = f"{type(e).__name__}: {e}"
    finally:
        models_ready.set()


def _preview(img: Image.Image) -> str:
    """Small JPEG data URL of a page, shown next to the transcript."""
    im = img.copy()
    im.thumbnail((1100, 1500))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _figure(img: Image.Image, box, label: str) -> dict:
    """Crop a figure out of the page render; charts stay lossless, photos become JPEG."""
    x0, y0, x1, y1 = box
    pad = 6
    crop = img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)))
    buf = io.BytesIO()
    if label == "chart":
        crop.save(buf, "PNG", optimize=False)
        mime = "image/png"
    else:
        crop.save(buf, "JPEG", quality=92)
        mime = "image/jpeg"
    return {"src": f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode(),
            "w": crop.width, "h": crop.height, "label": label}


def _read_crop(img: Image.Image, region, regions) -> Image.Image:
    """Crop one region for the reader. Neighbouring regions are painted white so that a line of the
    next entry (boxes often overlap by a few pixels) is not read as part of this one."""
    x0, y0, x1, y1 = region.box
    pad = max(1, round(min(img.size) * 0.004))
    cb = (max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad))
    crop = img.crop(cb)
    draw = ImageDraw.Draw(crop)
    for o in regions:
        if o is region:
            continue
        ix0, iy0, ix1, iy1 = max(o.box[0], cb[0]), max(o.box[1], cb[1]), min(o.box[2], cb[2]), min(o.box[3], cb[3])
        if ix1 > ix0 and iy1 > iy0:
            draw.rectangle([ix0 - cb[0], iy0 - cb[1], ix1 - cb[0] - 1, iy1 - cb[1] - 1], fill="white")
    crop.paste(img.crop(region.box), (x0 - cb[0], y0 - cb[1]))  # the region itself stays untouched
    if min(crop.size) < 56:  # tiny crops (single words, page numbers) read better enlarged
        k = 56 / min(crop.size)
        crop = crop.resize((round(crop.width * k), round(crop.height * k)), Image.LANCZOS)
    return crop


def _rgb(im: Image.Image) -> Image.Image:
    """RGB on white. A plain convert("RGB") turns transparent areas black, often hiding the text."""
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.getchannel("A"))
        return bg
    return im.convert("RGB")


def _open_pdf(data: bytes) -> fitz.Document:
    doc = fitz.open(stream=data, filetype="pdf")
    if doc.needs_pass and not doc.authenticate(""):
        doc.close()
        raise ValueError("the PDF is password-protected; remove the password and try again")
    return doc


def _pages(data: bytes, filename: str, dpi: int):
    """First yields (total, None); then (index, PIL image, rendered pixels per PDF point) per page.
    PDFs are rendered lazily page by page."""
    if data[:5] == b"%PDF-" or filename.lower().endswith(".pdf"):
        doc = _open_pdf(data)
        total = len(doc)
        yield total, None
        zoom = dpi / 72
        for i, page in enumerate(doc):
            scale = min(zoom, MAX_SIDE / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            yield i, Image.frombytes("RGB", (pix.width, pix.height), pix.samples), scale
        doc.close()
    else:
        img = _rgb(Image.open(io.BytesIO(data)))
        yield 1, None
        yield 0, img, 150 / 72  # an image becomes a page at 150 dpi (see pdfout.IMAGE_DPI)


def is_pdf_bytes(data: bytes, filename: str | None) -> bool:
    return data[:5] == b"%PDF-" or (filename or "").lower().endswith(".pdf")


@app.get("/api/status")
def status():
    eng = state["engine"]
    return {
        "status": state["status"],
        "error": state["error"],
        "backend": os.environ.get("UOCR_BACKEND", "?"),
        "hardware": eng.hardware() if eng else None,
        "model": state.get("model"),
    }


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), task: str = Form("auto")):
    from .engine import SKIP, TASKS, Cancelled
    if state["status"] == "error":
        raise HTTPException(503, state["error"])
    data = await file.read()
    if not data or len(data) > MAX_UPLOAD:
        raise HTTPException(413, "empty or too large (limit 200 MB)")
    if is_pdf_bytes(data, file.filename):
        try:
            _open_pdf(data).close()
        except Exception as e:
            raise HTTPException(400, str(e) if isinstance(e, ValueError) else "not a readable PDF")
    # a new document replaces the running one (the browser aborts the old stream, but the
    # worker notices that only at its next token): cancel it and wait for it to let go
    if not job_lock.acquire(blocking=False):
        if running["cancel"] is not None:
            running["cancel"].set()
        if not await asyncio.to_thread(job_lock.acquire, True, 60):
            raise HTTPException(409, "another transcription is still running")

    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()
    running["cancel"] = cancel
    filename = file.filename or "upload"
    is_pdf = is_pdf_bytes(data, filename)
    job_id = uuid.uuid4().hex[:12]
    job = {"name": filename, "data": data, "is_pdf": is_pdf, "pages": {}, "image_bytes": None}
    if not is_pdf:
        try:  # original bytes unless the picture needs EXIF rotation
            im = Image.open(io.BytesIO(data))
            if im.getexif().get(274, 1) == 1 and im.format in ("PNG", "JPEG"):
                job["image_bytes"] = data
            else:
                buf = io.BytesIO(); _rgb(im).save(buf, "PNG")
                job["image_bytes"] = buf.getvalue()
        except Exception:
            job_lock.release()
            raise HTTPException(400, "not a readable image or PDF")
    jobs[job_id] = job
    while len(jobs) > KEEP_JOBS:
        jobs.popitem(last=False)

    def emit(kind: str, **payload):
        loop.call_soon_threadsafe(q.put_nowait, (kind, payload))

    def work():
        try:
            # a document can be dropped while the models are still loading: wait here
            while not models_ready.wait(0.5):
                if cancel.is_set():
                    raise Cancelled()
                emit("status", text="Loading the models… your document starts as soon as they are ready")
            if state["status"] != "ready":
                raise RuntimeError(state["error"] or "models failed to load")
            eng = state["engine"]
            gen = _pages(data, filename, state["dpi"])
            total, _ = next(gen)
            emit("meta", pages=total, filename=filename, job=job_id)
            t0, tokens = time.time(), 0
            first = {"t": None, "n": 0}  # decode speed excludes the prefill wait
            cur = {"blk": None}
            for idx, img, scale in gen:
                if cancel.is_set():
                    raise Cancelled()
                regions = eng.detect(img)
                pg = job["pages"][idx] = {"w": img.width, "h": img.height, "scale": scale, "blocks": []}
                emit("page", index=idx, total=total, preview=_preview(img),
                     regions=[{"label": r.label, "fig": r.is_figure,
                               "box": [round(r.box[0] / img.width, 4), round(r.box[1] / img.height, 4),
                                       round(r.box[2] / img.width, 4), round(r.box[3] / img.height, 4)]}
                              for r in regions])

                def on_token():
                    nonlocal tokens
                    tokens += 1

                def on_text(s: str):
                    if cur["blk"] is not None:
                        cur["blk"]["text"] += s
                    now = time.time()
                    if first["t"] is None:
                        first["t"], first["n"] = now, tokens
                    dt = now - first["t"]
                    rate = round((tokens - first["n"]) / dt, 1) if dt > 0.5 else None
                    emit("text", text=s, tokens=tokens, elapsed=round(now - t0, 2), rate=rate)

                if not regions:  # layout found nothing: read the whole page as one block
                    emit("block", style="text", region=-1)
                    cur["blk"] = {"box": (0, 0, img.width, img.height), "text": ""}
                    pg["blocks"].append(cur["blk"])
                    eng.read_page(img, "ocr", on_text, on_token, cancel)
                    continue
                for n, r in enumerate(regions):
                    if cancel.is_set():
                        raise Cancelled()
                    if r.label in SKIP:
                        continue
                    emit("region", index=n)
                    if r.is_figure:
                        emit("figure", region=n, **_figure(img, r.box, r.label))
                        continue
                    emit("block", style=r.style, region=n)
                    cur["blk"] = {"box": r.box, "text": ""}
                    pg["blocks"].append(cur["blk"])
                    try:
                        eng.read_page(_read_crop(img, r, regions), r.task, on_text, on_token, cancel)
                    except Cancelled:
                        raise
                    except Exception as e:  # one bad region must not lose the page
                        emit("text", text=f"[unreadable: {type(e).__name__}]", tokens=tokens,
                             elapsed=round(time.time() - t0, 2), rate=None)
            emit("done", tokens=tokens, elapsed=round(time.time() - t0, 2))
        except Cancelled:
            emit("cancelled")
        except Exception as e:
            emit("error", message=f"{type(e).__name__}: {e}")
        finally:
            if running["cancel"] is cancel:
                running["cancel"] = None
            job_lock.release()
            emit("end")

    threading.Thread(target=work, daemon=True).start()

    async def stream():
        try:
            while True:
                kind, payload = await q.get()
                if kind == "end":
                    break
                yield f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            cancel.set()  # client went away (or finished): stop generating

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/job/{job_id}/pdf")
def job_pdf(job_id: str):
    job = jobs.get(job_id)
    if not job or not job["pages"]:
        raise HTTPException(404, "no such transcription (only the last few are kept)")
    data = pdfout.build(job)
    stem = Path(job["name"]).stem or "document"
    safe = "".join(c if c.isalnum() or c in "-_ ." else "_" for c in stem)
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{safe}-ocr.pdf"'})


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _free_port(host: str, first: int) -> int:
    """`first`, or the next port that is free (another app often already sits on 8000)."""
    import socket
    for port in range(first, first + 50):
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"ocr: no free port in {first}–{first + 49}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="PaddlePaddle/PaddleOCR-VL-1.8")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    backend = os.environ.get("UOCR_BACKEND") or device.detect_backend()
    os.environ["UOCR_BACKEND"] = backend
    if backend == "rocm":
        device.apply_rocm_quirks()
    state["dpi"] = args.dpi
    state["model"] = args.model
    threading.Thread(target=_load_model, args=(args.model, backend), daemon=True).start()

    port = _free_port(args.host, args.port)
    if port != args.port:
        print(f"ocr: port {args.port} is in use, using {port}", flush=True)
    url = f"http://{args.host}:{port}"
    print(f"ocr: serving on {url}  (loading {args.model} on {backend}…)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
