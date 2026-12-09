"""Build a searchable PDF: the original pages plus an invisible text layer (an optional-content
layer named "OCR text") holding the recognised text, positioned on the region it was read from."""
from __future__ import annotations

import html
import io
import re

import pymupdf

LAYER = "OCR text"
IMAGE_DPI = 150  # page size used when the source is a plain image
_SIZES = (13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3)


def plain(text: str) -> str:
    """Model output -> text suitable for a text layer (tables become tab/newline separated)."""
    if "<table" in text.lower():
        text = re.sub(r"</t[dh]>\s*", "\t", text, flags=re.I)
        text = re.sub(r"</tr>\s*", "\n", text, flags=re.I)
        text = html.unescape(re.sub(r"<[^>]+>", "", text))
        text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\\[()\[\]]", "", text)  # LaTeX math delimiters
    return text.strip()


_fonts: dict[str, pymupdf.Font] = {}


def _font(text: str) -> pymupdf.Font:
    """Base-14 Helvetica when it has every glyph, else the built-in CJK font (also covers Latin)."""
    for name in ("helv", "china-s"):
        f = _fonts.setdefault(name, pymupdf.Font(name))
        if all(f.has_glyph(ord(c)) for c in text if not c.isspace()):
            return f
    return _fonts["china-s"]


def _write(page: pymupdf.Page, rect: pymupdf.Rect, text: str, ocg: int) -> None:
    """Largest font size at which the text fits the region; shrinks until it does."""
    font = _font(text)
    best = None
    for size in _SIZES + (2.5, 2):
        if size > max(2.0, rect.height):
            continue
        tw = pymupdf.TextWriter(page.rect)
        try:
            overflow = tw.fill_textbox(rect, text, font=font, fontsize=size, warn=None)
        except ValueError:  # not even the first line fits at this size
            continue
        best = tw
        if not overflow:
            break
    if best is not None:
        best.write_text(page, render_mode=3, oc=ocg)  # render mode 3 = invisible


def _chars(text: str) -> int:
    return sum(not c.isspace() for c in text)


def build(job: dict) -> bytes:
    if job["is_pdf"]:
        doc = pymupdf.open(stream=job["data"], filetype="pdf")
    else:
        doc = pymupdf.open()
        pg = job["pages"].get(0)
        w, h = (pg["w"], pg["h"]) if pg else (595, 842)
        k = 72 / IMAGE_DPI
        page = doc.new_page(width=w * k, height=h * k)
        page.insert_image(page.rect, stream=job["image_bytes"])

    ocg = doc.add_ocg(LAYER, on=True)
    for idx, pg in sorted(job["pages"].items()):
        if idx >= len(doc):
            continue
        page = doc[idx]
        # born-digital pages already carry their text: a second copy would make every search hit
        # and every copy-paste appear twice, so only pages without (enough) real text get the layer
        ocr_chars = sum(_chars(plain(b["text"])) for b in pg["blocks"])
        if ocr_chars and _chars(page.get_text("text")) >= 0.5 * ocr_chars:
            continue
        scale = pg["scale"]  # rendered pixels per PDF point
        for blk in pg["blocks"]:
            text = plain(blk["text"])
            if not text:
                continue
            x0, y0, x1, y1 = (v / scale for v in blk["box"])
            rect = pymupdf.Rect(x0, y0, x1, y1)
            if page.rotation:
                rect = (rect * page.derotation_matrix).normalize()
            if rect.is_empty:
                continue
            _write(page, rect, text, ocg)

    buf = io.BytesIO()
    doc.save(buf, garbage=3, deflate=True)
    doc.close()
    return buf.getvalue()
