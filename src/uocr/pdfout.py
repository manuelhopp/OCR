"""Build a searchable PDF: the original pages plus an invisible text layer (an optional-content
layer named "OCR text") holding the recognized text.

The model returns the text of a whole region without its line breaks. To make search hits and
selections land on the printed words, the text lines of each region are found in the page image
(rows of dark pixels), the words are spread over those lines in proportion to each line's printed
width, and every line is sized and stretched to cover its printed counterpart."""
from __future__ import annotations

import html
import io
import re

import numpy as np
import pymupdf

LAYER = "OCR text"
IMAGE_DPI = 150  # page size used when the source is a plain image
_SIZES = (13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2.5, 2)
_ZOOM = 3          # render scale for finding lines (216 dpi)
_INK = 150         # grey level below which a pixel counts as print
_ASCENT = 0.72     # cap/ascender height in em: from the top of a printed line to its baseline
_INK_EM = 0.95     # printed height (ascender to descender) of a typical line, in em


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


def _runs(on: np.ndarray) -> list[list[int]]:
    """[start, end) of each run of True values; runs split by a one-pixel gap are joined."""
    runs: list[list[int]] = []
    start = None
    for y, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if runs and start - runs[-1][1] <= 1:
                runs[-1][1] = y
            else:
                runs.append([start, y])
            start = None
    return runs


def _lines(page: pymupdf.Page, rect: pymupdf.Rect) -> list[pymupdf.Rect]:
    """Bounding boxes of the printed text lines inside rect, top to bottom."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(_ZOOM, _ZOOM), clip=rect, colorspace=pymupdf.csGRAY, alpha=False)
    if pix.width < 4 or pix.height < 4:
        return []
    ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, :pix.width] < _INK
    prof = ink.sum(axis=1).astype(float)  # dark pixels per pixel row
    if not prof.any():
        return []
    # Line cores: rows much denser than the gaps. Measured against the dense rows of this region,
    # not against zero, because on a slightly tilted scan no row between two lines is fully blank.
    smooth = np.convolve(prof, np.ones(3) / 3, mode="same")
    cores = _runs(smooth >= 0.3 * np.percentile(smooth[smooth > 0], 90))
    if not cores:
        return []
    med = float(np.median([b - a for a, b in cores]))
    cores = [r for r in cores if r[1] - r[0] >= max(2, 0.3 * med)]  # specks, rules, stray dots
    # grow each core over its ascenders and descenders: rows that still hold ink, up to halfway to
    # the neighbouring line
    weak = prof >= max(1, round(pix.width * 0.003))
    lines = []
    for i, (a, b) in enumerate(cores):
        lo = (cores[i - 1][1] + a) // 2 if i else 0
        hi = (b + cores[i + 1][0] + 1) // 2 if i + 1 < len(cores) else len(prof)
        while a > lo and weak[a - 1]:
            a -= 1
        while b < hi and weak[b]:
            b += 1
        lines.append((a, b))
    # a short line (the end of a paragraph) is too sparse to form a core; it still stands apart
    # from its neighbours by blank rows
    for a, b in _runs(weak):
        if b - a >= max(3, 0.5 * med) and not any(a < y1 and y0 < b for y0, y1 in lines):
            lines.append((a, b))
    lines.sort()
    ox, oy = pix.x / _ZOOM, pix.y / _ZOOM  # page position of the pixmap's top-left corner
    out = []
    for a, b in lines:
        cols = np.flatnonzero(ink[a:b].any(axis=0))
        out.append(pymupdf.Rect(ox + cols[0] / _ZOOM, oy + a / _ZOOM, ox + (cols[-1] + 1) / _ZOOM, oy + b / _ZOOM))
    return out


def _split(text: str, widths: list[float]) -> list[str]:
    """Spread text over len(widths) lines, each getting a share of the words proportional to its width."""
    rows = [r.strip() for r in text.splitlines() if r.strip()]
    if len(rows) == len(widths):  # the model kept the line breaks (tables, short blocks): use them
        return rows
    words = text.split()
    total = sum(len(w) + 1 for w in words)
    ends = np.cumsum(widths) / sum(widths) * total  # where each line should end, in characters
    out: list[list[str]] = [[] for _ in widths]
    pos, k = 0, 0
    for w in words:
        mid = pos + (len(w) + 1) / 2
        while k < len(widths) - 1 and mid > ends[k]:
            k += 1
        out[k].append(w)
        pos += len(w) + 1
    return [" ".join(ws) for ws in out]


def _write_lines(page: pymupdf.Page, lines: list[pymupdf.Rect], text: str, ocg: int) -> None:
    """One invisible line of text per printed line, sized to its height and stretched to its width."""
    font = _font(text)
    name = "helv" if font is _fonts.get("helv") else "china-s"
    size = float(np.median([r.height for r in lines])) / _INK_EM  # one size per region, like the print
    for rect, line in zip(lines, _split(text, [r.width for r in lines])):
        if not line:
            continue
        width = font.text_length(line, fontsize=size)
        if width <= 0:
            continue
        origin = pymupdf.Point(rect.x0, rect.y0 + _ASCENT * size)
        stretch = min(4.0, max(0.25, rect.width / width))
        page.insert_text(origin, line, fontsize=size, fontname=name, render_mode=3, oc=ocg,
                         morph=(origin, pymupdf.Matrix(stretch, 1)))


def _write(page: pymupdf.Page, rect: pymupdf.Rect, text: str, ocg: int) -> None:
    """Fallback without line positions: the largest font size at which the text fits the region."""
    font = _font(text)
    best = None
    for size in _SIZES:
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
            if rect.is_empty:
                continue
            lines = [] if page.rotation else _lines(page, rect)
            if lines:
                _write_lines(page, lines, text.replace("\t", " "), ocg)
            else:
                if page.rotation:
                    rect = (rect * page.derotation_matrix).normalize()
                _write(page, rect, text, ocg)

    buf = io.BytesIO()
    doc.save(buf, garbage=3, deflate=True)
    doc.close()
    return buf.getvalue()
