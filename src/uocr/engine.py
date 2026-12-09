"""PaddleOCR-VL-1.8 inference with token-level streaming."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

import torch
from PIL import Image
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForImageTextToText,
    AutoModelForObjectDetection,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
    TextStreamer,
)

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.8"
LAYOUT_ID = "PaddlePaddle/PP-DocLayoutV4_safetensors"  # the layout stage of the PaddleOCR-VL-1.8 pipeline

# Prompts defined by the model card.
TASKS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
}

MAX_PIXELS = 1280 * 28 * 28   # upper bound for the vision encoder input, per model card
MAX_NEW_TOKENS = 4096         # per page


# Layout labels -> what to do with the region.
FIGURES = {"image", "chart"}                       # cropped and kept as pictures
SKIP = {"header", "header_image", "footer", "footer_image", "number", "aside_text",
        "inline_formula", "formula_number", "seal"}  # page furniture / duplicates of surrounding text
STYLE = {                                          # label -> display style (everything else: "text")
    "doc_title": "title", "paragraph_title": "heading",
    "figure_title": "caption", "vision_footnote": "caption",
    "table": "table", "display_formula": "formula",
}
TASK_FOR = {"table": "table", "display_formula": "formula"}  # everything else is read with "ocr"


@dataclass
class Region:
    label: str
    box: tuple[int, int, int, int]
    score: float

    @property
    def is_figure(self) -> bool:
        return self.label in FIGURES

    @property
    def style(self) -> str:
        return STYLE.get(self.label, "text")

    @property
    def task(self) -> str:
        return TASK_FOR.get(self.label, "ocr")


class Cancelled(Exception):
    pass


class _Cancel(StoppingCriteria):
    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return self.event.is_set()


class _LoopGuard(StoppingCriteria):
    """Stops generation that has degenerated into repeating the same few tokens forever (small VLMs
    do this on dotted leaders, empty table cells, noise). Without it such a region runs to
    MAX_NEW_TOKENS, which takes minutes. Fires when the last SPAN tokens are periodic."""
    SPAN, MAX_PERIOD, EVERY = 384, 128, 32

    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.calls = 0
        self.fired = False

    def __call__(self, input_ids, scores, **kwargs):
        self.calls += 1
        if self.calls % self.EVERY or input_ids.shape[1] - self.prompt_len < self.SPAN:
            return False
        tail = input_ids[0, -self.SPAN:].tolist()
        self.fired = any(tail[p:] == tail[:-p] for p in range(1, self.MAX_PERIOD + 1))
        return self.fired


class _Streamer(TextStreamer):
    """TextStreamer that hands decoded text to a callback instead of printing."""

    def __init__(self, tokenizer, on_text: Callable[[str], None], on_token: Callable[[], None]):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self._on_text = on_text
        self._on_token = on_token

    def put(self, value):
        super().put(value)
        self._on_token()

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if text:
            self._on_text(text)


class Engine:
    def __init__(self, model_id: str = MODEL_ID, backend: str = "rocm"):
        self.model_id = model_id
        self.backend = backend
        self.model = None
        self.processor = None
        self.layout = None
        self.layout_proc = None
        self.device = "cuda"  # torch's ROCm build exposes HIP through the cuda API
        self.dtype = torch.bfloat16

    def hardware(self) -> dict:
        if not torch.cuda.is_available():
            return {"backend": self.backend, "device": None}
        free, total = torch.cuda.mem_get_info()
        return {
            "backend": self.backend,
            "device": torch.cuda.get_device_name(0),
            "memory_total_gb": round(total / 2**30, 1),
            "memory_free_gb": round(free / 2**30, 1),
            "dtype": str(self.dtype).replace("torch.", ""),
        }

    def load(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"torch {torch.__version__} sees no GPU. "
                f"Expected a {self.backend} device; check the driver / HSA_OVERRIDE_GFX_VERSION."
            )
        if not torch.cuda.is_bf16_supported():
            self.dtype = torch.float16
        self.layout_proc = AutoImageProcessor.from_pretrained(LAYOUT_ID)
        self.layout = AutoModelForObjectDetection.from_pretrained(LAYOUT_ID).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(self.model_id, config=_untied_config(self.model_id),
                                                        dtype=self.dtype)
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[Region]:
        """Regions of a page in reading order (PP-DocLayoutV4)."""
        inp = self.layout_proc(images=image, return_tensors="pt").to(self.device)
        out = self.layout(**inp)
        res = self.layout_proc.post_process_object_detection(
            out, threshold=0.5, target_sizes=[image.size[::-1]])[0]
        W, H = image.size
        items = []
        for order, score, label, box in zip(
                res["order_seq"].tolist(), res["scores"].tolist(), res["labels"].tolist(), res["boxes"].tolist()):
            x0, y0, x1, y1 = (max(0, int(box[0])), max(0, int(box[1])),
                              min(W, int(box[2])), min(H, int(box[3])))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                items.append((order, Region(self.layout.config.id2label[label], (x0, y0, x1, y1), score)))
        regions = [r for _, r in sorted(items, key=lambda t: t[0])]
        # a "chart" inside an "image" (or the reverse) is one figure, keep the larger box
        figs = [r for r in regions if r.is_figure]
        drop = {id(a) for i, a in enumerate(figs) for j, b in enumerate(figs)
                if i != j and _inside(a.box, b.box) and (_area(a.box) < _area(b.box) or (_area(a.box) == _area(b.box) and i > j))}
        kept = [r for r in regions if id(r) not in drop]
        # text printed inside a figure (axis labels, legends) belongs to the picture, not the transcript
        kept_figs = [r for r in kept if r.is_figure]
        kept = [r for r in kept if r.is_figure or not any(_inside(r.box, f.box) for f in kept_figs)]
        return _dedupe_text(kept)

    @torch.inference_mode()
    def read_page(
        self,
        image: Image.Image,
        task: str,
        on_text: Callable[[str], None],
        on_token: Callable[[], None],
        cancel: threading.Event,
    ) -> None:
        proc = self.processor
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": TASKS[task]},
            ],
        }]
        inputs = proc.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": {
                "shortest_edge": proc.image_processor.size["shortest_edge"],
                "longest_edge": MAX_PIXELS,
            }}},
        ).to(self.model.device)
        streamer = _Streamer(proc.tokenizer, on_text, on_token)
        guard = _LoopGuard(inputs["input_ids"].shape[1])
        self.model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,  # the checkpoint config ships use_cache=false: every token re-ran the whole sequence
            streamer=streamer,
            stopping_criteria=StoppingCriteriaList([_Cancel(cancel), guard]),
        )
        if cancel.is_set():
            raise Cancelled()
        if guard.fired:
            on_text(" […]")  # mark the cut-off so the reader knows text was dropped


def _untied_config(model_id: str):
    """The checkpoint config asks to share the input embeddings with the output layer, but the
    checkpoint stores two different matrices. transformers then loads both as stored (correct) and
    warns on every start; declaring them untied gives the same model without the warning."""
    config = AutoConfig.from_pretrained(model_id)
    config.tie_word_embeddings = False
    if getattr(config, "text_config", None) is not None:
        config.text_config.tie_word_embeddings = False
    return config


def _inside(a, b, tol: float = 0.85) -> bool:
    """True when box a lies (mostly) inside box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return area > 0 and ix * iy / area >= tol


def _area(b) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _dedupe_text(regions: list[Region]) -> list[Region]:
    """The detector often reports the same text twice (e.g. as `text` and `reference_content` on one
    box) or both a container (`reference`) and every entry inside it. Reading all of them duplicates
    the output, so keep one reading of each piece of text."""
    def plain(r: Region) -> bool:
        return not r.is_figure and r.label not in SKIP

    dropped: set[int] = set()
    # 1) same box reported more than once: keep the most confident
    cands = [r for r in regions if plain(r)]
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            if id(a) in dropped or id(b) in dropped:
                continue
            if _iou(a.box, b.box) >= 0.7:
                # prefer a structured reading (table, formula) of the same box, else the more confident
                ka = (a.label in TASK_FOR, a.score)
                kb = (b.label in TASK_FOR, b.score)
                dropped.add(id(b if ka >= kb else a))
    # 2) a region that contains others, largest first
    live = [r for r in cands if id(r) not in dropped]
    for a in sorted(live, key=lambda r: -_area(r.box)):
        if id(a) in dropped:
            continue
        inner = [b for b in regions
                 if b is not a and id(b) not in dropped and b.label not in SKIP and _inside(b.box, a.box)]
        if not inner:
            continue
        if a.label in TASK_FOR or all(plain(b) and b.style == a.style for b in inner):
            # a table / formula with cells or lines detected inside, or a plain block with its own
            # lines/entries: read the container once (a table must stay one table)
            dropped.update(id(b) for b in inner if plain(b))
        else:
            dropped.add(id(a))                     # it wraps a figure/table/formula/heading: read those separately
    return [r for r in regions if id(r) not in dropped]
