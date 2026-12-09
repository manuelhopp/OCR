const $ = (id) => document.getElementById(id);
const drop = $("drop"), fileInput = $("file"), sheet = $("sheet");
let controller = null, pages = [], current = null, lastName = "transcript";
let followTail = true, figCount = 0, jobId = null;

// ---------- server status ----------
async function poll() {
  try {
    const s = await (await fetch("/api/status")).json();
    if (s.model) $("model").textContent = s.model.split("/").pop();
    const h = s.hardware;
    $("hw").textContent = h && h.device ? `${h.device} · ${s.backend} · ${h.dtype}` : `${s.backend}`;
    if (s.status === "ready") { if (!controller) setState(""); return; }
    if (s.status === "error") { setState(s.error, "err"); return; }
    if (!controller) setState("Loading models… you can already drop a document. The first start downloads about 2 GB.", "busy");
  } catch { setState("Server not reachable", "err"); }
  setTimeout(poll, 1500);
}
function setState(t, kind = "") { const e = $("state"); e.textContent = t; e.dataset.kind = kind; }

// ---------- file intake ----------
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", (e) => { if (!drop.contains(e.relatedTarget)) drop.classList.remove("over"); });
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("over");
  const f = e.dataTransfer.files[0]; if (f) start(f);
});
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener("change", () => { if (fileInput.files[0]) start(fileInput.files[0]); fileInput.value = ""; });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => { if (!drop.contains(e.target)) e.preventDefault(); });

// ---------- scrolling: follow the stream until the reader scrolls by hand ----------
// Following pauses when the newest text scrolls out of view and resumes once it is back in view.
function tailVisible() {
  if (!current) return true;
  const t = current.body.lastElementChild || current.el.firstElementChild;   // newest block, or the page heading
  const s = sheet.getBoundingClientRect(), r = t.getBoundingClientRect();
  return r.bottom <= s.bottom + 48 && r.bottom >= s.top;
}
sheet.addEventListener("scroll", () => { if (controller) followTail = tailVisible(); }, { passive: true });
function follow(el, tail) {
  if (!followTail) return;
  const s = sheet.getBoundingClientRect();
  if (!tail) { sheet.scrollTop += el.getBoundingClientRect().top - s.top - 16; return; }   // new page: top of view
  const over = tail.getBoundingClientRect().bottom - s.bottom + 40;
  if (over > 0) sheet.scrollTop += over;                                                  // keep the newest text visible
}

// ---------- page / block / figure elements ----------
function addPage(n, total, preview, regions) {
  endBlock();
  const el = document.createElement("section");
  el.className = "page";
  const h = document.createElement("h2");
  h.textContent = total > 1 ? `Page ${n} of ${total}` : "Page 1";
  const cols = document.createElement("div");
  cols.className = "cols";
  const fig = document.createElement("figure");
  fig.className = "shot";
  const wrap = document.createElement("div");
  wrap.className = "shot-wrap";
  const img = document.createElement("img");
  img.src = preview; img.alt = `Original, page ${n}`;
  wrap.appendChild(img);
  const boxes = (regions || []).map((r) => {
    const b = document.createElement("i");
    b.className = "box" + (r.fig ? " fig" : "");
    b.style.cssText = `left:${r.box[0] * 100}%;top:${r.box[1] * 100}%;width:${(r.box[2] - r.box[0]) * 100}%;height:${(r.box[3] - r.box[1]) * 100}%`;
    wrap.appendChild(b);
    return b;
  });
  fig.appendChild(wrap);
  const body = document.createElement("div");
  body.className = "body";
  cols.append(fig, body);
  el.append(h, cols);
  sheet.appendChild(el);
  current = { n, el, body, boxes, items: [], block: null, activeBox: null };
  pages.push(current);
  follow(el, null);
}

function setActive(i) {
  if (current.activeBox) current.activeBox.classList.remove("active");
  current.activeBox = current.boxes[i] || null;
  if (current.activeBox) current.activeBox.classList.add("active");
}

const TAGS = { title: "h3", heading: "h4", caption: "p", table: "div", formula: "div", text: "p" };
function startBlock(style) {
  endBlock();
  const el = document.createElement(TAGS[style] || "p");
  el.className = `blk ${style} live`;
  const node = document.createTextNode("");
  el.appendChild(node);
  current.body.appendChild(el);
  const item = { type: "text", style, text: "" };
  current.items.push(item);
  current.block = { el, node, item };
}
function endBlock() {
  const b = current && current.block;
  if (!b) return;
  b.el.classList.remove("live");
  if (b.item.style === "table" && /^\s*<table/i.test(b.item.text)) {
    const t = safeTable(b.item.text);
    if (t) b.el.replaceChildren(t);
  }
  if (!b.item.text.trim()) { b.el.remove(); current.items.pop(); }
  current.block = null;
}
function safeTable(html) {   // rebuild only table structure + text from model output, never inject raw HTML
  const doc = new DOMParser().parseFromString(html, "text/html");
  const src = doc.querySelector("table"); if (!src) return null;
  const ok = new Set(["TABLE", "THEAD", "TBODY", "TFOOT", "TR", "TH", "TD"]);
  const copy = (n) => {
    if (n.nodeType === 3) return document.createTextNode(n.textContent);
    if (n.nodeType !== 1 || !ok.has(n.tagName)) return null;
    const e = document.createElement(n.tagName.toLowerCase());
    for (const a of ["colspan", "rowspan"]) if (n.hasAttribute(a) && /^\d{1,3}$/.test(n.getAttribute(a))) e.setAttribute(a, n.getAttribute(a));
    n.childNodes.forEach((c) => { const k = copy(c); if (k) e.appendChild(k); });
    return e;
  };
  return copy(src);
}

function addFigure(d) {
  endBlock();
  figCount++; $("fg").textContent = figCount;
  const idx = current.items.filter((i) => i.type === "figure").length + 1;
  const name = `page-${String(current.n).padStart(2, "0")}-fig-${idx}.${d.src.startsWith("data:image/png") ? "png" : "jpg"}`;
  const f = document.createElement("figure");
  f.className = "fig";
  const img = document.createElement("img");
  img.src = d.src; img.alt = `Figure from page ${current.n}`;
  const cap = document.createElement("figcaption");
  const a = document.createElement("a");
  a.href = d.src; a.download = name; a.textContent = "Save image";
  cap.append(`${d.label === "chart" ? "Plot" : "Image"} · ${d.w}×${d.h} · `, a);
  f.append(img, cap);
  current.body.appendChild(f);
  current.items.push({ type: "figure", src: d.src, name });
}

// ---------- transcription ----------
async function start(file) {
  if (controller) controller.abort();
  pages = []; current = null; followTail = true; figCount = 0; jobId = null;
  $("savepdf").disabled = true;
  sheet.replaceChildren();
  lastName = file.name.replace(/\.[^.]+$/, "") || "transcript";
  $("job").hidden = false; $("fname").textContent = file.name;
  for (const id of ["pg", "tk", "sp", "tm"]) $(id).textContent = "–";
  $("fg").textContent = "0";
  $("bar").style.width = "0";
  $("copy").disabled = $("save").disabled = true;
  $("stop").hidden = false;
  setState("Preparing the document…", "busy");

  const fd = new FormData();
  fd.append("file", file);
  controller = new AbortController();
  const mine = controller;
  let total = 1;

  try {
    const res = await fetch("/api/transcribe", { method: "POST", body: fd, signal: mine.signal });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = /^event: (.*)$/m.exec(raw)?.[1], data = JSON.parse(/^data: (.*)$/m.exec(raw)?.[1] || "{}");
        if (controller !== mine) break;   // replaced by a newer document
        if (ev === "meta") { total = data.pages; jobId = data.job; }
        else if (ev === "page") {
          addPage(data.index + 1, total, data.preview, data.regions);
          $("pg").textContent = `${data.index + 1} / ${total}`;
          $("bar").style.width = `${(data.index / total) * 100}%`;
          setState(total > 1 ? `Reading page ${data.index + 1} of ${total}` : "Reading the page", "busy");
        } else if (ev === "status") setState(data.text, "busy");
        else if (ev === "region") setActive(data.index);
        else if (ev === "block") startBlock(data.style);
        else if (ev === "figure") { setActive(data.region); addFigure(data); $("copy").disabled = $("save").disabled = false; follow(current.el, current.body.lastElementChild); }
        else if (ev === "text") {
          if (!current.block) startBlock("text");
          const b = current.block;
          b.item.text += data.text; b.node.appendData(data.text);
          $("tk").textContent = data.tokens;
          if (data.rate) $("sp").textContent = `${data.rate} t/s`;
          $("tm").textContent = fmt(data.elapsed);
          $("copy").disabled = $("save").disabled = false;
          follow(current.el, b.el);
        } else if (ev === "done") {
          $("bar").style.width = "100%"; $("tm").textContent = fmt(data.elapsed);
          setState(`Done in ${fmt(data.elapsed)}`, "done");
        } else if (ev === "cancelled") setState("Stopped");
        else if (ev === "error") setState(data.message, "err");
      }
    }
  } catch (e) {
    // a newer document replaced this run: its page is already on screen, leave it alone
    if (controller === mine) setState(e.name === "AbortError" ? "Stopped" : e.message, e.name === "AbortError" ? "" : "err");
  } finally {
    if (controller === mine) {
      if (current) { endBlock(); setActive(-1); }
      controller = null; $("stop").hidden = true;
      updateSave();
    }
  }
}
function fmt(s) { s = Math.round(s); return s >= 60 ? `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`; }
$("stop").addEventListener("click", () => controller && controller.abort());

// ---------- export ----------
const hasFigures = () => pages.some((p) => p.items.some((i) => i.type === "figure"));
function updateSave() {
  const b = $("save"); b.textContent = hasFigures() ? "Save .zip" : "Save .md";
  b.disabled = $("copy").disabled = !pages.some((p) => p.items.length);
  $("savepdf").disabled = !(jobId && pages.some((p) => p.items.length));
}
function markdown() {
  return pages.map((p) => `<!-- page ${p.n} -->\n\n` + p.items.map((i) => {
    const t = (i.text || "").trim();
    if (i.type === "figure") return `![${i.name}](figures/${i.name})`;
    if (i.style === "title") return `# ${t}`;
    if (i.style === "heading") return `## ${t}`;
    if (i.style === "caption") return `*${t}*`;
    if (i.style === "formula") return `$$\n${t.replace(/^\\\[|\\\]$/g, "").trim()}\n$$`;
    return t;
  }).join("\n\n")).join("\n\n") + "\n";
}
$("copy").addEventListener("click", async () => {
  const b = $("copy"), md = markdown();
  let ok = false;
  try { await navigator.clipboard.writeText(md); ok = true; }
  catch {   // the clipboard API needs a secure origin (fails when opened via a LAN address)
    const t = document.createElement("textarea"); t.value = md; document.body.appendChild(t); t.select();
    try { ok = document.execCommand("copy"); } catch {} t.remove();
  }
  b.textContent = ok ? "Copied" : "Copy failed"; setTimeout(() => (b.textContent = "Copy"), 1500);
});
$("save").addEventListener("click", () => {
  const md = markdown();
  if (!hasFigures()) return download(new Blob([md], { type: "text/markdown" }), `${lastName}.md`);
  const files = [{ name: `${lastName}.md`, data: new TextEncoder().encode(md) }];
  for (const p of pages) for (const i of p.items) if (i.type === "figure") files.push({ name: `figures/${i.name}`, data: dataUrlBytes(i.src) });
  download(new Blob([zip(files)], { type: "application/zip" }), `${lastName}.zip`);
});
$("savepdf").addEventListener("click", () => {
  const a = document.createElement("a"); a.href = `/api/job/${jobId}/pdf`; a.download = `${lastName}-ocr.pdf`; a.click();
});
function download(blob, name) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function dataUrlBytes(u) { const b = atob(u.slice(u.indexOf(",") + 1)); return Uint8Array.from(b, (c) => c.charCodeAt(0)); }
// minimal store-only ZIP writer
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(d) { let c = 0xffffffff; for (let i = 0; i < d.length; i++) c = CRC[(c ^ d[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
function zip(files) {
  const enc = new TextEncoder(), parts = [], central = []; let off = 0;
  for (const f of files) {
    const name = enc.encode(f.name), crc = crc32(f.data), n = f.data.length;
    const h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true);
    h.setUint32(14, crc, true); h.setUint32(18, n, true); h.setUint32(22, n, true); h.setUint16(26, name.length, true);
    parts.push(new Uint8Array(h.buffer), name, f.data);
    const c = new DataView(new ArrayBuffer(46));
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(8, 0x0800, true);
    c.setUint32(16, crc, true); c.setUint32(20, n, true); c.setUint32(24, n, true); c.setUint16(28, name.length, true); c.setUint32(42, off, true);
    central.push(new Uint8Array(c.buffer), name);
    off += 30 + name.length + n;
  }
  const csize = central.reduce((a, p) => a + p.length, 0);
  const e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true);
  e.setUint32(12, csize, true); e.setUint32(16, off, true);
  return new Blob([...parts, ...central, new Uint8Array(e.buffer)]);
}

// ---------- original-page preview toggle (remembered) ----------
const prev = $("preview");
prev.checked = localStorage.getItem("uocr.preview") !== "0";
function applyPreview() { sheet.classList.toggle("no-preview", !prev.checked); localStorage.setItem("uocr.preview", prev.checked ? "1" : "0"); }
prev.addEventListener("change", applyPreview); applyPreview();

poll();
