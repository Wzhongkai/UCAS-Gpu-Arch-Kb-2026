"""Build offline dense vector index (rag_index.npz + rag_books.json) for knowledge.sqlite3 + books/ PDFs/MDs."""
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" if (ROOT / "data").is_dir() else ROOT
DB_PATH = DATA_DIR / "knowledge.sqlite3"
BOOKS_DIR = ROOT / "books"
EMB_MODEL = ROOT / "models" / "embeddings" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
INDEX_NPZ = DATA_DIR / "rag_index.npz"
INDEX_META = DATA_DIR / "rag_index.meta.json"
BOOKS_JSON = DATA_DIR / "rag_books.json"
HOST = "127.0.0.1"


def find_llama_server(prefer_gpu=True):
    env_path = os.environ.get("LLAMA_SERVER_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return Path(env_path), False
    if sys.platform == "win32":
        vk = ROOT / "models" / "runtime-vulkan" / "llama-server.exe"
        cpu = ROOT / "models" / "runtime" / "llama-server.exe"
        if prefer_gpu and vk.is_file():
            return vk, True
        if vk.is_file():
            return vk, False
        if cpu.is_file():
            return cpu, False
        raise FileNotFoundError("llama-server.exe not found in models/runtime-vulkan or models/runtime")
    for cand in (
        ROOT / "models" / "runtime" / "llama-server",
        Path("/opt/homebrew/bin/llama-server"),
        Path("/usr/local/bin/llama-server"),
    ):
        if cand.is_file():
            return cand, False
    found = shutil.which("llama-server")
    if found:
        return Path(found), False
    raise FileNotFoundError("llama-server not found (macOS: brew install llama.cpp)")


def db_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_doc_text(item_id, kind, chapter_name, title, body, info: dict) -> str:
    parts = []
    if chapter_name:
        parts.append(chapter_name)
    if title:
        parts.append(title)
    if info.get("study_note"):
        parts.append("笔记：" + info["study_note"])
    if info.get("q"):
        parts.append("题干：" + info["q"])
    if info.get("opts") and kind == "考点":
        ans = info.get("answer", "")
        neg = bool(info.get("negative"))
        facts = [t for l, t in zip("ABCDEFGH", info["opts"]) if (l in ans) != neg]
        if facts and not neg:
            parts.append("要点：" + "；".join(facts))
    if body:
        parts.append(" ".join(body.split()))
    if info.get("extra"):
        parts.append("图中文字：" + " ".join(info["extra"].split()))
    text = "\n".join(p for p in parts if p).strip()
    return text[:1000]


def load_db_documents():
    conn = sqlite3.connect(DB_PATH)
    meta = json.loads(conn.execute("select data from meta").fetchone()[0])
    chapters = meta.get("chapters", [])
    rows = conn.execute("select * from items").fetchall()
    conn.close()
    ids = []
    texts = []
    for item_id, kind, c, title, body, source, extra_json in rows:
        info = json.loads(extra_json) if extra_json else {}
        chap = chapters[c] if isinstance(c, int) and 0 <= c < len(chapters) else ""
        ids.append(item_id)
        texts.append(build_doc_text(item_id, kind, chap, title, body, info))
    return ids, texts


def _clean_book_text(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _chunk_text(text: str, chunk_size=900, overlap=120):
    text = _clean_book_text(text)
    if len(text) < 60:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    pos = 0
    while pos < len(text):
        end = min(len(text), pos + chunk_size)
        if end < len(text):
            # Prefer breaking on paragraph or sentence boundary
            cut = max(text.rfind("\n", pos + int(chunk_size * 0.6), end), text.rfind(". ", pos + int(chunk_size * 0.6), end), text.rfind("。", pos + int(chunk_size * 0.6), end))
            if cut > pos:
                end = cut + 1
        frag = text[pos:end].strip()
        if len(frag) >= 60:
            chunks.append(frag)
        if end >= len(text):
            break
        pos = max(end - overlap, pos + 200)
    return chunks


def _extract_epub_sections(path: Path):
    """Extract clean (section_title, text) pairs from an EPUB file using stdlib zipfile + html.parser."""
    import zipfile
    from html.parser import HTMLParser
    import xml.etree.ElementTree as ET

    class _TextExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.parts = []
            self.skip = 0
            self.title = ""
            self.in_h = False

        def handle_starttag(self, tag, attrs):
            t = tag.lower()
            if t in ("script", "style", "head", "nav"):
                self.skip += 1
            elif t in ("h1", "h2", "h3") and not self.title:
                self.in_h = True
            elif t in ("p", "div", "br", "li", "tr", "pre", "h1", "h2", "h3", "h4"):
                self.parts.append("\n")

        def handle_endtag(self, tag):
            t = tag.lower()
            if t in ("script", "style", "head", "nav") and self.skip > 0:
                self.skip -= 1
            elif t in ("h1", "h2", "h3"):
                self.in_h = False

        def handle_data(self, data):
            if self.skip:
                return
            if self.in_h and not self.title:
                s = data.strip()
                if s:
                    self.title = s[:80]
            self.parts.append(data)

    sections = []
    with zipfile.ZipFile(path) as zf:
        # Follow OPF spine order when available
        ordered_files = []
        try:
            container = ET.fromstring(zf.read("META-INF/container.xml"))
            rootfile = container.find(".//{*}rootfile")
            opf_path = rootfile.attrib["full-path"]
            opf_dir = str(Path(opf_path).parent).replace("\\", "/")
            if opf_dir == ".":
                opf_dir = ""
            opf = ET.fromstring(zf.read(opf_path))
            manifest = {
                el.attrib["id"]: el.attrib["href"]
                for el in opf.findall(".//{*}manifest/{*}item")
                if "id" in el.attrib and "href" in el.attrib
            }
            for itemref in opf.findall(".//{*}spine/{*}itemref"):
                href = manifest.get(itemref.attrib.get("idref", ""), "")
                if href:
                    full = f"{opf_dir}/{href}" if opf_dir else href
                    ordered_files.append(full)
        except Exception:
            pass

        if not ordered_files:
            ordered_files = sorted(
                n for n in zf.namelist()
                if n.lower().endswith((".xhtml", ".html", ".htm"))
            )

        for idx, name in enumerate(ordered_files, 1):
            if name not in zf.namelist():
                continue
            raw_html = zf.read(name).decode("utf8", errors="ignore")
            parser = _TextExtractor()
            parser.feed(raw_html)
            text = _clean_book_text("".join(parser.parts))
            if len(text) < 120:
                continue
            low = (parser.title + " " + Path(name).stem).lower()
            if any(k in low for k in ("cover", "copyright", "dedication", "toc", "contents", "index", "frontmatter")):
                if len(text) < 2500:
                    continue
            sec_title = parser.title or f"节{idx}"
            sections.append((sec_title, text))
    return sections


def load_book_documents():
    """Parse all PDF / EPUB / MD / TXT files in books/ into RAG chunks (external reference books)."""
    if not BOOKS_DIR.is_dir():
        return [], [], {}
    try:
        import pymupdf
    except ImportError:
        pymupdf = None

    ids = []
    texts = []
    book_records = {}
    book_files = sorted(
        p for p in BOOKS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".pdf", ".epub", ".md", ".txt") and not p.name.startswith(".")
    )
    for b_idx, path in enumerate(book_files, 1):
        bname = path.stem.replace("_", " ")
        chunk_idx = 0
        ext = path.suffix.lower()
        if ext == ".pdf":
            if pymupdf is None:
                print(f"[build_rag] Skipping PDF (pymupdf missing): {path.name}", flush=True)
                continue
            doc = pymupdf.open(path)
            for pno in range(len(doc)):
                raw = doc[pno].get_text("text") or ""
                if len(raw.strip()) < 80 or raw.count("....") > 6:
                    continue
                for frag in _chunk_text(raw, chunk_size=900, overlap=120):
                    chunk_idx += 1
                    cid = f"book{b_idx}-{chunk_idx}"
                    title = f"{bname} · P{pno+1}"
                    ids.append(cid)
                    texts.append(f"{title}\n{frag}"[:1000])
                    book_records[cid] = {
                        "id": cid,
                        "kind": "参考书",
                        "c": 0,
                        "p": pno + 1,
                        "title": title,
                        "source": f"参考书 · {path.name} P{pno+1}",
                        "body": frag,
                    }
            doc.close()
        elif ext == ".epub":
            for sec_idx, (sec_title, sec_text) in enumerate(_extract_epub_sections(path), 1):
                for frag in _chunk_text(sec_text, chunk_size=900, overlap=120):
                    chunk_idx += 1
                    cid = f"book{b_idx}-{chunk_idx}"
                    title = f"{bname} · {sec_title}"[:90]
                    ids.append(cid)
                    texts.append(f"{title}\n{frag}"[:1000])
                    book_records[cid] = {
                        "id": cid,
                        "kind": "参考书",
                        "c": 0,
                        "p": sec_idx,
                        "title": title,
                        "source": f"参考书 · {path.name} ({sec_title})",
                        "body": frag,
                    }
        else:
            raw = path.read_text(encoding="utf8", errors="ignore")
            for frag in _chunk_text(raw, chunk_size=900, overlap=120):
                chunk_idx += 1
                cid = f"book{b_idx}-{chunk_idx}"
                title = f"{bname} · 片段{chunk_idx}"
                ids.append(cid)
                texts.append(f"{title}\n{frag}"[:1000])
                book_records[cid] = {
                    "id": cid,
                    "kind": "参考书",
                    "c": 0,
                    "p": chunk_idx,
                    "title": title,
                    "source": f"参考书 · {path.name}",
                    "body": frag,
                }
        print(f"[build_rag] Parsed book '{path.name}': {chunk_idx} chunks", flush=True)
    return ids, texts, book_records


class EmbeddingServer:
    def __init__(self, use_gpu=False):
        self.use_gpu = use_gpu
        self.token = secrets.token_hex(16)
        self.port = 0
        self.proc = None
        self.devnull = None

    def start(self):
        if not EMB_MODEL.is_file():
            raise FileNotFoundError(f"Embedding model missing: {EMB_MODEL}")
        exe, has_vk = find_llama_server(prefer_gpu=self.use_gpu)
        with socket.socket() as s:
            s.bind((HOST, 0))
            self.port = s.getsockname()[1]
        cmd = [
            str(exe),
            "--host", HOST,
            "--port", str(self.port),
            "--api-key", self.token,
            "--no-webui",
            "-m", str(EMB_MODEL.resolve()),
            "--embedding",
            "--pooling", "last",
            "-c", "4096",
            "-b", "4096",
            "-ub", "4096",
            "-np", "1",
        ]
        if self.use_gpu and has_vk:
            cmd += ["--device", "Vulkan0", "-ngl", "99"]
        else:
            threads = min(8, max(2, (os.cpu_count() or 8) // 2))
            cmd += ["-ngl", "0", "-t", str(threads), "-tb", str(min(12, threads + 2))]
        self.devnull = open(os.devnull, "wb")
        env = os.environ.copy()
        if sys.platform.startswith("linux"):
            ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{exe.parent}:{ld}" if ld else str(exe.parent)
        popen_kw = dict(stdin=subprocess.DEVNULL, stdout=self.devnull, stderr=self.devnull, cwd=exe.parent, env=env)
        if sys.platform == "win32":
            popen_kw["creationflags"] = 0x08000000
        self.proc = subprocess.Popen(cmd, **popen_kw)
        for _ in range(300):
            if self.proc.poll() is not None:
                raise RuntimeError("Embedding llama-server exited unexpectedly.")
            try:
                self._req("GET", "/health", timeout=1)
                return
            except Exception:
                time.sleep(0.2)
        raise RuntimeError("Embedding server startup timed out.")

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if self.devnull:
            self.devnull.close()
            self.devnull = None

    def _req(self, method, path, data=None, timeout=180):
        h = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        try:
            headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.token}
            body = json.dumps(data, ensure_ascii=False).encode("utf8") if data is not None else None
            h.request(method, path, body, headers)
            r = h.getresponse()
            raw = r.read(16 * 1024 * 1024)
            if r.status != 200:
                raise RuntimeError(f"Embedding HTTP {r.status}: {raw[:240]}")
            return json.loads(raw)
        finally:
            h.close()

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        res = self._req("POST", "/v1/embeddings", {"input": texts}, timeout=180)
        data = sorted(res["data"], key=lambda x: x["index"])
        arr = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


def build(use_gpu=False, batch_size=6):
    t0 = time.monotonic()
    db_ids, db_texts = load_db_documents()
    bk_ids, bk_texts, book_records = load_book_documents()
    ids = db_ids + bk_ids
    texts = db_texts + bk_texts
    print(f"[build_rag] Total docs={len(ids)} (DB={len(db_ids)}, Books={len(bk_ids)}) | use_gpu={use_gpu}", flush=True)

    srv = EmbeddingServer(use_gpu=use_gpu)
    srv.start()
    print(f"[build_rag] Embedding server ready on port {srv.port}", flush=True)
    vecs = []
    try:
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            try:
                emb = srv.embed_batch(chunk)
            except Exception:
                emb = np.vstack([srv.embed_batch([t[:600]]) for t in chunk])
            vecs.append(emb)
            done = min(len(texts), i + batch_size)
            if done % 300 < batch_size or done == len(texts):
                el = time.monotonic() - t0
                rate = done / max(el, 0.01)
                eta = (len(texts) - done) / max(rate, 0.001)
                print(f"[build_rag] Embedded {done}/{len(texts)} ({done*100/len(texts):.1f}%) | elapsed={el:.1f}s | eta={eta:.0f}s", flush=True)
    finally:
        srv.close()

    mat = np.vstack(vecs).astype(np.float16)
    np.savez_compressed(INDEX_NPZ, vectors=mat)
    BOOKS_JSON.write_text(json.dumps(book_records, ensure_ascii=False), encoding="utf8")
    meta = {
        "model": EMB_MODEL.name,
        "count": len(ids),
        "db_count": len(db_ids),
        "book_count": len(bk_ids),
        "dim": int(mat.shape[1]),
        "db_sha256": db_sha256(DB_PATH),
        "db_size": DB_PATH.stat().st_size,
        "books": sorted(p.name for p in BOOKS_DIR.iterdir() if p.is_file()) if BOOKS_DIR.is_dir() else [],
        "ids": ids,
    }
    INDEX_META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
    print(f"[build_rag] Done! {INDEX_NPZ.name}={INDEX_NPZ.stat().st_size:,} bytes, shape={mat.shape}, time={time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    use_gpu = "--gpu" in sys.argv
    build(use_gpu=use_gpu)
