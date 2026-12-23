"""Offline Hybrid RAG (Lexical + Qwen3-Embedding RRF + Slide-Window P+-1 + Anti-Contamination + 8K Context)."""
import atexit
import functools
import json
import re
import threading
from pathlib import Path

import numpy as np

import build_rag
import gemm_tool
import quant
import search

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" if (ROOT / "data").is_dir() else ROOT
INDEX_NPZ = DATA_DIR / "rag_index.npz"
INDEX_META = DATA_DIR / "rag_index.meta.json"
BOOKS_JSON = DATA_DIR / "rag_books.json"
QUERY_INSTRUCT = "Instruct: Given a GPU architecture, CUDA, OpenCL, or Triton exam question, retrieve the most relevant lecture slides, study notes, and reference book excerpts.\nQuery: "

_lock = threading.Lock()
_emb_srv = None
_vecs = None
_ids = None
_id_to_pos = None
_book_records = {}
_course_rows = None
_ready = False
_use_gpu_emb = False


def init(use_gpu_emb=False):
    global _course_rows, _vecs, _ids, _id_to_pos, _book_records, _ready, _use_gpu_emb
    _use_gpu_emb = use_gpu_emb
    if not INDEX_NPZ.is_file() or not INDEX_META.is_file():
        _ready = False
        return False
    meta = json.loads(INDEX_META.read_text(encoding="utf8"))
    arr = np.load(INDEX_NPZ)["vectors"].astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    _vecs = arr / norms
    _ids = meta["ids"]
    _id_to_pos = {k: i for i, k in enumerate(_ids)}
    _book_records = json.loads(BOOKS_JSON.read_text(encoding="utf8")) if BOOKS_JSON.is_file() else {}
    # Register book records in search.records so Web UI /api/item can open book citations cleanly
    for bid, bval in _book_records.items():
        if bid not in search.records:
            search.records[bid] = bval
    _course_rows = np.asarray([
        i for i, key in enumerate(_ids)
        if not ({"cuda_card", "cann_card"} & search.records.get(key, {}).keys())
    ], dtype=np.intp)
    _ready = True
    return True


def close():
    global _emb_srv
    with _lock:
        if _emb_srv is not None:
            _emb_srv.close()
            _emb_srv = None


atexit.register(close)


def _get_emb_server():
    global _emb_srv
    with _lock:
        if _emb_srv is None or (_emb_srv.proc and _emb_srv.proc.poll() is not None):
            srv = build_rag.EmbeddingServer(use_gpu=_use_gpu_emb)
            srv.start()
            _emb_srv = srv
        return _emb_srv


@functools.lru_cache(512)
def _embed_query(text: str):
    if not _ready:
        return None
    try:
        srv = _get_emb_server()
        q = (QUERY_INSTRUCT + text.strip())[:1400]
        return tuple(srv.embed_batch([q])[0].tolist())
    except Exception:
        return None


def dense_search(q: str, kind="", c=0, top_k=40, course_only=False):
    if not _ready or not q.strip():
        return []
    qv = _embed_query(q)
    if qv is None:
        return []
    scores = _vecs @ np.asarray(qv, dtype=np.float32)
    # Filter before top-k, so templates cannot evict course pages from the shortlist.
    if course_only:
        scores = scores[_course_rows]
    # Fast top candidates
    cand_k = min(len(scores), max(top_k * 3, 120))
    idx = np.argpartition(-scores, cand_k - 1)[:cand_k]
    idx = idx[np.argsort(-scores[idx])]
    out = []
    if course_only:
        idx = _course_rows[idx]
    for i in idx:
        item_id = _ids[int(i)]
        v = search.records.get(item_id)
        if not v or not search.allowed(v, kind, c):
            continue
        out.append((item_id, float(scores[int(i)])))
        if len(out) >= top_k:
            break
    return out


_lex_find = search.find


def hybrid_find(q: str, kind="", c=0, top_k=40, vec_weight=1.15, rrf_k=40, course_only=False):
    """Reciprocal Rank Fusion over existing lexical search.find + dense Qwen3 embeddings."""
    lex_hits = _lex_find(q, kind, c, course_only)
    if not _ready or not q.strip():
        return lex_hits
    # Preserve exact slide page lookup like "04:17"
    if re.fullmatch(r"(?:第)?(01?|0?[1-9]|10|11|13|14|2023|2025)(?:周)?\s*[:：pP页]\s*(\d{1,3})", q.strip()):
        return lex_hits

    vec_hits = dense_search(q, kind, c, top_k=top_k, course_only=course_only)
    if not vec_hits:
        return lex_hits

    fused = {}
    for rank, k in enumerate(lex_hits[:top_k]):
        fused[k] = fused.get(k, 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, (k, sim) in enumerate(vec_hits):
        # Prioritize course slides/notes while letting official reference books supplement cleanly
        v = search.records[k]
        if v["kind"] == "2025":
            mult = 0.72
        elif v.get("study_note"):
            mult = 1.08
        elif v["kind"] == "参考书":
            mult = 0.95
        else:
            mult = 1.0
        fused[k] = fused.get(k, 0.0) + (vec_weight * mult) / (rrf_k + rank + 1)

    # Keep exact stem hit at #1 if search.find placed an exact match on top
    ch = search.parse(q)
    stem_c = search.canon(ch["stem"] if ch else q)
    if lex_hits:
        top0 = search.records.get(lex_hits[0])
        if top0 and top0.get("q") and search.canon(top0["q"]) == stem_c:
            fused[lex_hits[0]] = fused.get(lex_hits[0], 0.0) + 10.0

    ranked = sorted(fused, key=lambda k: -fused[k])
    # Append remaining lexical hits beyond top_k
    seen = set(ranked)
    ranked.extend(k for k in lex_hits if k not in seen)
    return ranked


def _strip_old_letters(text: str) -> str:
    """Prevent example questions' A/B/C/D answer letters from contaminating the current question."""
    text = re.split(r"(?:参考)?答案\s*[：:]", text, maxsplit=1)[0]
    text = re.sub(r"(?:正确)?选项\s*[A-H](?:[、,，和与][A-H])*", "正确结论", text)
    return text.strip()


def material_rag(v, q, per_snippet=650, course_only=False):
    counts = search.course_counts if course_only else search.counts
    if v.get("study_note") and (
        v.get("topics")
        or search.parse(q)
        or v["id"] in ("c2-27", "c4-3", "c4-4", "c4-2", "c2-10", "c1-32", "c4-16", "c2-39", "c2-32", "c1-35")
    ):
        base = v["study_note"]
        raw = search.flat(v.get("body", ""))
        if raw and len(raw) > len(base) + 40:
            if len(base) + len(raw) + 6 <= per_snippet:
                return base + " 原文：" + raw
            if len(raw) <= per_snippet:
                return raw
            keys = set(search.terms(q))
            ix = max(
                range(0, len(raw), 200),
                key=lambda i: sum(counts.get(x, 0) for x in set(search.terms(raw[i : i + 600])) & keys),
            )
            win = max(420, per_snippet - len(base) - 8)
            return base + " 原文补充：" + raw[max(0, ix - 80) : max(0, ix - 80) + win]
        return base
    if v["kind"] == "考点":
        facts = [t for l, t in zip("ABCDEFGH", v["opts"]) if (l in v["answer"]) != v["negative"]]
        body = _strip_old_letters(v["body"])
        return (
            v["title"]
            + "。"
            + (
                ("例题条件：" + v["q"] + " ")
                if re.search(r"\d", body) and not re.search("cma|jetson|tegra|orin|thor", v["title"], re.I)
                else ""
            )
            + body
            + (" 要点：" + "，".join(facts) + "。" if facts and not v["negative"] else "")
        )
    if v.get("warn"):
        return "旧题核对说明：" + v["warn"]
    s = search.flat(v["body"])
    if v["kind"] in ("2025", "复习"):
        s = "往年题条件，仅供对照。" + _strip_old_letters(s)
    if v["kind"] == "录像":
        s = "自动转写需核对。" + s
    if len(s) < 60 and v.get("extra"):
        s += " 识图文字需复核：" + search.flat(v["extra"])
    if len(s) > per_snippet:
        keys = set(search.terms(q))
        ix = max(
            range(0, len(s), 200),
            key=lambda i: sum(counts.get(x, 0) for x in set(search.terms(s[i : i + 500])) & keys),
        )
        s = s[max(0, ix - 60) :]
    return s


def _neighbor_slides(item_id: str):
    """Return adjacent slide IDs (P-1, P+1) in the same chapter for multi-page PPT continuity."""
    m = re.fullmatch(r"p(\d+)-(\d+)", item_id)
    if not m:
        return []
    c, p = int(m.group(1)), int(m.group(2))
    if c >= 12:  # Skip past-exam pages
        return []
    out = []
    for dp in (1, -1):
        cand = f"p{c}-{p + dp}"
        if cand in search.records:
            out.append(cand)
    return out


def context_rag(q: str, c=0, max_refs=12, budget=4800, per_snippet=650, slide_window=True):
    """8K Hybrid RAG context assembly with RRF, per-option retrieval, and P+-1 slide window expansion."""
    ch = search.parse(q)
    # Explicit code questions have already gone through the template route.
    course_only = bool(ch)
    hits = hybrid_find(q, "", c, course_only=course_only) or hybrid_find(q, course_only=course_only)
    rule = search.solve(ch, hits)
    is_multi_q = bool(ch and ch["multiple"])
    # Leverage 8K context fully for multi-choice questions (4 options often span multiple slides/tables/book pages)
    if is_multi_q:
        max_refs = max(max_refs, 14)
        budget = max(budget, 6200)
        per_snippet = max(per_snippet, 1050)
    chosen = []

    def take(k):
        if k in search.records and k not in chosen and (not c or c == search.records[k]["c"] or (rule and rule.get("ref") == k)):
            chosen.append(k)

    sheet, calc = quant.describe(ch["stem"] if ch else q)
    if rule:
        take(rule.get("ref"))
    elif calc and sheet.get("why") and not (ch and ch["selectFalse"]):
        take(calc[3])

    gemm = gemm_tool.run(q, ch) if not rule else None
    if gemm:
        for key in gemm["refs"]:
            take(key)

    if not rule:
        for key in search.course_pages(ch["stem"] if ch else q, q):
            take(key)

    # Top hybrid hits first
    for k in hits[:4]:
        take(k)

    # Slide-window P+-1 neighbor expansion for top slide hits
    if slide_window:
        top_slides = [k for k in chosen[:4] if k.startswith("p")]
        for sk in top_slides[: (1 if is_multi_q else 2)]:
            for nb in _neighbor_slides(sk):
                if nb in hits[:30] or len(search.flat(search.records[nb]["body"])) >= 40:
                    take(nb)

    stem = ch["stem"] if ch else q
    # Per-option hybrid retrieval BEFORE topic_groups so every option A/B/C/D gets guaranteed evidence slots
    if ch:
        for o in ch["options"]:
            ot_terms = search.terms(o["text"])
            if len(ot_terms) < 2:
                continue
            # Full question q was already searched in hits[:4]; query option text directly when substantive to avoid stem dilution & halve embed cost
            opt_q = o["text"] if (is_multi_q and len(ot_terms) >= 3) else (stem + "\n" + o["text"])
            extra = hybrid_find(opt_q, "", c, top_k=10, course_only=course_only)
            added = 0
            for ek in extra[:6]:
                if search.records[ek]["kind"] != "2025" and ek not in chosen:
                    take(ek)
                    added += 1
                    if added >= 2:
                        break

    for group in search.topic_groups(stem):
        for k in group[:3]:
            if k in hits[:25]:
                take(k)

    for k in hits[:12]:
        if search.records[k]["kind"] == "考点":
            take(k)
    for k in hits[:10]:
        v = search.records[k]
        if v["kind"] == "考点" and v.get("links") and c in (0, v["c"]):
            dest = next((a for a in v["links"] if a in hits[:30]), v["links"][0])
            if c in (0, search.records[dest]["c"]):
                take(dest)
    for k in hits[:25]:
        take(k)

    refs = []
    ctx = []
    rem = budget
    old_count = 0
    book_count = 0
    # Dynamic reference-book cap: allow up to 9 book chunks when the question is textbook-centric (e.g. CANN book / PMPP / CUDA Guide)
    top6_books = sum(1 for k in hits[:6] if search.records.get(k, {}).get("kind") == "参考书")
    is_multi_q = bool(ch and ch["multiple"])
    if top6_books >= 3:
        max_books = 9 if is_multi_q else 7
    elif top6_books >= 1:
        max_books = 5 if is_multi_q else 4
    else:
        max_books = 4 if is_multi_q else 3
    seen = set()
    if rule:
        prefix = "本题按选项核对或公式验算得到结果。" + rule["answer"][:370]
        ctx.append(prefix)
        rem -= len(prefix) + 1
    elif sheet and calc and sheet.get("why") and not (ch and ch["selectFalse"]):
        prefix = "【本机公式参考】" + sheet["why"][:370] + " 仅为题干参数验算，未唯一确定选项。请核对单位、适用假设和每个选项的全部条件。"
        ctx.append(prefix)
        rem -= len(prefix) + 1

    for k in chosen:
        if rem < 60 or len(refs) >= max_refs:
            break
        v = search.records[k]
        old = v["kind"] == "2025"
        is_book = v["kind"] == "参考书" and not k.startswith("book9-")
        if old and old_count >= 1:
            continue
        if is_book and book_count >= max_books:
            continue
        text = material_rag(v, q, per_snippet=per_snippet, course_only=course_only)
        if is_book:
            text = f"【{v['title']}】" + text
        tag = f"[{len(refs)+1}] "
        length = min(per_snippet, rem - len(tag) - 1)
        if len(text) > length:
            frag = text[: length - 1]
            boundary = max(frag.rfind(p) for p in ("。", "！", "？", ". "))
            text = frag[: boundary + 1] if boundary > length * 0.55 else frag + "…"
        if len(text) < 12 or search.fold(text) in seen:
            continue
        seen.add(search.fold(text))
        piece = tag + text
        ctx.append(piece)
        rem -= len(piece) + 1
        refs.append(search.clipped(v))
        if old:
            old_count += 1
        if is_book:
            book_count += 1

    if ch:
        directive = (
            ("多选，逐个核对所有选项，不要漏选。" if ch["multiple"] else "单选，只选最恰当的一项。")
            + ("反向题，要选错误或不符合要求的项。" if ch["selectFalse"] else "按题干要求选择。")
        )
    else:
        directive = "普通提问，直接说明结论、条件和易错点，无需选项字母。"
    spec = dict(labels="".join(o["letter"] for o in ch["options"]), multi=ch["multiple"], negative=ch["selectFalse"]) if ch else {}
    return dict(spec=spec, brief=False, gemm=gemm, context="\n".join(ctx), sources=refs, rule=rule, directive=directive)


def context_for_option_audit(stem: str, opt_text: str, c=0, max_refs=6, budget=3200, per_snippet=1050, course_only=True):
    """Dedicated single-option deep Hybrid RAG for Pass-2 reject audit (zero book-cap, no raw[:350] cut)."""
    stem_short = (stem or "").strip()[:180]
    combined = (stem_short + "\n" + opt_text).strip() if stem_short else opt_text
    hits_opt = hybrid_find(opt_text, "", c, top_k=20, course_only=course_only)
    hits_both = hybrid_find(combined, "", c, top_k=15, course_only=course_only)
    chosen = []

    def take(k):
        if k in search.records and k not in chosen and search.records[k].get("kind") != "2025":
            chosen.append(k)

    # Interleave pure option-focused hits first (critical for textbook / API / table rows) with stem+option hits
    for i in range(6):
        if i < len(hits_opt):
            take(hits_opt[i])
        if i < len(hits_both):
            take(hits_both[i])
    # Slide-window P+-1 for #1 slide hit
    top_slide = next((k for k in chosen[:3] if k.startswith("p")), None)
    if top_slide:
        for nb in _neighbor_slides(top_slide):
            take(nb)
    for k in hits_opt[6:16] + hits_both[6:12]:
        take(k)

    refs = []
    ctx = []
    rem = budget
    seen = set()
    for k in chosen:
        if rem < 80 or len(refs) >= max_refs:
            break
        v = search.records[k]
        text = material_rag(v, combined, per_snippet=per_snippet, course_only=course_only)
        if v["kind"] == "参考书":
            text = f"【{v['title']}】" + text
        tag = f"[{len(refs)+1}] "
        length = min(per_snippet, rem - len(tag) - 1)
        if len(text) > length:
            frag = text[: length - 1]
            boundary = max(frag.rfind(p) for p in ("。", "！", "？", ". "))
            text = frag[: boundary + 1] if boundary > length * 0.55 else frag + "…"
        if len(text) < 12 or search.fold(text) in seen:
            continue
        seen.add(search.fold(text))
        piece = tag + text
        ctx.append(piece)
        rem -= len(piece) + 1
        refs.append(search.clipped(v))
    return "\n".join(ctx), refs


def context_for_option_rag(stem: str, opt_text: str, c=0, max_refs=6, budget=2800, per_snippet=650, course_only=True):
    """Focused Hybrid RAG context for a single option (used by 4-T/F multi-choice decomposition)."""
    combined = stem + "\n" + opt_text
    hits_both = hybrid_find(combined, "", c, top_k=25, course_only=course_only)
    hits_opt = hybrid_find(opt_text, "", c, top_k=15, course_only=course_only)
    chosen = []

    def take(k):
        if k in search.records and k not in chosen:
            chosen.append(k)

    for key in search.course_pages(stem, combined):
        take(key)
    for k in hits_both[:4]:
        take(k)
    # P+-1 slide window for #1 slide hit
    top_slide = next((k for k in chosen[:3] if k.startswith("p")), None)
    if top_slide:
        for nb in _neighbor_slides(top_slide):
            take(nb)
    added = 0
    for k in hits_opt[:8]:
        if search.records[k]["kind"] != "2025":
            take(k)
            added += 1
            if added >= 3:
                break
    for group in search.topic_groups(stem):
        for k in group[:2]:
            if k in hits_both[:20]:
                take(k)
    for k in hits_both[:15]:
        take(k)

    refs = []
    ctx = []
    rem = budget
    old_count = 0
    seen = set()
    for k in chosen:
        if rem < 60 or len(refs) >= max_refs:
            break
        v = search.records[k]
        old = v["kind"] == "2025"
        if old and old_count >= 1:
            continue
        text = material_rag(v, combined, per_snippet=per_snippet, course_only=course_only)
        tag = f"[{len(refs)+1}] "
        length = min(per_snippet, rem - len(tag) - 1)
        if len(text) > length:
            frag = text[: length - 1]
            boundary = max(frag.rfind(p) for p in ("。", "！", "？", ". "))
            text = frag[: boundary + 1] if boundary > length * 0.55 else frag + "…"
        if len(text) < 12 or search.fold(text) in seen:
            continue
        seen.add(search.fold(text))
        piece = tag + text
        ctx.append(piece)
        rem -= len(piece) + 1
        refs.append(search.clipped(v))
        if old:
            old_count += 1
    return "\n".join(ctx), refs
