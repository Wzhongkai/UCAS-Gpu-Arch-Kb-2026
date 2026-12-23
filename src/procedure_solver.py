"""Procedure-Retrieved Constrained Tagging & Deterministic Tool Adapter Layer.

Architecture (designed for local 4B models with ZERO regression):
  1. Preserve raw stem (protect superscripts 2²⁴ -> 2**24, spaced thousands, tuples, bit strings).
  2. Extract local numbered facts (n1, n2, ...) from stem ONLY (options hidden during tagging!).
  3. Retrieve top-3 candidate procedures from the independent ProcedureIndex (Lexical + Qwen3-Emb).
  4. Single constrained decode via llama.cpp `/completion` `json_schema` (`oneOf`):
     4B ONLY picks the physical goal + binds field roles to `n1/n2/...` (never writes formulas!).
  5. Local deterministic resolution, composable step derivation, unit/tuple/applicability audits.
  6. Exact Fraction / percentage / pair / sequence evaluation + strict unique-option binding gate.
     Any conflict, ambiguity, missing condition, or non-unique match cleanly abstains -> baseline RAG!
  7. Multi-choice quantitative helper: computes verified baseline & per-option delta evidence block
     (for Q65/Q70/Q72-style multi-choice) without breaking cross-option comparison!
"""
import ast
from dataclasses import dataclass
from fractions import Fraction as F
import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import procedure_rag as prag
from procedure_rag import PROC_BY_GOAL, ProcedureCard, protect_math_text

UNKNOWN_GOAL = "其他或条件不足"

ENUMS = {
    "调度": ["理想重叠", "严格串行"],
}

BYTE_UNITS = {"b", "字节", "byte", "bytes"}
MEM_UNITS = {"kib", "kb", "mib", "mb", "gib", "gb"} | BYTE_UNITS
TIME_UNITS = {"ms", "ns", "us", "μs", "s"}

VALUE_RE = r"[+\-]?(?:\d+/\d+|\d+(?:\.\d+)?)"


def fp32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def ensure(cond: bool, msg: str = "条件或单位不符"):
    if not cond:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# 1. Option Parser (Single-Choice Values/Units/Pairs/Index Sequences)
# ---------------------------------------------------------------------------

def parse_single_options(q: str):
    """Parse single-choice options into (dict[letter -> typed_val], unit_kind) or None."""
    import search

    ch = search.parse(q)
    if not ch or ch["multiple"] or ch["selectFalse"]:
        return None
    if len(ch["options"]) < 2:
        return None

    # Check numeric/pair options first
    out = {}
    units = set()
    all_num_or_pair = True
    for o in ch["options"]:
        # Strip trailing exam-harness prompt line if pasted after last option (e.g. "选出唯一正确项。请先给出...")
        raw_opt = re.sub(r"\n\s*(?:选出|请先|请按|请选择|请给出|注意|单选|多选)[^\n]*$", "", o["text"].strip()).strip()
        v = protect_math_text(raw_opt).strip()
        m = re.fullmatch(
            r"(" + VALUE_RE + r")\s*(%|ms|ns|us|μs|s|KiB|KB|MiB|MB|B|路|块|个|周期|次|FLOP/B|FLOP|TFLOP/s|GFLOP/s|GB/s)?",
            v,
            re.I,
        )
        p = re.fullmatch(r"\(?\s*(" + VALUE_RE + r")\s*[,、]\s*(" + VALUE_RE + r")\s*\)?", v)
        if m:
            raw_u = m.group(2) or ""
            # Normalize unit case
            u_norm = {
                "kib": "KiB",
                "kb": "KB",
                "mib": "MiB",
                "mb": "MB",
                "b": "B",
                "flop/b": "FLOP/B",
                "flop": "FLOP",
                "tflop/s": "TFLOP/s",
                "gflop/s": "GFLOP/s",
                "gb/s": "GB/s",
                "ms": "ms",
                "ns": "ns",
                "us": "us",
                "μs": "μs",
                "s": "s",
            }.get(raw_u.lower(), raw_u)
            val = F(m.group(1)) / (100 if u_norm == "%" else 1)
            out[o["letter"]] = val
            units.add(u_norm)
        elif p:
            out[o["letter"]] = (F(p.group(1)), F(p.group(2)))
            units.add("pair")
        else:
            all_num_or_pair = False
            break

    if all_num_or_pair and len(units) == 1:
        return out, units.pop(), ch

    # Check A/B 1D index sequence options (e.g., "A 为 35、35、35，B 为 197、198、199")
    seq_out = {}
    all_seq = True
    for o in ch["options"]:
        # Strip trailing exam-harness prompt line if pasted after last option (e.g. "选出唯一正确项。请先给出...")
        raw_opt = re.sub(r"\n\s*(?:选出|请先|请按|请选择|请给出|注意|单选|多选)[^\n]*$", "", o["text"].strip()).strip()
        v = protect_math_text(raw_opt).strip()
        m = re.fullmatch(
            r"A\s*(?:为|是|=)?\s*(\d+(?:\s*[,、]\s*\d+)+)\s*[,，;；]\s*B\s*(?:为|是|=)?\s*(\d+(?:\s*[,、]\s*\d+)+)",
            v,
            re.I,
        )
        if m:
            a_seq = tuple(int(x) for x in re.findall(r"\d+", m.group(1)))
            b_seq = tuple(int(x) for x in re.findall(r"\d+", m.group(2)))
            seq_out[o["letter"]] = (a_seq, b_seq)
        else:
            all_seq = False
            break
    if all_seq and len(seq_out) == len(ch["options"]):
        return seq_out, "seq_pair", ch

    return None


# ---------------------------------------------------------------------------
# 2. Local Fact Extraction (Stem-Only, Never Touches Options or RAG Context)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    ref: str
    text: str
    value: str
    kind: str
    start: int
    end: int


def extract_facts(stem: str) -> List[Fact]:
    """Locate numbers + units + local syntax cues in the protected stem."""
    found: List[Fact] = []

    def add(m, kind: str, val):
        found.append(Fact(f"n{len(found) + 1}", m.group(0), str(val), kind, m.start(), m.end()))

    for m in re.finditer(r"(?<![a-zA-Z0-9_.])\d+(?:\.\d+)?(?!\d)", stem):
        suffix = stem[m.end() :]
        u = re.match(
            r"\s*(KiB|KB|MiB|MB|GiB|GB/s|GB|TFLOP/s|GFLOP/s|FLOP/B|FLOP|字节|bytes?|B(?![a-zA-Z/])|ms|ns|us|μs|s(?![a-zA-Z/])|个?\s*warp|个?\s*(?:线程|块|寄存器|段|批|套|份)|%)",
            suffix,
            re.I,
        )
        unit = re.sub(r"个|\s", "", u.group(1)).lower() if u else ""
        add(m, unit, m.group(0))

    # Local syntax evidence (does NOT match whole sentences!)
    for pattern, kind, val in [
        (r"连续|相邻元素|contiguous", "stride", 1),
        (r"(?:(?:起点|基址|首址|首元素|首地址|起始地址|数组头部).{0,7}对齐|对齐的连续)", "aligned", 0),
        (r"(?<![a-zA-Z])(?:float|FP32)(?![a-zA-Z0-9])", "dtype", 4),
        (r"(?<![a-zA-Z])(?:half|FP16|BF16)(?![a-zA-Z0-9])", "dtype", 2),
        (r"(?<![a-zA-Z])(?:double|FP64)(?![a-zA-Z0-9])", "dtype", 8),
        (r"\[\s*(\d+)\s*\*\s*[A-Za-z_]\w*\s*\]", "stride", None),
        (r"\[\s*[A-Za-z_]\w*\s*\*\s*(\d+)\s*\]", "stride", None),
        (r"(?:步长|stride)\s*(?:为|是|=)?\s*(\d+)", "stride", None),
        (r"(?:无|不|非|没有|未|不含|不采用)[^，。;；\n]{0,6}(?:双缓冲|两套缓冲|double\s*buffer)", "buf_depth", 1),
        (r"(?<![无不非未])(?:前后两套|双缓冲|double\s*buffer)", "buf_depth", 2),
        (r"单缓冲|single\s*buffer", "buf_depth", 1),
    ]:
        for m in re.finditer(pattern, stem, re.I):
            if kind == "buf_depth" and val == 2:
                # Extra guard against earlier negation in the same clause (e.g. "均无填充和双缓冲")
                pre_clause = re.split(r"[，,。;；\n]", stem[: m.start()])[-1]
                if re.search(r"无|没有|不含|不用|不采用|非|取消", pre_clause):
                    continue
            add(m, kind, val if val is not None else m.group(1))
    # Chinese small count words before tile/matrix chunks (e.g. "两块 32×32 的 float tile" or "两个 16×16 的 float tile")
    cn_nums = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4}
    for m in re.finditer(r"([一二两三四])\s*(?:块|片|份|个)\s*(?=\d+\s*[×x*]|tile|矩阵|子块)", stem, re.I):
        add(m, "count", cn_nums[m.group(1)])
    return found


def _find_tuples(s: str, fs: List[Fact], arity: int = 3):
    pat = r"\(\s*" + r"\s*,\s*".join([r"(\d+)"] * arity) + r"\s*\)"
    out = []
    for m in re.finditer(pat, s):
        pre = s[max(0, m.start() - 24) : m.start()].lower().split("。")[-1].split(",")[-1]
        typ = ""
        if re.search(r"blockdim|线程块|块维度|块尺寸|块大小", pre):
            typ = "shape"
        elif re.search(r"blockidx|块坐标|块号", pre):
            typ = "block_idx"
        elif re.search(r"threadidx|线程|坐标", pre):
            typ = "coord"
        refs = [next((f.ref for f in fs if f.start == m.start(j) and f.end == m.end(j)), None) for j in range(1, arity + 1)]
        if all(refs):
            out.append((typ, refs))
    return out


# ---------------------------------------------------------------------------
# 3. Role-Level Candidate Filtering & Applicability Constraints
# ---------------------------------------------------------------------------

def allowed_refs_for_role(role: str, fs: List[Fact], s: str, strict: bool = True) -> List[str]:
    def use(pred):
        return [f.ref for f in fs if pred(f)]

    if role in ENUMS:
        return list(ENUMS[role])
    if role == "下标步长":
        return use(lambda f: f.kind == "stride")
    if role == "首元素字节偏移":
        if re.search(r"未对齐|不对齐", s):
            return []
        offs = use(lambda f: f.kind in BYTE_UNITS and "偏移" in s[max(0, f.start - 6) : f.start])
        if offs or "偏移" in s:
            return offs
        return use(lambda f: f.kind == "aligned")
    if role in ("每元素字节", "元素字节", "每lane字节"):
        typ = use(lambda f: f.kind == "dtype")
        if typ:
            return typ
        return use(lambda f: f.kind in BYTE_UNITS and bool(re.search(r"元素|每次读|每次加载|每个数|标量|各读|每\s*lane|读取", s[max(0, f.start - 10) : f.start], re.I)))
    if role == "扇区字节":
        return use(lambda f: f.kind in BYTE_UNITS and "偏移" not in s[max(0, f.start - 6) : f.start])
    if role in ("每SM共享容量", "每块共享用量"):
        return use(lambda f: f.kind in MEM_UNITS)
    if role == "片数":
        c = use(lambda f: f.kind in ("count", "块", "份"))
        return c or use(lambda f: f.kind == "")
    if role == "缓冲套数":
        b = use(lambda f: f.kind in ("buf_depth", "套", "份"))
        return b or use(lambda f: f.kind == "") + ["默认"]
    if role == "算术强度":
        r = use(lambda f: f.kind == "flop/b")
        return r or use(lambda f: f.kind == "")
    if role == "显存带宽":
        r = use(lambda f: f.kind == "gb/s")
        return r or use(lambda f: f.kind == "")
    if role == "峰值算力":
        r = use(lambda f: f.kind in ("tflop/s", "gflop/s"))
        return r or use(lambda f: f.kind == "")

    base = use(lambda f: f.kind in ("", "线程", "块", "寄存器", "warp", "ms", "μs", "us", "ns", "s", "段", "批", "flop"))
    if strict:
        # Restrict 3D tuple coordinates
        if role in ("dx", "dy", "dz", "x", "y", "z"):
            ts = _find_tuples(s, fs, 3)
            if ts:
                kind = "shape" if role.startswith("d") else "coord"
                sel = [refs["xyz".index(role[-1])] for k, refs in ts if not k or k == kind]
                if sel:
                    return sel
        # Restrict 2D tuple coordinates for rowmajor_2d (also supports CUDA dim3 (x,y,1)/(x,y,0)!)
        if role in ("块宽", "块高", "块列号", "块行号", "线程列号", "线程行号"):
            ts2 = _find_tuples(s, fs, 2)
            if not ts2:
                # Accept 3D dim3 tuples whose 3rd axis is trivial (0 or 1)
                idx_map = {f.ref: f for f in fs}
                for typ, refs3 in _find_tuples(s, fs, 3):
                    zval = idx_map[refs3[2]].value
                    if (typ == "shape" and zval == "1") or (typ in ("block_idx", "coord") and zval == "0"):
                        ts2.append((typ, refs3[:2]))
            if ts2:
                want_t = "shape" if role in ("块宽", "块高") else ("block_idx" if role in ("块列号", "块行号") else "coord")
                ax = 0 if role in ("块宽", "块列号", "线程列号") else 1
                sel = [refs[ax] for k, refs in ts2 if k == want_t]
                if sel:
                    return sel
        if role == "物理行跨度":
            pos = {m.start(1) for m in re.finditer(r"(?:物理行跨度|行跨度|pitch|每行宽度|行主序宽|宽(?:度)?)\s*(?:为|=|是)?\s*(\d+)", s, re.I)}
            if pos:
                return [f.ref for f in fs if f.start in pos]
        if role in ("步长", "膨胀率"):
            pat = r"(?:步长|stride)" if role == "步长" else r"(?:膨胀率|空洞率|dilation)"
            pos = {m.start(1) for m in re.finditer(pat + r"\s*(?:为|=|是)?\s*(\d+)", s, re.I)}
            if pos:
                return [f.ref for f in fs if f.start in pos]
        if role in ("K", "N"):
            pos = {m.start(1) for m in re.finditer(r"(?<![A-Za-z])" + role + r"\s*(?:=|为|是)\s*(\d+)", s)}
            if pos:
                return [f.ref for f in fs if f.start in pos]
        unit_map = {
            "每SM最大warp数": "warp",
            "每SMwarp上限": "warp",
            "每SM实际驻留块数": "块",
            "块数": "块",
            "每SM块数上限": "块",
            "每SM线程上限": "线程",
            "每块线程数": "线程",
            "批数": "批",
        }
        if role in unit_map:
            typed = [f.ref for f in fs if f.kind == unit_map[role]]
            if typed:
                return typed

    if role in ("warp宽度", "步长", "膨胀率", "偏置"):
        base = base + ["默认"]
    return base


def target_applicable(card: ProcedureCard, s: str) -> bool:
    lo = s.lower()
    ex = card.executor
    if ex == "grid":
        if re.search(r"一维元素下标|线性编号|下标开始", s):
            return False
        if "work-group" in lo or "工作组" in s:
            return card.variant == ("目标", "总块数")
    elif ex == "local_id":
        return "blockidx" not in lo and not re.search(r"分歧|发散|diverg|分支|if\s*\(", lo) and bool(re.search(r"块内|线程号|线性|thread.?id|threadidx", lo))
    elif ex == "rowmajor_2d":
        return bool(re.search(r"行主序|行优先|按行存储|row[- ]?major", lo)) and bool(re.search(r"下标|偏移|物理行跨度|pitch|宽", lo))
    elif ex == "divmod_1d":
        return bool(re.search(r"ndrange|局部大小|组号", lo)) and "全局" in s
    elif ex == "grid_dim_pair":
        return bool(re.search(r"最小二维网格|二维网格|网格", s)) and ("x沿列" in s.replace(" ", "") or "x 沿列" in s or "块为" in s)
    elif ex == "simt_active_ratio":
        return "warp" in lo and bool(re.search(r"真路径|假路径|活跃\s*lane|有效\s*lane", lo))
    elif ex == "sector_eff":
        return "扇区" in s and bool(re.search(r"有效字节|占比|利用率", s))
    elif ex == "atomic_add":
        return "atomicadd" in lo and bool(re.search(r"旧值|初值|最终", s))
    elif ex == "gemm_naive_seq":
        return bool(re.search(r"行主序|行优先|按行存储|row[- ]?major", lo)) and ("内积" in s or "c=a" in lo or "矩阵" in s)
    elif ex == "bank_mod":
        return "寄存器" in s and "mod" in lo and "warp0" not in lo
    elif ex == "smem_bank":
        return ("共享内存" in s or "shared" in lo) and "bank" in lo
    elif ex == "pipeline":
        return ("批" in s or "batch" in lo) and any(x in lo for x in ("ms", "μs", "ns", "us"))
    elif ex == "sector":
        return "warp" in lo and ("扇区" in s or "sector" in lo)
    elif ex == "resident":
        return ("寄存器" in s or "register" in lo) and ("共享" in s or "shared" in lo)
    elif ex == "smem_only_resident":
        return bool(re.search(r"仅按共享|只考虑共享|仅考虑共享|只按共享|仅受共享", s)) and bool(re.search(r"驻留|容纳|同时运行|并发.*块|最多.*块", s))
    elif ex == "gemm":
        return "roofline" not in lo
    elif ex == "gemm_smem":
        return ("共享内存" in s or "shared" in lo) and bool(re.search(r"子块|双缓冲|两套缓冲|矩阵乘", s))
    elif ex == "warp_div":
        return bool(re.search(r"分歧|发散|diverg", lo)) and bool(re.search(r"threadidx|\blane\b|\btid\b|\btx\b", lo))
    elif ex == "conv_1d":
        return "输入向量" in s or bool(re.search(r"y\[\d+\]", lo))
    elif ex == "roofline":
        return "roofline" in lo or ("算术强度" in s and "带宽" in s and "峰值" in s)
    return True


# ---------------------------------------------------------------------------
# 4. Single-Pass Constrained JSON Schema Decode via llama.cpp
# ---------------------------------------------------------------------------

def _make_obj_schema(fields: Dict[str, List[str]]) -> dict:
    return {
        "type": "object",
        "properties": {k: {"type": "string", "enum": list(v)} for k, v in fields.items()},
        "required": list(fields.keys()),
        "additionalProperties": False,
    }


def constrained_tag(
    stem: str,
    candidates: List[ProcedureCard],
    fs: List[Fact],
    infer_fn: Callable[[str, str, dict, int], Tuple[str, float]],
) -> Tuple[dict, float]:
    """One constrained decode choosing physical goal + binding fact refs (options hidden!)."""
    active = [c for c in candidates if target_applicable(c, stem)]
    if not active:
        return {"所求": UNKNOWN_GOAL}, 0.0

    forms = []
    descriptions = []
    for c in active:
        slot_choices = {}
        for role in c.slots:
            refs = allowed_refs_for_role(role, fs, stem, strict=True)
            slot_choices[role] = list(dict.fromkeys(refs + ["?"]))
        forms.append(_make_obj_schema({"所求": [c.goal], **slot_choices}))
        hint = f"（{c.prompt_hint}）" if c.prompt_hint else ""
        slot_desc = " ".join(c.slots) if c.slots else "无需额外字段"
        descriptions.append(f"- {c.goal} [{slot_desc}]{hint}")

    forms.append(_make_obj_schema({"所求": [UNKNOWN_GOAL]}))
    annotated = " ".join(f"{f.ref}={f.text}[{f.kind}]" for f in fs)
    system = (
        "你只负责按语义整理题意。根据题干最后所问的物理量选择唯一匹配的“所求”，"
        "并将各字段绑定到原文的事实编号 n1/n2/...。严禁计算、严禁编造数字；"
        "原文未给出或不确定填 ?；若均不适用或缺少关键条件，所求填“其他或条件不足”。仅输出 JSON。"
    )
    user = f"候选所求物理量\n" + "\n".join(descriptions) + f"\n题干\n{stem}\n原文事实编号\n{annotated}"
    raw, dt = infer_fn(system, user, {"oneOf": forms}, 260)
    return json.loads(raw), dt


# ---------------------------------------------------------------------------
# 5. Deterministic Verification, Audit & Execution
# ---------------------------------------------------------------------------

def _to_number(v: str):
    ensure(v != "?", "缺少必要参数")
    if v in ("默认", "首址对齐", "连续", "float", "half", "理想重叠", "严格串行"):
        return v
    n = F(v)
    ensure(0 <= n <= 10**9, "数值越界")
    return int(n) if n.denominator == 1 else n


def _eval_fp32_pair(stem: str):
    s = stem.replace(" ", "")
    ensure(bool(re.search(r"最近|就近", s) and re.search(r"偶|双", s) and not re.search(r"向零|截断|允许重排", s)), "舍入模式不明确")
    m = re.search(r"([a-zA-Z])=2(?:\*\*|\^)(\d{1,2})(?!\d)", s)
    ensure(bool(m and int(m.group(2)) <= 48), "未找到 2 的幂次变量")
    var = m.group(1)
    x = fp32_round(2 ** int(m.group(2)))
    parts = re.findall(r"[()0-9+\-" + var + r"]+", s[m.end() :])
    parts = [p for p in parts if var in p and ("+" in p or "-" in p)]
    ensure(len(parts) == 2 and all(len(p) < 80 for p in parts), "未提取到两个加减表达式")

    def ev(node):
        if isinstance(node, ast.Name) and node.id == var:
            return x
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= 65536:
            return fp32_round(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            a, b = ev(node.left), ev(node.right)
            return fp32_round(a + b if isinstance(node.op, ast.Add) else a - b)
        raise ValueError("表达式超出 FP32 加减范围")

    res = tuple(F(ev(ast.parse(p, mode="eval").body)) for p in parts)
    trace = f"a=2^{m.group(2)}={int(x)}（FP32），逐步就近偶舍入：{parts[0]}={res[0]}，{parts[1]}={res[1]}"
    return res, trace


def _eval_conv_1d(stem: str):
    m_vec = re.search(r"\[\s*([+\-]?\d+(?:\s*[,，]\s*[+\-]?\d+)+)\s*\]", stem)
    ensure(bool(m_vec), "未找到输入向量")
    x_arr = [int(v) for v in re.findall(r"[+\-]?\d+", m_vec.group(1))]
    ensure("越界" in stem and "0" in stem, "未确认越界补零")
    m_eq = re.search(r"y\[i\]\s*=\s*([^，。;；\n]+)", stem)
    ensure(bool(m_eq), "未找到一维卷积表达式")
    rhs = m_eq.group(1).replace(" ", "")
    terms = re.findall(r"([+\-]?\d*)\*?x\[i([+\-]\d+)?\]", rhs)
    ensure(len(terms) >= 2, "模板项不足")
    taps = []
    for coef_s, off_s in terms:
        coef = 1 if coef_s in ("", "+") else (-1 if coef_s == "-" else int(coef_s))
        off = int(off_s) if off_s else 0
        taps.append((coef, off))
    q_idxs = [int(v) for v in re.findall(r"y\[(\d+)\]", stem[m_eq.end() :])]
    ensure(len(q_idxs) == 2, "未定位两个查询下标")

    def x_at(k):
        return x_arr[k] if 0 <= k < len(x_arr) else 0

    vals = tuple(F(sum(c * x_at(idx + off) for c, off in taps)) for idx in q_idxs)
    trace = f"输入 x={x_arr}，越界补 0，模板 {rhs}：y[{q_idxs[0]}]={vals[0]}，y[{q_idxs[1]}]={vals[1]}"
    return vals, trace


def _eval_smem_bank(stem: str, num_banks: int):
    lo = stem.lower()
    # Pattern A: 2D array stride smem[lane/threadIdx.x/...][col] with 4-byte element type
    m_arr = re.search(r"(?:float|int|uint32_t|int32_t)\s+\w+\s*\[\s*(\d+)\s*\]\s*\[\s*(\d+)\s*\]", lo)
    m_acc = re.search(r"\[\s*(?:lane|threadidx\.x|threadidx\.y|tid|tx|ty|t|i|row)\s*\]\s*\[\s*(\d+)\s*\]", lo)
    if m_arr and m_acc:
        rows, cols = int(m_arr.group(1)), int(m_arr.group(2))
        col = int(m_acc.group(1))
        ensure(rows >= 32 and cols > col and num_banks == 32, "数组维度或 bank 数不符")
        words = [lane * cols + col for lane in range(32)]
        counts = {}
        for w in dict.fromkeys(words):
            b = w % num_banks
            counts[b] = counts.get(b, 0) + 1
        rounds = max(counts.values())
        g = math.gcd(cols, num_banks)
        trace = f"二维数组按列访问 [{rows}][{cols}] 第 {col} 列，每行 {cols} 个 4B 元素（字节步长 {cols*4} B，字步长 {cols}），gcd({cols}, {num_banks})={g}，32 个线程映射到 {len(counts)} 个 bank，最大冲突度={rounds} 路"
        return rounds, trace

    # Pattern A2: 1D strided 4-byte shared memory access smem[tid * s] / smem[s * tid]
    m_1d = re.search(
        r"\w+\s*\[\s*(?:(?:lane|threadidx\.x|tid|tx|t|i)\s*[*×]\s*(\d+)|(\d+)\s*[*×]\s*(?:lane|threadidx\.x|tid|tx|t|i))(?:\s*\+\s*(\d+))?\s*\]",
        lo,
    )
    if m_1d and num_banks == 32 and re.search(r"float|int|uint32_t|int32_t|(?<!\d)4\s*字节", lo) and not re.search(r"double|fp64|(?<!\d)8\s*字节|half|fp16|(?<!\d)2\s*字节", lo):
        stride = int(m_1d.group(1) or m_1d.group(2))
        off = int(m_1d.group(3) or 0)
        ensure(stride > 0, "步长须为正")
        words = [lane * stride + off for lane in range(32)]
        counts = {}
        for w in dict.fromkeys(words):
            b = w % num_banks
            counts[b] = counts.get(b, 0) + 1
        rounds = max(counts.values())
        g = math.gcd(stride, num_banks)
        trace = f"一维 4B 共享内存步长访问 stride={stride}（偏移 {off}），gcd({stride}, {num_banks})={g}，32 个线程映射到 {len(counts)} 个 bank，最大冲突度={rounds} 路"
        return rounds, trace

    # Pattern B: lane ranges reading specific word addresses with broadcast
    segs = re.findall(r"(\d+)\s*[-–~至]\s*(\d+)\s*读(?:取)?(?:字地址|地址)?\s*(\d+)", stem)
    if segs:
        ensure("广播" in stem, "未确认是否支持同址广播")
        words = []
        covered = set()
        for a, b, w in segs:
            la, lb, wi = int(a), int(b), int(w)
            ensure(0 <= la <= lb < 32, "lane 范围越界")
            for ln in range(la, lb + 1):
                covered.add(ln)
            words.append(wi)
        ensure(len(covered) == 32, "未覆盖全部 32 个 lane")
        uniq_words = list(dict.fromkeys(words))
        counts = {}
        for w in uniq_words:
            b = w % num_banks
            counts[b] = counts.get(b, 0) + 1
        rounds = max(counts.values())
        trace = f"同址广播去重后访问字地址 {uniq_words}，按 mod {num_banks} 分 bank，最大单 bank 冲突={rounds}，至少需 {rounds} 轮"
        return rounds, trace

    raise ValueError("未识别共享内存访问模式")


def _audit_and_execute(card: ProcedureCard, stem: str, fs: List[Fact], form: dict, unit: str) -> Tuple[Any, str]:
    index = {f.ref: f for f in fs}
    args = {}
    for role in card.slots:
        ref = form[role]
        # Allow optional "?" ONLY for rowmajor_2d (when direct row/col vs blockDim/blockIdx/threadIdx)
        if card.executor == "rowmajor_2d" and ref == "?":
            args[role] = "?"
            continue
        allowed = allowed_refs_for_role(role, fs, stem, strict=True)
        ensure(ref in allowed, f"字段 {role} 与原文证据不符")
        args[role] = index[ref].value if ref in index else ref

    if card.variant:
        args[card.variant[0]] = card.variant[1]

    ex = card.executor
    lo = stem.lower()

    # ---- Execute & audit each registered deterministic procedure ----
    if ex == "local_id":
        ts = _find_tuples(stem, fs, 3)
        shape_refs = [form[k] for k in ("dx", "dy", "dz")]
        coord_refs = [form[k] for k in ("x", "y", "z")]
        if ts:
            ensure(
                shape_refs != coord_refs and all(any(refs == chosen for _, refs in ts) for chosen in (shape_refs, coord_refs)),
                "尺寸与坐标元组混用",
            )
        ensure(not re.search(r"从 *1|[yz] *最快|全局|行主序", lo), "坐标系约定不符")
        dx, dy, dz, x, y, z = [int(_to_number(args[k])) for k in ("dx", "dy", "dz", "x", "y", "z")]
        ensure(0 <= x < dx and 0 <= y < dy and 0 <= z < dz, "线程坐标超出块维度")
        val = (z * dy + y) * dx + x
        return val, f"块内三维线性编号（x最快）：{z}×({dx}×{dy}) + {y}×{dx} + {x} = {val}"

    if ex == "rowmajor_2d":
        ensure("字节" not in stem and unit in ("", "个"), "非元素偏移量纲")
        pitch = int(_to_number(args["物理行跨度"]))
        bx, by = int(_to_number(args["块宽"])), int(_to_number(args["块高"]))
        gx, gy = int(_to_number(args["块列号"])), int(_to_number(args["块行号"]))
        tx, ty = int(_to_number(args["线程列号"])), int(_to_number(args["线程行号"]))
        # Verify tuple integrity for blockDim/blockIdx/threadIdx (supports 2D tuples and 3D dim3 (x,y,1)/(x,y,0))
        ts2 = _find_tuples(stem, fs, 2)
        if not ts2:
            for typ, refs3 in _find_tuples(stem, fs, 3):
                zval = index[refs3[2]].value
                if (typ == "shape" and zval == "1") or (typ in ("block_idx", "coord") and zval == "0"):
                    ts2.append((typ, refs3[:2]))
        if ts2:
            for pair in ([form["块宽"], form["块高"]], [form["块列号"], form["块行号"]], [form["线程列号"], form["线程行号"]]):
                ensure(any(refs == pair for _, refs in ts2), "二维元组配对不一致")
        ensure(0 <= tx < bx and 0 <= ty < by, "线程坐标超出块维度")
        col = gx * bx + tx
        row = gy * by + ty
        ensure(col < pitch, "列号超过物理行跨度")
        val = row * pitch + col
        return val, f"row = {gy}×{by}+{ty} = {row}，col = {gx}×{bx}+{tx} = {col}，行主序偏移 = {row}×{pitch} + {col} = {val}"

    if ex == "divmod_1d":
        ensure(unit == "pair" and ("不设偏移" in stem or "偏移" not in stem), "需确认一维无偏移")
        gid = int(_to_number(args["全局ID"]))
        lsize = int(_to_number(args["局部大小"]))
        ensure(gid >= 0 and lsize > 0, "参数越界")
        grp, loc = divmod(gid, lsize)
        return (F(grp), F(loc)), f"无偏移一维划分：{gid} = {grp}×{lsize} + {loc}，故组号={grp}，局部ID={loc}"

    if ex == "grid_dim_pair":
        ensure(unit == "pair", "选项非二维网格有序对")
        rows = int(_to_number(args["输出行数"]))
        cols = int(_to_number(args["输出列数"]))
        bw = int(_to_number(args["块宽"]))
        bh = int(_to_number(args["块高"]))
        ensure(min(rows, cols, bw, bh) > 0, "维度须为正")
        gx = (cols + bw - 1) // bw
        gy = (rows + bh - 1) // bh
        if "x沿行" in stem.replace(" ", ""):
            gx, gy = gy, gx
        return (F(gx), F(gy)), f"输出尺寸 {rows}×{cols}，块 {bw}×{bh}（x沿列）：grid.x=ceil({cols}/{bw})={gx}，grid.y=ceil({rows}/{bh})={gy} → ({gx}, {gy})"

    if ex == "simt_active_ratio":
        w = 32 if args["warp宽度"] == "默认" else int(_to_number(args["warp宽度"]))
        t_th = int(_to_number(args["真路径线程数"]))
        t_in = int(_to_number(args["真路径指令数"]))
        f_in = int(_to_number(args["假路径指令数"]))
        f_th = w - t_th
        ensure(w > 0 and 0 < t_th < w and t_in > 0 and f_in > 0, "路径线程或指令数越界")
        active = t_th * t_in + f_th * f_in
        total = w * (t_in + f_in)
        val = F(active, total)
        return val, f"真路径 {t_th}×{t_in}={t_th*t_in}，假路径 {f_th}×{f_in}={f_th*f_in}，活跃槽位 {active} / 总发射槽 {total} = {val}"

    if ex == "sector_eff":
        ensure(unit == "%", "选项非百分比")
        lanes = int(_to_number(args["lane数"]))
        eb = int(_to_number(args["每lane字节"]))
        step_b = int(_to_number(args["字节步长"]))
        sec_b = int(_to_number(args["扇区字节"]))
        ensure(min(lanes, eb, step_b, sec_b) > 0 and lanes <= 64 and eb <= 16, "参数越界")
        secs = {(i * step_b + j) // sec_b for i in range(lanes) for j in range(eb)}
        useful = lanes * eb
        fetched = len(secs) * sec_b
        val = F(useful, fetched)
        return val, f"{lanes} lane 共需 {useful} B，触及 {len(secs)} 个 {sec_b} B 扇区（取回 {fetched} B），有效占比 = {useful}/{fetched} = {float(val)*100:.2f}%"

    if ex == "atomic_add":
        init_v = int(_to_number(args["初值"]))
        n_th = int(_to_number(args["线程数"]))
        delta = int(_to_number(args["增量"]))
        ensure(n_th > 0 and delta > 0, "线程数与增量须为正")
        if "旧值" in stem and "最大" in stem:
            val = init_v + (n_th - 1) * delta
            return val, f"初值 {init_v}，{n_th} 线程各加 {delta}，最后一个操作前已加 {n_th-1} 次，最大返回旧值 = {init_v} + {n_th-1}×{delta} = {val}"
        if "最终" in stem and "旧值" not in stem:
            val = init_v + n_th * delta
            return val, f"初值 {init_v}，{n_th} 线程各加 {delta}，最终值 = {init_v} + {n_th}×{delta} = {val}"
        raise ValueError("未确认所求是最大旧值还是最终值")

    if ex == "gemm_naive_seq":
        ensure(unit == "seq_pair", "选项非 A/B 下标序列")
        K = int(_to_number(args["K"]))
        N = int(_to_number(args["N"]))
        row = int(_to_number(args["行号"]))
        k_idx = int(_to_number(args["内积下标"]))
        ensure(K > k_idx >= 0 and N > 0 and row >= 0, "维度越界")
        m_cols = re.search(r"第\s*(\d+(?:\s*[,、]\s*\d+)+)\s*列", stem)
        ensure(bool(m_cols), "未找到连续列号列表")
        cols = [int(c) for c in re.findall(r"\d+", m_cols.group(1))]
        ensure(len(cols) >= 2 and all(0 <= c < N for c in cols), "列号越界")
        a_seq = tuple(row * K + k_idx for _ in cols)
        b_seq = tuple(k_idx * N + c for c in cols)
        return (a_seq, b_seq), f"A 行主序下标 = {row}×{K}+{k_idx} = {a_seq[0]}（同址），B 行主序下标 = {k_idx}×{N}+col = {list(b_seq)}"

    if ex == "grid":
        ensure(bool(re.search(r"网格|work-group|工作组|图像|边界块|二维输出|矩阵乘", lo)), "缺少网格证据")
        target = args["目标"]
        if target == "浪费线程数":
            ensure(bool(re.search(r"无效|不会|不写|浪费|未写|空闲|多余|越界", stem)), "所求非浪费线程")
        elif target == "边界块数":
            ensure(bool(re.search(r"边界|部分|越界|屏蔽", stem)), "所求非边界块")
        w, h, bw, bh = [int(_to_number(args[k])) for k in ("宽", "高", "块宽", "块高")]
        ensure(min(w, h, bw, bh) > 0, "维度须为正")
        gx, gy = (w + bw - 1) // bw, (h + bh - 1) // bh
        total_b = gx * gy
        full_b = (w // bw) * (h // bh)
        boundary_b = total_b - full_b
        wasted_t = total_b * bw * bh - w * h
        if target == "总块数":
            return total_b, f"各维向上取整：ceil({w}/{bw})×ceil({h}/{bh}) = {gx}×{gy} = {total_b} 块"
        if target == "边界块数":
            return boundary_b, f"总块数 {gx}×{gy}={total_b}，完整内部块 {w//bw}×{h//bh}={full_b}，越界边界块 = {total_b}-{full_b} = {boundary_b} 块"
        return wasted_t, f"网格 {gx}×{gy}={total_b} 块共 {total_b*bw*bh} 线程，有效元素 {w}×{h}={w*h}，无效/浪费线程 = {wasted_t}"

    if ex == "warp_count":
        ensure(bool(re.search(r"共|合计|总计|总数|总共|一共|分配", stem)), "非总 warp 数")
        ensure(not re.search(r"分支|不同路径|发散|分歧|仅计完整", stem), "含分歧或仅完整 warp 条件")
        blocks = int(_to_number(args["块数"]))
        tpb = int(_to_number(args["每块线程数"]))
        warp = 32 if args["warp宽度"] == "默认" else int(_to_number(args["warp宽度"]))
        ensure(min(blocks, tpb, warp) > 0, "参数须为正")
        wpb = (tpb + warp - 1) // warp
        total = blocks * wpb
        return total, f"每块 ceil({tpb}/{warp}) = {wpb} 个 warp，{blocks} 块合计 {blocks}×{wpb} = {total} 个 warp"

    if ex == "wave":
        ensure("最后" in stem and "波" in stem, "非末波块数")
        sm, bps, total = [int(_to_number(args[k])) for k in ("SM数量", "每SM并发块数", "总块数")]
        ensure(min(sm, bps, total) > 0, "参数须为正")
        wave_cap = sm * bps
        last = (total - 1) % wave_cap + 1
        return last, f"每整波容量 = {sm}×{bps} = {wave_cap} 块，{total} 块按整波调度最后一波运行 ({total}-1)%{wave_cap}+1 = {last} 块"

    if ex == "warp_div":
        tpb = int(_to_number(args["每块线程数"]))
        thresh = int(_to_number(args["分支阈值"]))
        warp = 32 if args["warp宽度"] == "默认" else int(_to_number(args["warp宽度"]))
        ensure(min(tpb, warp) > 0 and thresh >= 0, "参数越界")
        # Confirm simple `threadIdx.x / lane / tid / tx < T` (or <=, >, >=)
        m_cmp = re.search(r"(?:threadidx\.x|\blane\b|\btid\b|\btx\b)\s*(<=|<|>=|>)\s*(\d+)", lo)
        ensure(bool(m_cmp and int(m_cmp.group(2)) == thresh), "分支比较式与阈值不匹配")
        op = m_cmp.group(1)
        div_warps = []
        for w in range((tpb + warp - 1) // warp):
            lo_t, hi_t = w * warp, min(tpb, (w + 1) * warp)
            if op == "<":
                flags = [t < thresh for t in range(lo_t, hi_t)]
            elif op == "<=":
                flags = [t <= thresh for t in range(lo_t, hi_t)]
            elif op == ">":
                flags = [t > thresh for t in range(lo_t, hi_t)]
            else:
                flags = [t >= thresh for t in range(lo_t, hi_t)]
            if any(flags) and not all(flags):
                div_warps.append(w)
        return len(div_warps), f"每块共 {(tpb+warp-1)//warp} 个 warp，对条件 threadIdx.x {op} {thresh} 发生分歧的 warp 编号为 {div_warps}，共 {len(div_warps)} 个"

    if ex == "occupancy":
        ensure(unit == "%" and bool(re.search(r"占用率|occupancy", lo)), "非占用率百分比")
        ensure(len({form[k] for k in card.slots if form[k] != "默认"}) >= 3, "占用率字段重复引用")
        max_w = int(_to_number(args["每SM最大warp数"]))
        res_b = int(_to_number(args["每SM实际驻留块数"]))
        tpb = int(_to_number(args["每块线程数"]))
        warp = 32 if args["warp宽度"] == "默认" else int(_to_number(args["warp宽度"]))
        wpb = (tpb + warp - 1) // warp
        active_w = res_b * wpb
        ensure(min(max_w, res_b, tpb, warp) > 0 and active_w <= max_w, "活跃 warp 超过 SM 上限")
        occ = F(active_w, max_w)
        return occ, f"每块 ceil({tpb}/{warp})={wpb} 个 warp，{res_b} 块共 {active_w} 个活跃 warp，占用率 = {active_w}/{max_w} = {float(occ)*100:.2f}%"

    if ex == "resident":
        t_lim, w_lim, b_lim, r_lim, s_lim, tpb, rpt, spb = [
            int(_to_number(args[k]))
            for k in ("每SM线程上限", "每SMwarp上限", "每SM块数上限", "每SM寄存器总数", "每SM共享容量", "每块线程数", "每线程寄存器数", "每块共享用量")
        ]
        ensure(min(t_lim, w_lim, b_lim, r_lim, s_lim, tpb, rpt, spb) > 0, "参数须为正")
        ensure(t_lim == w_lim * 32 and tpb % 32 == 0 and ("忽略" in stem or "粒度" not in stem), "需确认资源分配粒度")
        # Unit consistency for shared memory
        s_units = [index[form[k]].kind for k in ("每SM共享容量", "每块共享用量")]
        ensure(s_units[0] == s_units[1] and s_units[0] in MEM_UNITS, "共享内存单位不一致")
        by_t = t_lim // tpb
        by_r = r_lim // (tpb * rpt)
        by_s = s_lim // spb
        ans = min(b_lim, by_t, by_r, by_s)
        return ans, f"各上限：块数={b_lim}，线程={by_t}，寄存器={r_lim}//({tpb}×{rpt})={by_r}，共享内存={s_lim}//{spb}={by_s}，取最小得 {ans} 块"

    if ex == "smem_only_resident":
        ensure(not re.search(r"双缓冲|填充|对齐|padding|额外", lo), "存在额外共享内存开销")
        s_cap = int(_to_number(args["每SM共享容量"]))
        s_unit = index[form["每SM共享容量"]].kind
        if s_unit == "kb":
            ensure("tile" in lo and "矩阵" in stem and "十进制" not in stem, "需确认 KB 二进制口径")
        cap_bytes = s_cap * (1024 if s_unit in ("kib", "kb") else (1024 * 1024 if s_unit in ("mib", "mb") else 1))
        n_tiles = int(_to_number(args["片数"]))
        th, tw = int(_to_number(args["片高"])), int(_to_number(args["片宽"]))
        eb = int(_to_number(args["元素字节"]))
        per_block = n_tiles * th * tw * eb
        ensure(per_block > 0, "每块字节数无效")
        ans = cap_bytes // per_block
        return ans, f"每块共享内存 = {n_tiles}×{th}×{tw}×{eb} = {per_block} B，SM 容量 {cap_bytes} B，最多驻留 {cap_bytes}//{per_block} = {ans} 块"

    if ex == "sector":
        ensure("warp" in lo and "填充" not in stem and "缓存行" not in stem, "非纯扇区访问")
        ensure(
            not re.search(
                r"\[[^\]]*[+-]\s*\d|lane\s*\d+\s*[-–~至到]\s*(?!31\b)\d+|仅\s*lane|只有.{0,6}lane|前\s*(?!32\b)\d+\s*个?\s*lane|只有|仅有|部分|掩码|未对齐|不对齐|基址未知|对齐情况未知|偏移未知",
                lo,
            ),
            "非完整均匀 warp 访存",
        )
        for role in ("下标步长", "首元素字节偏移", "每元素字节"):
            vals_set = {index[r].value for r in allowed_refs_for_role(role, fs, stem, strict=True) if r in index}
            ensure(len(vals_set) == 1, f"访存参数存在歧义：{role}")
        sec_b = int(_to_number(args["扇区字节"]))
        off_b = int(_to_number(args["首元素字节偏移"]))
        step = int(_to_number(args["下标步长"]))
        elem_b = int(_to_number(args["每元素字节"]))
        ensure(sec_b > 0 and 0 <= off_b < sec_b and 0 < elem_b <= 16 and step > 0, "扇区参数越界")
        secs = sorted({(off_b + i * step * elem_b + j) // sec_b for i in range(32) for j in range(elem_b)})
        return len(secs), f"32 个 lane 按偏移 {off_b} B、步长 {step}、元素 {elem_b} B 枚举字节，映射到 {sec_b} B 扇区 {secs}，共 {len(secs)} 个不同扇区"

    if ex == "bank_mod":
        banks = int(_to_number(args["bank数"]))
        ensure("单读" in stem and "warp" not in lo and "mod" in lo and banks > 0, "不满足单读端口取模条件")
        regs = [int(x) for x in re.findall(r"\br(\d+)\b", lo)]
        ensure(len(regs) == len(set(regs)) > 0, "寄存器列表为空或重复")
        counts = {}
        for r in regs:
            b = r % banks
            counts[b] = counts.get(b, 0) + 1
        rounds = max(counts.values())
        return rounds, f"寄存器 {['r'+str(r) for r in regs]} 对 {banks} 取模分布为 {counts}，最大单 bank 冲突 = {rounds}，最少需 {rounds} 个周期"

    if ex == "smem_bank":
        banks = int(_to_number(args["bank数"]))
        return _eval_smem_bank(stem, banks)

    if ex == "gemm":
        m, n, k, flop = [int(_to_number(args[x])) for x in ("输出行数", "输出列数", "K步", "每次乘加FLOP")]
        metric = args["口径"]
        ensure(flop == 2 and ("忽略输出" in stem or "只" in stem or "不计" in stem), "需确认忽略输出流量且 1 FMA=2 FLOP")
        ensure(not re.search(r"计入输出|写回流量|包括写|包含输出|同时写|含输出", stem), "含输出写回流量")
        ensure(("每字节" in stem or "flop/b" in lo or "每个输入字节" in stem) == (metric == "每字节"), "口径不匹配")
        flops = 2 * m * n * k
        loads = (m + n) * k
        if metric == "每标量":
            ensure(unit in ("", "FLOP") and ("标量" in stem or "元素" in stem), "单位非每标量 FLOP")
            val = F(flops, loads)
            return val, f"总 FLOP = 2×{m}×{n}×{k} = {flops}，输入标量 = ({m}+{n})×{k} = {loads}，FLOP/标量 = {val}"
        ensure(unit in ("", "FLOP/B") and bool(re.search(r"float|fp32|half|fp16", lo)), "缺数据类型或单位不符")
        eb = 2 if re.search(r"half|fp16", lo) else 4
        val = F(flops, loads * eb)
        return val, f"总 FLOP = {flops}，输入字节 = {loads}×{eb} = {loads*eb} B，算术强度 = {val} FLOP/B"

    if ex == "gemm_smem":
        ar, ac, br, bc, bufs, eb = [int(_to_number(args[x])) for x in ("A行", "A列", "B行", "B列", "缓冲套数", "元素字节")]
        ensure(min(ar, ac, br, bc, bufs, eb) > 0 and ac == br, "矩阵子块维度不匹配")
        total_b = (ar * ac + br * bc) * eb * bufs
        if unit == "KiB":
            val = F(total_b, 1024)
            return val, f"({ar}×{ac} + {br}×{bc})×{eb} B × {bufs} 套 = {total_b} B = {val} KiB"
        ensure(unit in ("B", ""), "单位不符")
        return total_b, f"({ar}×{ac} + {br}×{bc})×{eb} B × {bufs} 套 = {total_b} B"

    if ex == "groups":
        ensure("输出" in stem and "输入" in stem and bool(re.search(r"矩形|块组|行.*列", stem)), "缺少矩形块组结构")
        r, c, k = [int(_to_number(args[x])) for x in ("块行数", "块列数", "K段数")]
        ensure(min(r, c, k) > 0, "块数须为正")
        val = (r + c) * k
        return val, f"{r}×{c} 输出块组在 {k} 段 K 中加载的不同输入块 = ({r}+{c})×{k} = {val} 块"

    if ex == "conv":
        ensure("内部" in stem and not re.search(r"边缘|边角|边界|零填|补零|padding|跨边界|多通道", lo), "非无边界内部单通道卷积")
        h, w, kh, kw = [int(_to_number(args[x])) for x in ("输出行数", "输出列数", "核高", "核宽")]
        st = 1 if args["步长"] == "默认" else int(_to_number(args["步长"]))
        dil = 1 if args["膨胀率"] == "默认" else int(_to_number(args["膨胀率"]))
        ensure(min(h, w, kh, kw, st, dil) > 0 and dil == 1 and st <= min(kh, kw), "可能存在覆盖空洞")
        in_h = (h - 1) * st + (kh - 1) * dil + 1
        in_w = (w - 1) * st + (kw - 1) * dil + 1
        val = in_h * in_w
        return val, f"输入邻域高 = {in_h}、宽 = {in_w}，不同输入元素总数 = {in_h}×{in_w} = {val}"

    if ex == "conv_1d":
        ensure(unit == "pair", "选项非有序对")
        return _eval_conv_1d(stem)

    if ex == "ieee":
        sign = int(_to_number(args["符号位"]))
        exp = int(_to_number(args["指数字段"]))
        bias = 127 if args["偏置"] == "默认" else int(_to_number(args["偏置"]))
        ensure(not unit and sign in (0, 1) and 0 < exp < 255 and bias == 127, "非标准 FP32 正规数")
        bits = re.findall(r"(?<!\d)([01]{3,23})(?:…|\.\.\.)0(?!\d)", stem)
        ensure(len(bits) == 1, "未唯一识别尾数位串")
        frac = F(0)
        for idx_b, ch in enumerate(bits[0], 1):
            if ch == "1":
                frac += F(1, 1 << idx_b)
        actual_e = exp - bias
        val = (-1 if sign else 1) * (1 + frac) * (F(2) ** actual_e)
        return val, f"符号位 {sign}，指数 {exp}-{bias}={actual_e}，尾数 1+{frac}={1+frac}，数值 = {val}"

    if ex == "fp32":
        ensure(unit == "pair" and not re.search(r"乘|除|[/÷×]", stem), "超出 FP32 加减有序对范围")
        return _eval_fp32_pair(stem)

    if ex == "pipeline":
        ensure(len({form[k] for k in ("批数", "第一段", "第二段", "第三段")}) == 4, "缺少独立的批数与三段时间")
        n = int(_to_number(args["批数"]))
        s1, s2, s3 = [_to_number(args[k]) for k in ("第一段", "第二段", "第三段")]
        sched = args["调度"]
        stem_units = set(re.findall(r"(?<![A-Za-z])(?:ms|μs|ns|us|s)\b", stem))
        ensure(unit in TIME_UNITS and stem_units == {unit} and n > 0 and min(s1, s2, s3) > 0, "时间单位不一致或无效")
        if sched == "严格串行":
            ensure("串行" in stem and "重叠" not in stem, "未明确严格串行")
            val = n * (s1 + s2 + s3)
            return val, f"严格串行：{n}×({s1}+{s2}+{s3}) = {val} {unit}"
        ensure(
            ("重叠" in stem or "并行" in stem or "流水" in stem)
            and ("独立" in stem or "理想" in stem or "完全" in stem)
            and not re.search(r"不可|不能|不得|无法|不允许|不重叠|共享同一", stem),
            "未满足独立资源理想重叠前提",
        )
        val = (s1 + s2 + s3) + (n - 1) * max(s1, s2, s3)
        return val, f"三段理想重叠：({s1}+{s2}+{s3}) + ({n}-1)×max({s1},{s2},{s3}) = {val} {unit}"

    if ex == "roofline":
        ai = _to_number(args["算术强度"])
        bw = _to_number(args["显存带宽"])
        peak = _to_number(args["峰值算力"])
        ensure(ai > 0 and bw > 0 and peak > 0, "参数须为正")
        bw_u = index[form["显存带宽"]].kind
        pk_u = index[form["峰值算力"]].kind
        ensure(bw_u == "gb/s" and pk_u in ("tflop/s", "gflop/s"), "单位需为 GB/s 与 TFLOP/s 或 GFLOP/s")
        # ai (FLOP/B) * bw (GB/s) = GFLOP/s = (ai*bw)/1000 TFLOP/s
        mem_cap_gflops = F(ai) * F(bw)
        peak_gflops = F(peak) * (1000 if pk_u == "tflop/s" else 1)
        best_gflops = min(mem_cap_gflops, peak_gflops)
        if unit == "TFLOP/s":
            val = best_gflops / 1000
            return val, f"带宽上限 = {ai}×{bw}/1000 = {float(mem_cap_gflops/1000):.4g} TFLOP/s，峰值 = {float(peak_gflops/1000):.4g} TFLOP/s，取小得 {val} TFLOP/s"
        ensure(unit in ("GFLOP/s", ""), "目标单位不符")
        return best_gflops, f"带宽上限 = {ai}×{bw} = {mem_cap_gflops} GFLOP/s，峰值 = {peak_gflops} GFLOP/s，取小得 {best_gflops} GFLOP/s"

    raise ValueError(f"未注册的执行器: {ex}")


# ---------------------------------------------------------------------------
# 6. Multi-Choice Quantitative Evidence Helper (Non-Destructive, High-Precision)
# ---------------------------------------------------------------------------

def build_multichoice_evidence(q: str) -> str:
    """Compute verified exact arithmetic & boundary facts for quantitative Single & Multi choice questions.

    Non-destructive: never overrides letters blindly; injects verified textbook calculations
    into context so 4B retains full semantic & cross-option judgment without arithmetic errors.
    """
    import math
    import search

    ch = search.parse(q)
    if not ch:
        return ""
    stem = protect_math_text(ch["stem"])
    full = protect_math_text(q)
    lo = full.lower()
    stem_lo = stem.lower()
    notes = []

    # Pattern 1: Tiled GEMM (TM, TN, TK or square TILE×TILE / TILE_WIDTH=T with float/half)
    m_out = re.search(r"(\d+)\s*[×x*]\s*(\d+)\s*(?:个)?输出", stem)
    m_k = re.search(r"k\s*(?:方向|维|步|推进|步长|分块)?\s*(?:推进|为|=|是)?\s*(\d+)", lo)
    m_sq = re.search(r"(?:tile_?width|分块|tile)[^0-9]{0,10}(\d+)\s*[×x*]\s*(\d+)", lo)
    tw_vals = sorted({int(x) for x in re.findall(r"tile_?width\s*=\s*(\d+)", lo) if 2 <= int(x) <= 256})
    if m_out and m_k and re.search(r"gemm|矩阵|分块|flop|标量", lo):
        tm, tn, tk = int(m_out.group(1)), int(m_out.group(2)), int(m_k.group(1))
        eb = 2 if re.search(r"fp16|half", lo) else 4
        flops = 2 * tm * tn * tk
        loads = (tm + tn) * tk
        fpl = F(flops, loads)
        fpb = F(flops, loads * eb)
        notes.append(
            f"分块 GEMM 精确核算（TM={tm}, TN={tn}, TK={tk}, 标量={eb} B, 1 FMA=2 FLOP）："
            f"总 FLOP = 2×{tm}×{tn}×{tk} = {flops}；"
            f"A、B 各读一次总标量 = ({tm}+{tn})×{tk} = {loads}（共 {loads*eb} B）；"
            f"平均每次标量加载 = {flops}/{loads} = {fpl}（≈{float(fpl):.4f}）FLOP；"
            f"算术强度 = {flops}/{loads*eb} = {fpb}（≈{float(fpb):.4f}）FLOP/B。"
        )
    elif (tw_vals or (m_sq and int(m_sq.group(1)) == int(m_sq.group(2)))) and re.search(r"矩阵|gemm|phase|阶段|共享内存|flop|ds_m|tiled", lo):
        ts = tw_vals if tw_vals else [int(m_sq.group(1))]
        eb = 2 if re.search(r"fp16|half", lo) else 4
        smem_kb_m = re.search(r"共享内存[^0-9]{0,8}(\d+)\s*(?:kb|kib)", lo)
        smem_cap = int(smem_kb_m.group(1)) * 1024 if smem_kb_m else 0
        for t in ts[:3]:
            tpb = t * t
            flops = 2 * t * t * t
            loads = 2 * t * t
            sm_b = loads * eb
            extra_sm = f"，若每 SM 共享内存 {smem_cap//1024} KB 则按共享内存最多驻留 {smem_cap//sm_b} 块" if smem_cap and sm_b else ""
            notes.append(
                f"方形分块 GEMM 精确核算（TILE_WIDTH={t}，每块 {t}×{t}={tpb} 线程，标量={eb} B）："
                f"每个 phase 共加载 M、N 两个 tile 计 2×{tpb}={loads} 次标量加载（两块共享内存共 2×{t}×{t}×{eb}={sm_b} B={sm_b/1024:g} KB{extra_sm}），"
                f"总乘加浮点运算 = {tpb}×(2×{t}) = 2×{t}³ = {flops} FLOP（平均每次标量加载对应 {t} 次乘加/FLOP）。"
            )

    # Pattern 1a: K-loop tiling rounds & zero-padding (e.g. K=35, block width 16)
    m_kpad = re.search(r"k\s*=\s*(\d+)[^0-9]{0,12}(?:块宽|分块|tile_?width|步长)\s*(?:为|=)?\s*(\d+)", stem_lo)
    if m_kpad and re.search(r"矩阵|分块|乘加|超界|零替代|补零", stem):
        k_tot, tk = int(m_kpad.group(1)), int(m_kpad.group(2))
        if tk > 0 and k_tot > 0:
            rounds = (k_tot + tk - 1) // tk
            last_valid = k_tot - (rounds - 1) * tk
            last_pad = tk - last_valid
            notes.append(
                f"K 维分块推进核算（K={k_tot}, 块宽={tk}）：总推进轮数 = ceil({k_tot}/{tk}) = {rounds} 轮；"
                f"前 {rounds-1} 轮各含 {tk} 项有效输入，最后一轮有效项 = {last_valid}、超界补零项 = {last_pad}；"
                f"每轮均执行 {tk} 项乘加时，每输出元素共执行 {rounds}×{tk} = {rounds*tk} 次乘加（其中有效 {k_tot} 次，补零无效 {last_pad} 次）。"
            )

    # Pattern 1b: 2D Grid/Block launch over W×H image/matrix
    m_blk2d = re.search(r"(\d+)\s*[×x*]\s*(\d+)\s*线程块|dimblock\s*\(\s*(\d+)\s*,\s*(\d+)", lo)
    m_img = re.search(r"宽\s*(\d+)\s*[、,，与和]\s*高\s*(\d+)|(\d+)\s*[×x*]\s*(\d+)\s*(?:的)?(?:灰度图|图像|像素)", stem)
    if m_blk2d and m_img:
        bx = int(m_blk2d.group(1) or m_blk2d.group(3))
        by = int(m_blk2d.group(2) or m_blk2d.group(4))
        w = int(m_img.group(1) or m_img.group(3))
        h = int(m_img.group(2) or m_img.group(4))
        if 1 <= bx <= 1024 and 1 <= by <= 1024 and bx * by <= 1024 and w > 0 and h > 0:
            gx = (w + bx - 1) // bx
            gy = (h + by - 1) // by
            tpb = bx * by
            tot = gx * gy * tpb
            notes.append(
                f"二维 Grid/Block 精确核算（图宽 W={w}、高 H={h}，线程块 ({bx},{by},1) 每块 {tpb} 线程）："
                f"DimGrid = (ceil({w}/{bx}), ceil({h}/{by}), 1) = ({gx}, {gy}, 1)，共 {gx*gy} 块、总线程数 = {gx}×{gy}×{tpb} = {tot}（图像像素 {w*h}，超出 {tot - w*h} 个越界线程需边界判断）。"
            )

    # Pattern 1c: 2D/3D Block thread linearization & warp partitioning
    m_bdim = re.search(r"(?:blockdim\s*=|dim3\s+\w+|dimblock|blockdim)\s*\(\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+))?\s*\)", lo)
    if m_bdim and re.search(r"线性|行主序|行优先|warp|编号|threadidx", lo):
        bx, by, bz = int(m_bdim.group(1)), int(m_bdim.group(2)), int(m_bdim.group(3) or 1)
        tot = bx * by * bz
        nwarps = (tot + 31) // 32
        extra_pts = []
        for tx_s, ty_s in re.findall(r"(?:threadidx\.x|tx)\s*=\s*(\d+)\s*[,，]\s*(?:threadidx\.y|ty)\s*=\s*(\d+)", lo):
            tx, ty = int(tx_s), int(ty_s)
            extra_pts.append(f"(tx={tx},ty={ty})→ty×blockDim.x+tx={ty}×{bx}+{tx}={ty*bx+tx}")
        for tx_s, ty_s, tz_s in re.findall(r"threadidx\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+))?\s*\)", lo):
            tx, ty, tz = int(tx_s), int(ty_s), int(tz_s or 0)
            extra_pts.append(f"({tx},{ty},{tz})→({tz}×{by}+{ty})×{bx}+{tx}={(tz*by+ty)*bx+tx}")
        pt_txt = ("；具体点：" + "，".join(extra_pts)) if extra_pts else ""
        notes.append(
            f"CUDA 线程块线性化规则（blockDim=({bx},{by},{bz})，共 {tot} 线程，按行主序 x 维变化最快）："
            f"2D 线性编号公式为 tid = ty * blockDim.x + tx（3D 为 tz*blockDim.x*blockDim.y + ty*blockDim.x + tx）；"
            f"warp 大小 32，共划分为 ceil({tot}/32) = {nwarps} 个 warp，warp 内线程编号从 0 连续递增{pt_txt}。"
        )

    # Pattern 1d: Pitched 2D row-major offset (pitch=P, block=(bx,by), blockIdx=(gx,gy), threadIdx=(tx,ty))
    m_pitch = re.search(r"(?:实际按|跨度为|pitch\s*=)\s*(\d+)\s*个?元素", stem_lo)
    m_b2 = re.search(r"块为\s*(\d+)\s*[×x*]\s*(\d+)", stem)
    m_g2 = re.search(r"块号\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", stem)
    m_t2 = re.search(r"线程号\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", stem)
    if m_pitch and m_b2 and m_g2 and m_t2:
        pitch = int(m_pitch.group(1))
        bx, by = int(m_b2.group(1)), int(m_b2.group(2))
        gx, gy = int(m_g2.group(1)), int(m_g2.group(2))
        tx, ty = int(m_t2.group(1)), int(m_t2.group(2))
        col = gx * bx + tx
        row = gy * by + ty
        off = row * pitch + col
        notes.append(
            f"二维带行填充偏移精确核算（块尺寸 bx={bx}, by={by}，块号 (gx={gx}, gy={gy})，线程号 (tx={tx}, ty={ty})，行步长 pitch={pitch}）："
            f"全局列 col = gx×bx + tx = {gx}×{bx}+{tx} = {col}，全局行 row = gy×by + ty = {gy}×{by}+{ty} = {row}；"
            f"行主序元素偏移 = row×pitch + col = {row}×{pitch} + {col} = {off}。"
        )

    # Pattern 1e: Row-major R×C matrix transpose 1D index
    m_tr = re.search(r"(\d+)\s*[×x*]\s*(\d+)\s*(?:的)?(?:行主序|行优先)[^0-9]{0,20}转置[^0-9]{0,25}下标\s*(\d+)", stem)
    if m_tr:
        R, C, idx = int(m_tr.group(1)), int(m_tr.group(2)), int(m_tr.group(3))
        if R > 0 and C > 0 and 0 <= idx < R * C:
            r, c = divmod(idx, C)
            b_idx = c * R + r
            notes.append(
                f"矩阵转置一维下标精确核算（A 为 {R}×{C} 行主序，B=Aᵀ 为 {C}×{R} 行主序）："
                f"A 中一维下标 {idx} 对应行列 (r, c) = divmod({idx}, {C}) = ({r}, {c})；"
                f"转置到 B 中位于 ({c}, {r})，一维下标 = c×{R} + r = {c}×{R} + {r} = {b_idx}。"
            )

    # Pattern 1f: 1D/2D Warp divergence & boundary active-lane enumeration
    m_wdiv2d = re.search(r"(\d+)\s*[×x*]\s*(\d+)\s*线程块[^0-9]{0,30}x\s*(?:小于|<)\s*(\d+)\s*(?:且|和|&&)\s*y\s*(?:小于|<)\s*(\d+)", stem_lo)
    if m_wdiv2d:
        bx, by, xlim, ylim = int(m_wdiv2d.group(1)), int(m_wdiv2d.group(2)), int(m_wdiv2d.group(3)), int(m_wdiv2d.group(4))
        tot = bx * by
        if 1 <= tot <= 1024:
            nwarps = (tot + 31) // 32
            div_w, full_t, full_f = [], [], []
            for w in range(nwarps):
                vals = []
                for lane in range(32):
                    tid = w * 32 + lane
                    if tid >= tot:
                        break
                    y, x = divmod(tid, bx)
                    vals.append(x < xlim and y < ylim)
                if all(vals): full_t.append(w)
                elif not any(vals): full_f.append(w)
                else: div_w.append(w)
            notes.append(
                f"二维块 Warp 分歧精确枚举（块 {bx}×{by}={tot} 线程，x 最快线性化，共 {nwarps} 个 warp，条件 x<{xlim} 且 y<{ylim}）："
                f"全真 warp={full_t}（{len(full_t)}个）、全假 warp={full_f}（{len(full_f)}个）、同时含真和假的分歧 warp={div_w}（共 {len(div_w)} 个）。"
            )
    m_wdiv1d = re.search(
        r"(?:块内有|每块(?:有|含)?|blockdim\.x\s*=\s*)\s*(\d+)\s*(?:个?线程)?[^0-9]{0,25}if\s*\(\s*(?:threadidx\.x|tid|lane|tx)\s*(<=|<|>=|>)\s*(\d+)\s*\)",
        stem_lo,
    )
    if m_wdiv1d:
        tot, op1, klim = int(m_wdiv1d.group(1)), m_wdiv1d.group(2), int(m_wdiv1d.group(3))
        if 1 <= tot <= 1024:
            nwarps = (tot + 31) // 32
            desc = []
            div_cnt = 0
            for w in range(nwarps):
                tids = [t for t in range(w * 32, min(tot, (w + 1) * 32))]
                if op1 == "<":
                    trues = sum(1 for t in tids if t < klim)
                elif op1 == "<=":
                    trues = sum(1 for t in tids if t <= klim)
                elif op1 == ">":
                    trues = sum(1 for t in tids if t > klim)
                else:
                    trues = sum(1 for t in tids if t >= klim)
                falses = len(tids) - trues
                if trues > 0 and falses > 0:
                    div_cnt += 1
                desc.append(f"warp{w}(tid {tids[0]}..{tids[-1]}，共{len(tids)}线程:{trues}真/{falses}假)")
            notes.append(
                f"一维块 Warp 条件精确枚举（总 {tot} 线程，条件 tid{op1}{klim}，共 {nwarps} 个 warp）："
                + "；".join(desc) + f"。按实际存在线程统计，同时含真和假的分歧 warp 数为 {div_cnt} 个。"
            )

    # Pattern 1g: Warp partial-lane or offset-stride 32B sector / 128B cache-line enumerator
    m_lane_rng = re.search(r"lane\s*(\d+)\s*(?:至|到|-|–|~)\s*(\d+)|线程\s*t\s*取\s*(\d+)\s*(?:至|到|-|–|~)\s*(\d+)", stem_lo)
    _idx_v = r"(?:threadidx\.x|tid|lane|tx|t|i)"
    m_arr_idx = re.search(
        rf"\b\w+\s*\[\s*(?:(\d+)\s*[*×]\s*{_idx_v}(?:\s*\+\s*(\d+))?|{_idx_v}\s*[*×]\s*(\d+)(?:\s*\+\s*(\d+))?|{_idx_v}\s*\+\s*(\d+)|{_idx_v})\s*\]",
        stem_lo,
    )
    if m_arr_idx and re.search(r"warp|扇区|sector|段|缓存行|对齐", stem_lo) and "bank" not in stem_lo:
        l0 = int(m_lane_rng.group(1) or m_lane_rng.group(3)) if m_lane_rng else 0
        l1 = int(m_lane_rng.group(2) or m_lane_rng.group(4)) if m_lane_rng else 31
        step = int(m_arr_idx.group(1) or m_arr_idx.group(3) or 1)
        off_elem = int(m_arr_idx.group(2) or m_arr_idx.group(4) or m_arr_idx.group(5) or 0)
        eb = 8 if re.search(r"double|fp64|(?<!\d)8\s*字节", stem_lo) else (2 if re.search(r"\bhalf\b|fp16|(?<!\d)2\s*字节", stem_lo) else 4)
        if 0 <= l0 <= l1 <= 31 and step > 0:
            addrs = [((step * t + off_elem) * eb) for t in range(l0, l1 + 1)]
            sec32 = sorted({(a + j) // 32 for a in addrs for j in range(eb)})
            cl128 = sorted({(a + j) // 128 for a in addrs for j in range(eb)})
            notes.append(
                f"Warp 访存扇区/缓存行精确枚举（活跃 lane {l0}..{l1} 共 {l1-l0+1} 线程，下标 {step}*t+{off_elem}，元素 {eb} B，首址对齐）："
                f"字节范围 [{min(addrs)}, {max(addrs)+eb})；"
                f"涉及 32 B 扇区 = {sec32}（共 {len(sec32)} 个，总传输 {len(sec32)*32} B，有效 {len(addrs)*eb} B）；"
                f"涉及 128 B 缓存行 = {cl128}（共 {len(cl128)} 行）。"
            )

    # Pattern 1h: 32-Bank Shared Memory column/2D-array stride conflict (gcd rule)
    m_sm2d = re.search(r"(?:float|int|uint32_t|int32_t)\s+(\w+)\s*\[\s*(\d+)\s*\]\s*\[\s*(\d+)\s*\]", stem_lo)
    if m_sm2d and "bank" in stem_lo:
        arr_n, r2d, c2d = m_sm2d.group(1), int(m_sm2d.group(2)), int(m_sm2d.group(3))
        m_col_acc = re.search(r"\[\s*(?:lane|threadidx\.x|threadidx\.y|tid|tx|ty|t|i|row)\s*\]\s*\[\s*(\d+)\s*\]", stem_lo)
        m_row_acc = re.search(r"\[\s*(\d+)\s*\]\s*\[\s*(?:lane|threadidx\.x|threadidx\.y|tid|tx|ty|t|i|col)\s*\]", stem_lo)
        if m_col_acc and r2d >= 32:
            col_i = int(m_col_acc.group(1))
            g2d = math.gcd(c2d, 32)
            notes.append(
                f"32-Bank 共享内存二维数组列访问精确核算（{arr_n}[{r2d}][{c2d}]，4字节/元素）："
                f"线程 t 访问 {arr_n}[t][{col_i}]，字节地址 = (t×{c2d}+{col_i})×4，4字节字偏移 = t×{c2d}+{col_i}，"
                f"bank 号 = (t×{c2d}+{col_i}) % 32。因 gcd({c2d}, 32) = {g2d}，"
                + ("32 个线程落入 32 个不同 bank，无冲突（0 路）！" if g2d == 1 else f"32 个线程映射至 {32//g2d} 个 bank，每个 bank 被 {g2d} 个线程访问不同地址，产生 {g2d} 路 Bank Conflict！")
            )
        elif m_row_acc and c2d >= 32:
            row_i = int(m_row_acc.group(1))
            notes.append(
                f"32-Bank 共享内存二维数组行访问精确核算（{arr_n}[{r2d}][{c2d}]，4字节/元素）："
                f"线程 t 访问 {arr_n}[{row_i}][t]，字偏移步长 = 1，bank 号 = ({row_i}×{c2d}+t) % 32，32 个线程落入 32 个不同 bank，无冲突（0 路）！"
            )
    elif "bank" in stem_lo and re.search(r"float|int|uint32_t|int32_t|(?<!\d)4\s*字节", stem_lo) and not re.search(r"double|fp64|(?<!\d)8\s*字节|half|fp16|(?<!\d)2\s*字节", stem_lo):
        m_1ds = re.search(
            r"(\w+)\s*\[\s*(?:(?:lane|threadidx\.x|tid|tx|t|i)\s*[*×]\s*(\d+)|(\d+)\s*[*×]\s*(?:lane|threadidx\.x|tid|tx|t|i))(?:\s*\+\s*(\d+))?\s*\]",
            stem_lo,
        )
        if m_1ds:
            arr1, st1, off1 = m_1ds.group(1), int(m_1ds.group(2) or m_1ds.group(3)), int(m_1ds.group(4) or 0)
            g1 = math.gcd(st1, 32)
            notes.append(
                f"32-Bank 共享内存一维步长访问精确核算（{arr1}[t×{st1}+{off1}]，4字节/元素）："
                f"bank 号 = (t×{st1}+{off1}) % 32，gcd({st1}, 32) = {g1}，"
                + ("无冲突（0 路）！" if g1 == 1 else f"32 个线程映射至 {32//g1} 个 bank，产生 {g1} 路 Bank Conflict！")
            )
    if re.search(r"32\s*个?\s*bank", stem_lo) and re.search(r"每行.*(?:元素|步长|跨度)|第\s*t\s*行", stem_lo):
        cand_nums = sorted({int(x) for x in re.findall(r"\b(\d{1,4})\b", full) if 2 <= int(x) <= 2048})
        stride_notes = [f"步长={s}: gcd({s},32)={math.gcd(s,32)}({'无冲突/落32个不同bank' if math.gcd(s,32)==1 else f'{math.gcd(s,32)}路冲突'})" for s in cand_nums if s not in (32, 2)]
        notes.append(
            "32-Bank 共享内存列访问精确规则：线程 t 访问第 t 行同一列时，bank 号 = (t×stride + col) mod 32。"
            "32 个线程恰好落在 32 个不同 bank（完全无冲突）当且仅当 gcd(stride, 32) = 1（即每行物理元素数 stride 为奇数）！"
            + (" 候选步长核对：" + "；".join(stride_notes[:8]) if stride_notes else "")
        )

    # Pattern 1i: Grid-stride / Persistent kernel / Cyclic block-tile assignment enumerator
    m_for = re.search(r"for\s*\(\s*i\s*=\s*(\d+)\s*;\s*i\s*<\s*(\d+)\s*;\s*i\s*\+=\s*(\d+)\s*\)", stem_lo)
    if m_for:
        st_i, lim_i, step_i = int(m_for.group(1)), int(m_for.group(2)), int(m_for.group(3))
        if step_i > 0 and lim_i > st_i and (lim_i - st_i) // step_i <= 1000:
            seq = list(range(st_i, lim_i, step_i))
            notes.append(f"Grid-stride 循环精确枚举（初值 {st_i}, 上界 <{lim_i}, 步长 {step_i}）：共 {len(seq)} 次，序列 = {seq[:10]}{'...' if len(seq)>10 else ''}，最后一次下标 = {seq[-1]}（下一项 {seq[-1]+step_i} >= {lim_i} 退出）。")
    m_pers = re.search(r"(\d+)\s*个?(?:输出)?\s*(?:tile|片数据)[^0-9]{0,20}(\d+)\s*个?(?:常驻)?\s*(?:program|块)", stem_lo)
    if not m_pers:
        m_pers2 = re.search(r"(\d+)\s*个?(?:常驻)?\s*(?:program|块)[^0-9]{0,15}(\d+)\s*个?(?:输出)?\s*(?:tile|片)", stem_lo)
        if m_pers2:
            n_tiles, n_prog = int(m_pers2.group(2)), int(m_pers2.group(1))
        else:
            n_tiles, n_prog = 0, 0
    else:
        n_tiles, n_prog = int(m_pers.group(1)), int(m_pers.group(2))
    if n_tiles > 0 and n_prog > 0 and n_tiles <= 500 and re.search(r"pid|k\s*\+=|b\s*[+＋]\s*\d|领取|循环|依次", stem_lo):
        parts = []
        for p in range(min(n_prog, 16)):
            seq = list(range(p, n_tiles, n_prog))
            parts.append(f"pid/块{p}: {len(seq)}个 {seq}")
        notes.append(f"循环领取/分配精确枚举（共 {n_tiles} 个任务，{n_prog} 个执行体，步长 {n_prog}）：" + "；".join(parts) + "。")
    m_gs = re.search(r"启动\s*(\d+)\s*个?线程.*小于\s*(\d+)", stem)
    if m_gs and re.search(r"t\+\d+", stem_lo):
        nth, nlim = int(m_gs.group(1)), int(m_gs.group(2))
        if nth > 0 and nlim > 0:
            q_cnt, r_cnt = divmod(nlim, nth)
            notes.append(
                f"Grid-stride 线程负载精确核算（共 {nth} 线程处理 {nlim} 个元素 [0,{nlim})）："
                f"divmod({nlim}, {nth}) = ({q_cnt}, {r_cnt}) → 线程 0..{r_cnt-1}（共 {r_cnt} 个）各处理 {q_cnt+1} 个元素，"
                f"线程 {r_cnt}..{nth-1}（共 {nth-r_cnt} 个）各处理 {q_cnt} 个元素。"
            )

    # Pattern 1j: Multi-round per-block contiguous chunk indexing (e.g. block 2, thread 9, round 3 of 64 threads handling 192 elems)
    m_br = re.search(r"每块含?\s*(\d+)\s*个?线程[^0-9]{0,15}连续处理\s*(\d+)\s*个?元素[^0-9]{0,25}块\s*(\d+)\s*中?线程\s*(\d+)\s*在?第\s*([1-9一二三四五])\s*轮", stem)
    if m_br:
        tpb, per_blk, bid, tid, r_raw = int(m_br.group(1)), int(m_br.group(2)), int(m_br.group(3)), int(m_br.group(4)), m_br.group(5)
        rmap = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5}
        rnd = rmap.get(r_raw, int(r_raw) if r_raw.isdigit() else 1)
        ans = bid * per_blk + (rnd - 1) * tpb + tid
        notes.append(
            f"分块多轮连续访存精确核算（每块 {tpb} 线程、共处理 {per_blk} 元素，块 {bid} 起点 = {bid}×{per_blk} = {bid*per_blk}）："
            f"第 {rnd} 轮偏移 = ({rnd}-1)×{tpb} = {(rnd-1)*tpb}，加线程号 {tid} → 下标 = {bid*per_blk} + {(rnd-1)*tpb} + {tid} = {ans}。"
        )

    # Pattern 1k: Halving reduction first partial-warp round
    m_red = re.search(r"(\d+)\s*个?线程[^0-9]{0,12}折半归约", stem)
    if m_red and re.search(r"warp|部分线程", stem_lo):
        nt = int(m_red.group(1))
        if nt >= 64 and (nt & (nt - 1)) == 0:
            r = 1
            lim = nt // 2
            steps = []
            first_part = None
            while lim >= 1:
                steps.append(f"第{r}轮:tid<{lim}")
                if lim < 32 and first_part is None:
                    first_part = r
                lim //= 2
                r += 1
            notes.append(f"折半归约轮次精确枚举（{nt} 线程，warp=32）：" + "，".join(steps[:7]) + f" → 首次出现单个 warp 内仅部分线程活跃（tid<16）是在第 {first_part} 轮。")

    # Pattern 1l: 2-stage pipeline overlap + Roofline (single & before/after) + Traffic reduction AI ratio
    m_p2 = re.search(r"两(?:个)?独立阶段[^0-9]{0,30}(\d+(?:\.\d+)?)\s*(ms|μs|us|ns|s)[、,，与和]\s*(\d+(?:\.\d+)?)\s*(?:ms|μs|us|ns|s)[^0-9]{0,35}(\d+)\s*批", stem_lo)
    if m_p2:
        s1, u_p2, s2, nb = float(m_p2.group(1)), m_p2.group(2), float(m_p2.group(3)), int(m_p2.group(4))
        tot_t = (s1 + s2) + (nb - 1) * max(s1, s2)
        notes.append(f"两阶段双缓冲流水重叠精确核算（每批 {s1:g} {u_p2} + {s2:g} {u_p2}，共 {nb} 批）：最短总耗时 = ({s1:g}+{s2:g}) + ({nb}-1)×max({s1:g},{s2:g}) = {tot_t:g} {u_p2}。")
    m_rf2 = re.search(r"峰值(?:为)?\s*(\d+(?:\.\d+)?)\s*tflop/s[^0-9]{0,15}带宽\s*(\d+(?:\.\d+)?)\s*gb/s[^0-9]{0,20}优化前[^0-9]{0,10}(\d+(?:\.\d+)?)\s*flop/b[^0-9]{0,15}优化后\s*(\d+(?:\.\d+)?)\s*flop/b", stem_lo)
    if m_rf2:
        pk, bw, ai1, ai2 = float(m_rf2.group(1)), float(m_rf2.group(2)), float(m_rf2.group(3)), float(m_rf2.group(4))
        ridge = (pk * 1000.0) / bw
        p1 = min(pk, ai1 * bw / 1000.0)
        p2 = min(pk, ai2 * bw / 1000.0)
        notes.append(
            f"Roofline 双点对比精确核算（峰值 {pk:g} TFLOP/s，带宽 {bw:g} GB/s，拐点 = {ridge:g} FLOP/B）："
            f"优化前 AI={ai1:g} → min({ai1*bw/1000:g}, {pk:g}) = {p1:g} TFLOP/s；"
            f"优化后 AI={ai2:g} → min({ai2*bw/1000:g}, {pk:g}) = {p2:g} TFLOP/s；性能上界变为原来的 {p2/p1:g} 倍。"
        )
    elif re.search(r"roofline|拐点|算术强度|访存受限|计算受限|算力受限", stem_lo):
        m_pk = re.search(r"(\d+(?:\.\d+)?)\s*(tflop/s|gflop/s)", stem_lo)
        m_bw = re.search(r"(\d+(?:\.\d+)?)\s*gb/s", stem_lo)
        if m_pk and m_bw:
            pk_raw, pk_u = float(m_pk.group(1)), m_pk.group(2)
            bw_v = float(m_bw.group(1))
            pk_g = pk_raw * 1000.0 if pk_u == "tflop/s" else pk_raw
            if bw_v > 0:
                ridge = pk_g / bw_v
                ais = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*flop/b", stem_lo)]
                ai_desc = []
                for a in ais[:3]:
                    bound = "访存受限" if a < ridge else ("算力/计算受限" if a > ridge else "恰处拐点")
                    perf_g = min(pk_g, a * bw_v)
                    ai_desc.append(f"AI={a:g} FLOP/B → {bound}，上界={perf_g/1000.0:g} TFLOP/s（{perf_g:g} GFLOP/s）")
                notes.append(
                    f"Roofline 精确核算（峰值 {pk_raw:g} {pk_u.upper()}={pk_g:g} GFLOP/s，带宽 {bw_v:g} GB/s）："
                    f"拐点算术强度（Ridge Point）= {pk_g:g} / {bw_v:g} = {ridge:g} FLOP/B"
                    + ("；" + "；".join(ai_desc) if ai_desc else "") + "。"
                )
    m_trf = re.search(r"读\s*(\d+(?:\.\d+)?)\s*mb[、,，与和]\s*写\s*(\d+(?:\.\d+)?)\s*mb.{0,25}读流量减半", stem_lo)
    if m_trf:
        r0, w0 = float(m_trf.group(1)), float(m_trf.group(2))
        t0_mb, t1_mb = r0 + w0, r0 / 2.0 + w0
        notes.append(
            f"访存流量优化精确核算：原总流量 = {r0:g}+{w0:g} = {t0_mb:g} MB；读减半后 = {r0/2:g}+{w0:g} = {t1_mb:g} MB（减少 {t0_mb-t1_mb:g} MB，降幅 {(t0_mb-t1_mb)/t0_mb*100:.2f}%）；"
            f"总运算量不变时，算术强度变为原来的 {t0_mb:g}/{t1_mb:g} = {t0_mb/t1_mb:g} 倍（注意不是 2 倍，因为写流量未减半）。"
        )

    # Pattern 1m: Virtual memory page number & offset (e.g. 4 KiB / 4 KB = 4096 B)
    m_pg = re.search(r"(?:(\d+)\s*ki?b\s*页|页大小(?:为|是)?\s*(\d+)\s*ki?b)", stem_lo)
    if m_pg and re.search(r"虚拟地址|页号|页内偏移", full):
        pg_k = int(m_pg.group(1) or m_pg.group(2))
        pg_b = pg_k * 1024
        addrs = sorted({int(x) for x in re.findall(r"\b(\d{3,8})\b", stem)})
        if addrs:
            pg_desc = [f"地址 {a}: divmod({a},{pg_b}) → 页号={a//pg_b}, 页内偏移={a%pg_b}" for a in addrs[:6]]
            notes.append(f"虚拟页表精确核算（页大小 {pg_k} KiB = {pg_b} B）：" + "；".join(pg_desc) + "。")

    # Pattern 1n: Binary floating-point p-bit significand precision (ULP & exact representability)
    m_fpb = re.search(r"有效精度[^0-9]{0,12}(\d+)\s*位", stem)
    if m_fpb and re.search(r"二进制|浮点|区间|间距|精确表示", stem):
        p_bits = int(m_fpb.group(1))
        if 2 <= p_bits <= 24:
            m_iv = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*\)", stem)
            if m_iv:
                lo_v = int(m_iv.group(1))
                if lo_v > 0 and (lo_v & (lo_v - 1)) == 0:
                    exp_v = lo_v.bit_length() - 1
                    ulp = F(1, 1) * (F(2) ** (exp_v - (p_bits - 1)))
                    notes.append(f"二进制浮点间距（ULP）精确核算（含隐含首位共 {p_bits} 位有效精度，小数位 {p_bits-1} 位，区间 [{lo_v}, {2*lo_v}) 指数 e={exp_v}）：ULP = 2^({exp_v}-{p_bits-1}) = {ulp}（={float(ulp):g}）。")
            # Check exact representability of candidate numbers in options
            cands = []
            for o in ch["options"]:
                ot = o["text"]
                m_num = re.search(r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?(?:/\d+)?)(?![A-Za-z0-9.])", ot)
                if m_num:
                    try:
                        val = F(m_num.group(1))
                        if val == 0:
                            exact = True
                        else:
                            av = abs(val)
                            # Check denominator is power of 2 and odd part of numerator fits in p_bits
                            den = av.denominator
                            num = av.numerator
                            if (den & (den - 1)) != 0:
                                exact = False
                            else:
                                while num % 2 == 0:
                                    num //= 2
                                exact = num.bit_length() <= p_bits
                        cands.append(f"选项{o['letter']}({m_num.group(1)}):{'可精确表示' if exact else '不可精确表示'}")
                    except Exception:
                        pass
            if cands and "精确表示" in stem:
                notes.append(f"{p_bits} 位有效精度二进制浮点精确表示判定（须为 m×2^k 且奇数尾数 m < 2^{p_bits}={1<<p_bits}）：" + "；".join(cands) + "。")

    # Pattern 1o: DRAM Open-Row hit rate & Stream event finish time & Ascend C GlobalTensor byte offset
    m_dram = re.search(r"按序访问行号\s*([\d、,，\s]+)", stem)
    if m_dram and "命中率" in stem:
        seq = [int(x) for x in re.findall(r"\d+", m_dram.group(1))]
        if len(seq) >= 2:
            cur = None
            hits = 0
            trace = []
            for r in seq:
                if cur == r:
                    hits += 1
                    trace.append(f"{r}(命中)")
                else:
                    trace.append(f"{r}(未命中)")
                    cur = r
            notes.append(f"DRAM 行缓冲命中率精确核算（初始无打开行，序列 {seq}）：{'→'.join(trace)} → 命中 {hits}/{len(seq)} = {F(hits, len(seq))}（={hits/len(seq)*100:.2f}%）。")
    m_gt = re.search(r"setglobalbuffer\s*\(\s*ptr\s*\+\s*(\d+)\s*,\s*(\d+)\s*\)[^0-9]{0,30}\[\s*(\d+)\s*\]", stem_lo)
    if m_gt and "字节偏移" in stem:
        base_el, idx_el = int(m_gt.group(1)), int(m_gt.group(3))
        eb = 2 if re.search(r"\bhalf\b|fp16", stem_lo) else (8 if "double" in stem_lo else 4)
        notes.append(f"Ascend C GlobalTensor 偏移精确核算（首址 ptr+{base_el}，单元素 {eb} B）：gx[{idx_el}] 相对 ptr 为 {base_el}+{idx_el}={base_el+idx_el} 个元素，字节偏移 = ({base_el}+{idx_el})×{eb} = {(base_el+idx_el)*eb} B。")
    m_sax = re.search(r"y\[i\]\s*=\s*a\s*\*\s*x\[i\]\s*\+\s*y\[i\]", stem_lo)
    if m_sax and "算术强度" in stem and re.search(r"两次.*读.*一次.*写|2\s*flop", stem_lo):
        eb = 2 if re.search(r"fp16|half", stem_lo) else (8 if re.search(r"fp64|double", stem_lo) else 4)
        notes.append(f"SAXPY 算术强度精确核算（元素 {eb} B，2 次读取 + 1 次写回 = 3×{eb} = {3*eb} B，每元素 2 FLOP）：AI = 2 / {3*eb} = {F(2, 3*eb)} FLOP/B。")

    # Pattern 2: 1D/2D Convolution tile design (interior + edge/corner zero-padding halo)
    if re.search(r"卷积|掩码|滤波|convolution", lo):
        shapes = re.findall(r"(\d+)\s*[×x*]\s*(\d+)", stem)
        is_corner = bool(re.search(r"左上角|右上角|左下角|右下角|角块|角上|边界|越界|填零|补零", full))
        is_edge_non_corner = bool(re.search(r"(?:上|下|左|右)边缘非角点", stem))
        m_1d_oob = re.search(r"长\s*(\d+)\s*(?:的)?序列[^0-9]{0,15}宽\s*(\d+)", stem)
        if m_1d_oob and re.search(r"落在序列外|越界|超出", stem):
            L, W = int(m_1d_oob.group(1)), int(m_1d_oob.group(2))
            if W % 2 == 1 and L >= W:
                r = (W - 1) // 2
                oob = r * (r + 1)
                notes.append(f"一维居中滤波越界位置精确核算（序列长 L={L}，窗口宽 W={W}，半径 r={r}）：左端越界 {list(range(r,0,-1))} 合计 {r*(r+1)//2} 个，右端对称 {r*(r+1)//2} 个，全部输出合计越界 = {oob} 个。")
        if is_edge_non_corner and len(shapes) == 1:
            kh, kw = int(shapes[0][0]), int(shapes[0][1])
            rh = (kh - 1) // 2
            valid = (kh - rh) * kw
            m_sum = re.search(r"像素和为\s*(\d+(?:\.\d+)?)", stem)
            sum_txt = f"，像素和 {m_sum.group(1)} ÷ {valid} = {float(m_sum.group(1))/valid:g}" if m_sum else ""
            notes.append(f"图像单侧边缘非角点居中 {kh}×{kw} 滤波精确核算：一侧越界 {rh} 行，图内有效覆盖 ({kh}-{rh})×{kw} = {valid} 个像素{sum_txt}。")
        elif len(shapes) >= 2:
            (h1, w1), (h2, w2) = (int(shapes[0][0]), int(shapes[0][1])), (int(shapes[1][0]), int(shapes[1][1]))
            if h1 >= h2 and w1 >= w2:
                oh, ow, kh, kw = h1, w1, h2, w2
            else:
                oh, ow, kh, kw = h2, w2, h1, w1
            in_h, in_w = oh + kh - 1, ow + kw - 1
            rh, rw = (kh - 1) // 2, (kw - 1) // 2
            msg = (
                f"二维卷积精确核算（输出块 {oh}×{ow}={oh*ow}，掩码 {kh}×{kw}，步长 1，半径 ({rh},{rw})）："
                f"完整输入邻域尺寸 = ({oh}+{kh}-1)×({ow}+{kw}-1) = {in_h}×{in_w} = {in_h*in_w} 个不同输入位置（含输出 {oh*ow} + 周围光环 {in_h*in_w - oh*ow}）。"
            )
            if is_corner and kh % 2 == 1 and kw % 2 == 1:
                ch_in, cw_in = oh + rh, ow + rw
                valid_cnt = ch_in * cw_in
                pad_cnt = in_h * in_w - valid_cnt
                msg += (
                    f"若位于图像左上角（输出覆盖 [0,{oh-1}]×[0,{ow-1}]，居中卷积窗为 [-{rh},{oh-1+rh}]×[-{rw},{ow-1+rw}]）："
                    f"与原图有效区域相交 ({oh}+{rh})×({ow}+{rw}) = {ch_in}×{cw_in} = {valid_cnt} 个真实像素，"
                    f"越界需补零 {in_h*in_w} - {valid_cnt} = {pad_cnt} 个位置。"
                )
            notes.append(msg)
        elif len(shapes) == 1 and is_corner:
            kh, kw = int(shapes[0][0]), int(shapes[0][1])
            if kh % 2 == 1 and kw % 2 == 1 and 3 <= kh <= 15 and 3 <= kw <= 15:
                rh, rw = (kh - 1) // 2, (kw - 1) // 2
                ch_in, cw_in = 1 + rh, 1 + rw
                valid_cnt = ch_in * cw_in
                pad_cnt = kh * kw - valid_cnt
                notes.append(
                    f"单像素角点居中二维卷积精确核算（掩码 {kh}×{kw}，半径 ({rh},{rw})，左上角输出像素中心位于 (0,0)）："
                    f"窗口覆盖 [-{rh},{rh}]×[-{rw},{rw}] 共 {kh*kw} 个位置，其中与原图 [0,H-1]×[0,W-1] 相交的真实像素为 "
                    f"[0,{rh}]×[0,{rw}] 共 {ch_in}×{cw_in} = {valid_cnt} 个，越界需补零 {pad_cnt} 个（并非以 (1,1) 为中心）。"
                )

    # Pattern 2b: C/C++ integer ceiling division (n-1)/B + 1 == ceil(n/B)
    m_ceil = re.search(r"\(\s*n\s*-\s*1\s*\)\s*/\s*(\d+)\s*\+\s*1", lo)
    if m_ceil:
        b = int(m_ceil.group(1))
        notes.append(
            f"C/C++ 整数向上取整公式：对任意正整数 n，整数除法 (n-1)/{b}+1 恒等于 ceil(n/{b})。"
            f"特别地，当 n={b}k 恰好为 {b} 的倍数时，整数除法 ({b}k-1)/{b} = k-1（向零截断，非浮点 k-1/{b}），加 1 后仍严格等于 k = n/{b}。"
        )

    # Pattern 2c: Bandwidth / transfer time unit sanity check (X MB or X GB at Y GB/s)
    m_sz = re.search(r"(\d+(?:\.\d+)?)\s*(mb|gb)\b(?!/)", lo)
    m_gbs = re.search(r"(\d+(?:\.\d+)?)\s*gb/s\b", lo)
    if m_sz and m_gbs:
        sz_v, sz_u, gbs_v = float(m_sz.group(1)), m_sz.group(2), float(m_gbs.group(1))
        if gbs_v > 0:
            mb_v = sz_v * 1000.0 if sz_u == "gb" else sz_v
            t_ms = mb_v / gbs_v
            notes.append(
                f"带宽耗时单位换算：1 GB/s = 1000 MB/s（1 MB/ms），故传输 {sz_v:g} {sz_u.upper()} 数据在 {gbs_v:g} GB/s 带宽下的理论最短时间 = {mb_v:g} / {gbs_v:g} = {t_ms:.4g} ms（{t_ms/1000:.4g} s）。"
            )

    # Pattern 3: General SM resource limits + single-condition delta (supports KiB & KB, 块 & block, WITH or WITHOUT registers!)
    if re.search(r"共享内存|shared", lo) and re.search(r"sm|驻留|占用率|块|block", lo):
        m_tlim = re.search(r"(?:允许|最多(?:支持)?|上限(?:为|是)?)\s*(\d+)\s*个?线程", stem)
        m_warps = re.search(r"(?:最多(?:支持)?|上限(?:为|是)?|[、,，\s])\s*(\d+)\s*个?\s*warp", stem, re.I)
        m_blim = re.search(r"(?:允许|最多(?:支持)?|上限(?:为|是)?|[、,，]\s*)\s*(\d+)\s*个?\s*(?:线程块|块|block)", stem, re.I)
        m_regs_sm = re.search(r"(?:(\d{4,6})\s*个?\s*(?:32\s*位\s*)?寄存器|寄存器(?:总数|数量|容量)?(?:为|是|=)?\s*(\d{4,6}))", stem)
        m_tpb = re.search(r"每(?:个)?\s*(?:线程块|块|block)\s*(?:含|有|为|共)?\s*(\d+)\s*个?线程", stem, re.I)
        m_bw = re.search(r"每(?:个)?\s*(?:线程块|块|block)\s*(?:含|有|为|共)?\s*(\d+)\s*个?\s*warp", stem, re.I)
        m_rpt = re.search(r"每(?:个)?\s*线程\s*(?:需|用|占用|使用)?\s*(\d+)\s*个?(?:32\s*位)?寄存器", stem)
        m_spb_chg = re.search(r"原用\s*(\d+)\s*ki?b[^0-9]{0,8}改为\s*(\d+)\s*ki?b", stem_lo)
        m_spb = re.search(r"每(?:个)?\s*(?:线程块|块|block)\s*(?:用|占用|需|需要|消耗|使用)?\s*(\d+)\s*ki?b\s*(?:的)?共享内存", stem_lo)
        if not m_spb:
            m_spb = re.search(r"每(?:个)?\s*(?:线程块|块|block)\s*(?:的)?共享内存(?:为|占用|需|用|使用)?\s*(\d+)\s*ki?b", stem_lo)
        # Find SM shared memory capacity excluding the per-block span so sentence order never confuses SM vs block!
        m_smem_sm = None
        for cand_sm in re.finditer(r"(?:(\d+)\s*ki?b\s*(?:的)?共享内存|共享内存(?:容量|大小|总数)?(?:为|是|共|上限)?\s*(\d+)\s*ki?b)", stem_lo):
            if m_spb and not (cand_sm.end() <= m_spb.start() or cand_sm.start() >= m_spb.end()):
                continue
            if m_spb_chg and not (cand_sm.end() <= m_spb_chg.start() or cand_sm.start() >= m_spb_chg.end()):
                continue
            m_smem_sm = cand_sm
            break
        if m_smem_sm and (m_tpb or m_bw) and (m_spb or m_spb_chg):
            ssm = int(m_smem_sm.group(1) or m_smem_sm.group(2))
            tpb = int(m_tpb.group(1)) if m_tpb else int(m_bw.group(1)) * 32
            bw = (tpb + 31) // 32
            t_lim_v = int(m_tlim.group(1)) if m_tlim else 0
            w_lim_v = int(m_warps.group(1)) if m_warps else 0
            mw_by_t = t_lim_v // 32 if t_lim_v else 0
            if w_lim_v and mw_by_t:
                mw = min(w_lim_v, mw_by_t)
            else:
                mw = w_lim_v or mw_by_t or 64
            blim = int(m_blim.group(1)) if m_blim else 999
            b_t = (t_lim_v // tpb) if t_lim_v else 999
            b_wl = (w_lim_v // bw) if w_lim_v else 999
            b_w = min(blim, b_t, b_wl) if (t_lim_v or w_lim_v) else min(blim, mw // bw)
            mismatch_note = (
                f"（注意：题面给出线程上限 {t_lim_v} 对应 {mw_by_t} warp，与题面所写 {w_lim_v} warp 数值不一致；按最严格木桶取 warp 上限 {b_wl} 块、线程上限 {b_t} 块）"
                if (w_lim_v and mw_by_t and w_lim_v != mw_by_t)
                else ""
            )
            if m_regs_sm and m_rpt and m_spb:
                rsm = int(m_regs_sm.group(1) or m_regs_sm.group(2))
                rpt, spb = int(m_rpt.group(1)), int(m_spb.group(1))
                b_r = rsm // (tpb * rpt)
                b_s = ssm // spb
                base_b = min(b_w, b_r, b_s)
                lines = [
                    f"SM 资源驻留精确核算（每块 {tpb} 线程={bw} warp，每块寄存器 {tpb}×{rpt}={tpb*rpt}，每块共享 {spb} KB）："
                    f"线程/warp/块上限={b_w} 块（块限 {blim}、线程限 {b_t if t_lim_v else '未限'}、warp限 {b_wl if w_lim_v else '未限'}）、"
                    f"寄存器限 floor({rsm}/{tpb*rpt})={b_r} 块、共享内存限 floor({ssm}/{spb})={b_s} 块 → 取最小最大驻留 {base_b} 块（占用率 {base_b*bw}/{mw}={base_b*bw/mw*100:.1f}%）。{mismatch_note}"
                ]
                for o in ch["options"]:
                    ot = protect_math_text(o["text"])
                    ms = re.search(r"共享内存(?:降|减|改|调)[^0-9]{0,6}(\d+)\s*ki?b", ot, re.I)
                    mr = re.search(r"寄存器(?:降|减|改|调)[^0-9]{0,6}(\d+)", ot)
                    if ms:
                        ns = int(ms.group(1))
                        nbs = ssm // ns
                        nb = min(b_w, b_r, nbs)
                        lines.append(f"若仅将每块共享内存改为 {ns} KiB：共享限 {nbs} 块，寄存器仍限 {b_r} 块，warp 限 {b_w} 块 → 实际驻留 {nb} 块（占用率 {nb*bw/mw*100:.1f}%）。")
                    if mr:
                        nr = int(mr.group(1))
                        nbr = rsm // (tpb * nr)
                        nb = min(b_w, nbr, b_s)
                        lines.append(f"若仅将每线程寄存器改为 {nr}：寄存器限 {nbr} 块，共享仍限 {b_s} 块，warp 限 {b_w} 块 → 实际驻留 {nb} 块（占用率 {nb*bw/mw*100:.1f}%）。")
                notes.append("\n".join(lines))
            elif m_spb_chg:
                s0, s1 = int(m_spb_chg.group(1)), int(m_spb_chg.group(2))
                b0 = min(b_w, ssm // s0)
                b1 = min(b_w, ssm // s1)
                notes.append(
                    f"SM 共享内存变更驻留精确核算（每 SM 上限 {mw*32} 线程={mw} warp、{blim} 块、{ssm} KiB 共享内存，每块 {tpb} 线程={bw} warp）："
                    f"原用 {s0} KiB 时共享限 floor({ssm}/{s0})={ssm//s0} 块，线程/块限 {b_w} 块 → 驻留 {b0} 块（{b0*tpb} 线程，占用率 {b0*bw}/{mw}={b0*bw/mw*100:.2f}%）；"
                    f"改为 {s1} KiB 后共享限 floor({ssm}/{s1})={ssm//s1} 块 → 驻留 {b1} 块（{b1*tpb} 线程，占用率 {b1*bw}/{mw}={b1*bw/mw*100:.2f}%）。"
                )
            elif m_spb:
                spb = int(m_spb.group(1))
                b_s = ssm // spb
                base_b = min(b_w, b_s)
                notes.append(
                    f"SM 资源驻留精确核算（每 SM 上限 {mw*32} 线程={mw} warp、{blim} 块、{ssm} KiB 共享内存，每块 {tpb} 线程={bw} warp、共享 {spb} KiB）："
                    f"线程/块上限 {b_w} 块，共享内存上限 floor({ssm}/{spb}) = {b_s} 块 → 最大驻留 {base_b} 块（{base_b*tpb} 线程，理论占用率 {base_b*bw}/{mw} = {base_b*bw/mw*100:.1f}%）。"
                )

    return "\n".join(notes)


def build_cann_open_evidence(q: str) -> str:
    """For Ascend C coding/calculation questions, compute exact tiling & UB facts only when unambiguous."""
    s = protect_math_text(q)
    lo = s.lower()
    if not re.search(r"ascend|cann|__aicore__|tque|tbuf|datacopy|globaltensor", lo):
        return ""
    m_tile = re.search(r"(?:TILE|每片|tile\s*(?:大小|最多)|片长)[^0-9]{0,12}(\d{2,5})", s, re.I)
    m_blk = re.search(r"(\d{1,3})\s*个?逻辑块|<<<\s*(\d{1,3})\s*,", s)
    if not (m_tile and m_blk):
        return ""
    tile = int(m_tile.group(1))
    nblk = int(m_blk.group(1) or m_blk.group(2))
    eb = 2 if re.search(r"\bhalf\b|fp16", lo) else 4
    ns = sorted({int(x) for x in re.findall(r"n\s*=\s*(\d{3,7})", s)})
    is_cyclic = bool(re.search(r"取余|取模|\bmod\b|%\s*" + str(nblk) + r"|轮转", lo))
    lines = [f"Ascend C 精确数值核算（每片上限 TILE={tile} 元素，单元素 {eb} B → 单片满容 {tile*eb} B，共 {nblk} 个逻辑块）："]
    for n in ns[:4]:
        total_tiles = (n + tile - 1) // tile
        last_len = n - (total_tiles - 1) * tile
        empty_b = max(0, nblk - total_tiles)
        if is_cyclic:
            # Exact cyclic assignment: tile k -> block (k % nblk)
            parts = []
            for b in range(nblk):
                ks = [k for k in range(total_tiles) if k % nblk == b]
                ivs = [f"[{k*tile},{min(n,(k+1)*tile)})" for k in ks]
                parts.append(f"块{b}:{len(ks)}片(片号{ks}，区间{'、'.join(ivs) if ivs else '空'})")
            lines.append(
                f"- n={n}：总片数 ceil({n}/{tile})={total_tiles}（末片有效 {last_len} 元素={last_len*eb} B）；"
                f"按 k%{nblk} 循环分配，有效块={min(nblk, total_tiles)}，空块={empty_b}（空块编号 {list(range(total_tiles, nblk)) if empty_b else '无'}）；"
                + "；".join(parts)
            )
        elif n % tile == 0:
            # Exact contiguous quotient-remainder assignment (only when n is divisible by tile!)
            q_t, r_t = divmod(total_tiles, nblk)
            parts = []
            cur = 0
            for b in range(nblk):
                cnt = q_t + (1 if b < r_t else 0)
                st, ed = cur * tile, (cur + cnt) * tile
                parts.append(f"块{b}:{cnt}片[{st},{ed})")
                cur += cnt
            lines.append(
                f"- n={n}：总片数 {n}/{tile}={total_tiles}（整除），商={q_t}、余={r_t}（块 0..{r_t-1} 各 {q_t+1} 片，其余各 {q_t} 片）；"
                f"有效块={min(nblk, total_tiles)}，空块={empty_b}；分布：" + "，".join(parts)
            )
        else:
            lines.append(
                f"- n={n}：总片数 ceil({n}/{tile})={total_tiles}（末片有效 {last_len} 元素={last_len*eb} B），有效块={min(nblk, total_tiles)}，空块={empty_b}。"
            )
    # Only inject uniform double-buffer UB formula when NOT mixed-depth (e.g. Exam B has 2-slot input + 1-slot output!)
    has_mixed_depth = bool(re.search(r"输入队列各分配.{0,4}两片.*输出队列各分配.{0,4}一片|各分配两片.*各分配一片", s))
    if ("双缓冲" in s or "tque" in lo) and not has_mixed_depth and "模板深度均为 1" not in s:
        m_q = re.search(r"([1-6一二三四五六])\s*个?(?:双缓冲)?\s*(?:tque|队列)", lo)
        cn_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6}
        if m_q:
            raw_q = m_q.group(1)
            n_q = cn_map.get(raw_q, int(raw_q) if raw_q.isdigit() else 3)
        elif re.search(r"\bx\b", lo) and re.search(r"\by\b", lo) and re.search(r"\bz\b", lo):
            n_q = 3
        else:
            n_q = 2
        n_tb = 1 if ("tbuf" in lo or "临时" in s) else 0
        tb = tile * eb
        ub = (n_q * 2 + n_tb) * tb
        lines.append(
            f"- 显式 UB 数据空间（{n_q} 个双缓冲队列 + {n_tb} 个单块临时空间 TBuf）："
            f"({n_q}×2 + {n_tb}) × {tile} × {eb} B = {ub} B（每片读写显式数据量：2 读 + 1 写 = {3*tb} B）。"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. Top-Level Entrypoint: Run Procedure Retrieval + Constrained Solve
# ---------------------------------------------------------------------------

def solve_with_procedures(
    q: str,
    root: Path,
    infer_fn: Callable[[str, str, dict, int], Tuple[str, float]],
    embed_fn=None,
    top_k: int = 3,
) -> dict:
    """Run the full Procedure RAG -> Constrained Tag -> Deterministic Audit & Option Binding pipeline.

    Returns a structured diagnostic record:
      {
        "status": "adopted" | "abstained" | "outside",
        "pick": "A" | "",
        "procedure_id": ...,
        "goal": ...,
        "top_procedures": [(id, score), ...],
        "frame": {...},
        "value": ...,
        "trace": ...,
        "issue": ...,
        "time": float,
        "mc_evidence": str,
        "cann_evidence": str,
      }
    """
    t0 = time.perf_counter()
    rec = {
        "status": "outside",
        "pick": "",
        "procedure_id": "",
        "goal": "",
        "top_procedures": [],
        "frame": None,
        "value": "",
        "trace": "",
        "issue": "outside",
        "time": 0.0,
        "mc_evidence": "",
        "cann_evidence": "",
    }

    # Check non-destructive evidence helpers for multi-choice / CANN coding
    mc_ev = build_multichoice_evidence(q)
    if mc_ev:
        rec["mc_evidence"] = mc_ev
    cann_ev = build_cann_open_evidence(q)
    if cann_ev:
        rec["cann_evidence"] = cann_ev

    parsed = parse_single_options(q)
    if not parsed:
        rec["time"] = round(time.perf_counter() - t0, 3)
        return rec

    opts, unit, ch = parsed
    stem = protect_math_text(ch["stem"])
    idx = prag.get_index(root, embed_fn=embed_fn)
    ranked = idx.retrieve(stem, top_k=top_k, unit_hint=unit)
    rec["top_procedures"] = [(c.id, sc) for c, sc in ranked]
    if not ranked:
        rec["time"] = round(time.perf_counter() - t0, 3)
        return rec

    candidates = [c for c, _ in ranked if c.auto_adopt]
    if not candidates:
        rec["time"] = round(time.perf_counter() - t0, 3)
        return rec

    try:
        fs = extract_facts(stem)
        ensure(len(fs) <= 40, "事实数量超限")
        form, dt = constrained_tag(stem, candidates, fs, infer_fn)
        rec["frame"] = form
        rec["time"] = round(time.perf_counter() - t0, 3)
        goal = form.get("所求", UNKNOWN_GOAL)
        rec["goal"] = goal
        if goal == UNKNOWN_GOAL or goal not in PROC_BY_GOAL:
            rec["status"] = "abstained"
            rec["issue"] = "model_abstained"
            return rec

        card = PROC_BY_GOAL[goal]
        rec["procedure_id"] = card.id
        ensure(any(c.id == card.id for c in candidates), "所选流程不在召回候选中")
        val, trace = _audit_and_execute(card, stem, fs, form, unit)
        rec["value"] = str(val)
        rec["trace"] = trace

        # Exact unique option matching
        matched = [let for let, opt_val in opts.items() if opt_val == val]
        if len(matched) == 1:
            rec["status"] = "adopted"
            rec["pick"] = matched[0]
            rec["issue"] = ""
        elif len(matched) > 1:
            rec["status"] = "abstained"
            rec["issue"] = "ambiguous_multi_option_match"
        else:
            rec["status"] = "abstained"
            rec["issue"] = f"no_option_match(val={val})"
    except (ValueError, SyntaxError, ArithmeticError, TypeError, KeyError, RuntimeError) as exc:
        rec["status"] = "abstained"
        rec["issue"] = str(exc)
    rec["time"] = round(time.perf_counter() - t0, 3)
    return rec
