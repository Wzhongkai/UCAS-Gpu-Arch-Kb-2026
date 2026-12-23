"""Unified Generalized Safe AST Python Sandbox + GPU/CANN Domain Primitives.

Replaces brittle stem-regex solvers with a single, architecture-agnostic,
model-callable computation toolkit:
  Layer 1: Strictly sandboxed Python AST interpreter (zero eval/exec/I/O/imports/dunders;
           supports multi-line code, assignments, if/elif/else, bounded for loops,
           list/set comprehensions, collections, bitwise ops, and exact reduced fractions).
  Layer 2: 8 generalized GPU/CUDA/CANN domain primitives callable from the sandbox:
           fp32 / ieee754, occupancy, grid_blocks / idx_rowmajor / idx_colmajor,
           gemm_tile / gemm_groups, conv_halo, bank_conflicts / sectors_32b,
           pipeline_time, cann_tiling.
"""
import ast
import collections
from fractions import Fraction
import math
import operator
import re
import struct

MAX_CODE_LEN = 1200
MAX_AST_NODES = 320
MAX_STEPS = 2500
MAX_LOOP_ITERS = 1024
MAX_SEQ_LEN = 512
MAX_STR_LEN = 160
MAX_ABS_VALUE = 1e18
MAX_EXPONENT = 64
MAX_SHIFT = 60


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


# ---------------------------------------------------------------------------
# Number & Fraction Formatting
# ---------------------------------------------------------------------------

def _to_small_fraction(v: float, max_den: int = 64):
    if not isinstance(v, float) or math.isnan(v) or math.isinf(v):
        return None
    if abs(v) > 1e9 or abs(v - round(v)) < 1e-9:
        return None
    fr = Fraction(v).limit_denominator(max_den)
    if fr.denominator > 1 and abs(float(fr) - v) < 1e-7:
        return f"{fr.numerator}/{fr.denominator}"
    return None


def format_value(v) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, Fraction):
        if v.denominator == 1:
            return str(v.numerator)
        fv = float(v)
        dec = f"{fv:.6f}".rstrip("0").rstrip(".")
        extra = f" ({fv * 100:.2f}%)" if 0 < fv <= 1 else ""
        return f"{v.numerator}/{v.denominator} (≈ {dec}{extra})"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "+Inf" if v > 0 else "-Inf"
        if abs(v - round(v)) < 1e-9 and abs(v) < 1e15:
            return str(int(round(v)))
        s = f"{v:.6f}".rstrip("0").rstrip(".")
        parts = [s]
        frac_s = _to_small_fraction(v)
        if frac_s:
            parts.append(f"= {frac_s}")
        if 0 < v <= 1:
            pct = f"{v * 100:.2f}".rstrip("0").rstrip(".")
            parts.append(f"{pct}%")
        return parts[0] if len(parts) == 1 else f"{parts[0]} ({', '.join(parts[1:])})"
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        items = list(v.items())[:20]
        return "{" + ", ".join(f"{k}: {format_value(val)}" for k, val in items) + "}"
    if isinstance(v, (list, tuple)):
        shown = [format_value(x) for x in v[:24]]
        if len(v) > 24:
            shown.append(f"...(共{len(v)}项)")
        return "[" + ", ".join(shown) + "]"
    if isinstance(v, set):
        try:
            ordered = sorted(v)
        except TypeError:
            ordered = list(v)
        return "{" + ", ".join(format_value(x) for x in ordered[:24]) + "}"
    return str(v)


def _check_val(v):
    if v is None or isinstance(v, (bool, Fraction)):
        return v
    if isinstance(v, (int, float)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return v
        if abs(v) > MAX_ABS_VALUE:
            raise ValueError("数值超出安全范围")
        return v
    if isinstance(v, str):
        if len(v) > MAX_STR_LEN:
            raise ValueError("字符串过长")
        return v
    if isinstance(v, (list, tuple, set)):
        if len(v) > MAX_SEQ_LEN:
            raise ValueError("容器元素数量超过上限")
        return v
    if isinstance(v, dict):
        if len(v) > MAX_SEQ_LEN:
            raise ValueError("字典项数量超过上限")
        return v
    raise ValueError(f"不支持的值类型: {type(v).__name__}")


# ---------------------------------------------------------------------------
# Safe Math & Builtin Helpers
# ---------------------------------------------------------------------------

def _safe_pow(a, b):
    if abs(b) > MAX_EXPONENT:
        raise ValueError(f"指数过大 ({b})")
    if abs(a) > 1e9 and b > 2:
        raise ValueError("底数与指数过大")
    res = a ** b
    if isinstance(res, complex):
        raise ValueError("不支持复数结果")
    return _check_val(res)


def _safe_lshift(a, b):
    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("位移操作数需为整数")
    if b < 0 or b > MAX_SHIFT:
        raise ValueError(f"位移位数越界 ({b})")
    return _check_val(a << b)


def _safe_rshift(a, b):
    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("位移操作数需为整数")
    if b < 0 or b > MAX_SHIFT:
        raise ValueError(f"位移位数越界 ({b})")
    return a >> b


def _safe_cdiv(a, b):
    if b == 0:
        raise ZeroDivisionError("除数为 0")
    if isinstance(a, int) and isinstance(b, int) and b > 0:
        return (a + b - 1) // b
    return math.ceil(a / b)


def _safe_round(x, ndigits=0):
    if ndigits is None or ndigits == 0:
        return round(x)
    if not isinstance(ndigits, int) or abs(ndigits) > 12:
        raise ValueError("round 小数位数无效")
    return round(x, ndigits)


def _safe_range(*args):
    r = range(*args)
    if len(r) > MAX_LOOP_ITERS:
        raise ValueError(f"range 长度超限 ({len(r)} > {MAX_LOOP_ITERS})")
    return r


def _safe_sum(*args):
    if len(args) == 1 and isinstance(args[0], (list, tuple, set, range)):
        return sum(args[0])
    return sum(args)


def _safe_gcd(*args):
    if not args or len(args) > 8:
        raise ValueError("gcd 参数数量无效")
    ints = [int(x) for x in args]
    return math.gcd(*ints)


def _safe_lcm(*args):
    if not args or len(args) > 8:
        raise ValueError("lcm 参数数量无效")
    ints = [int(x) for x in args]
    return _check_val(math.lcm(*ints))


def _safe_count_freq(seq):
    if len(seq) > MAX_SEQ_LEN:
        raise ValueError("序列过长")
    return dict(collections.Counter(seq))


def _safe_fraction(a, b=1):
    if b == 0:
        raise ZeroDivisionError("分母为 0")
    if isinstance(a, float):
        return Fraction(a).limit_denominator(1000000)
    return Fraction(int(a), int(b))


# ---------------------------------------------------------------------------
# Layer 2: 8 Generalized GPU / CUDA / CANN Domain Primitives
# ---------------------------------------------------------------------------

def fp32(x):
    """Round a real number to exact IEEE-754 binary32 (float32) using round-to-nearest-even."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def ieee754(sign, exp_field, frac_bits, bias=127, exp_bits=8):
    """Decode any IEEE-754 floating-point bit pattern (FP32 default, supports FP16/BF16/FP64).

    Args:
      sign: 0 or 1
      exp_field: integer (e.g. 129) or binary string (e.g. '10000001')
      frac_bits: binary string from MSB (e.g. '0100' or '01000000000000000000000')
                 or int fraction value (when explicit denominator isn't needed)
      bias: exponent bias (FP32=127, FP16=15, BF16=127, FP64=1023)
      exp_bits: width of exponent field (FP32=8, FP16=5, BF16=8, FP64=11)
    """
    s = int(sign)
    if s not in (0, 1):
        raise ValueError("sign 必须为 0 或 1")
    if isinstance(exp_field, str):
        eb = exp_field.replace("_", "").replace(" ", "")
        e = int(eb, 2)
    else:
        e = int(exp_field)
    max_e = (1 << exp_bits) - 1

    if isinstance(frac_bits, str):
        fb = re.sub(r"[^01]", "", frac_bits)
        frac = Fraction(0)
        for idx, ch in enumerate(fb, 1):
            if ch == "1":
                frac += Fraction(1, 1 << idx)
    elif isinstance(frac_bits, (int, float)):
        if 0 <= frac_bits < 1:
            frac = Fraction(frac_bits).limit_denominator(1 << 23)
        else:
            raise ValueError("frac_bits 应为二进制字符串如 '0100' 或 [0,1) 小数")
    else:
        raise ValueError("frac_bits 类型无效")

    sign_mul = -1 if s else 1
    if e == max_e:
        kind = "Inf" if frac == 0 else "NaN"
        val = float("nan") if frac != 0 else (float("-inf") if s else float("inf"))
        return {"kind": kind, "value": val}
    if e == 0:
        actual_exp = 1 - bias
        val_frac = sign_mul * frac * (Fraction(2) ** actual_exp)
        return {
            "kind": "zero" if frac == 0 else "subnormal",
            "actual_exp": actual_exp,
            "mantissa": frac,
            "exact": val_frac,
            "value": float(val_frac),
        }
    actual_exp = e - bias
    mantissa = 1 + frac
    val_frac = sign_mul * mantissa * (Fraction(2) ** actual_exp)
    return {
        "kind": "normal",
        "actual_exp": actual_exp,
        "mantissa": mantissa,
        "exact": val_frac,
        "value": float(val_frac),
    }


def occupancy(
    tpb,
    reg_per_thread=0,
    smem_per_block=0,
    max_threads_sm=2048,
    max_blocks_sm=32,
    max_regs_sm=65536,
    max_smem_sm=0,
    warp_size=32,
    reg_gran=1,
    smem_gran=1,
):
    """Architecture-agnostic SM occupancy & bottleneck calculator.

    Note: `smem_per_block` and `max_smem_sm` may be in any identical unit (bytes or KiB).
    """
    tpb = int(tpb)
    warp_size = int(warp_size)
    if tpb <= 0 or warp_size <= 0:
        raise ValueError("tpb 与 warp_size 必须为正整数")
    warps_per_block = _safe_cdiv(tpb, warp_size)
    max_warps_sm = int(max_threads_sm) // warp_size

    limits = {}
    if max_blocks_sm and max_blocks_sm > 0:
        limits["blocks"] = int(max_blocks_sm)
    if max_warps_sm > 0:
        limits["warps"] = max_warps_sm // warps_per_block
    if reg_per_thread and reg_per_thread > 0 and max_regs_sm and max_regs_sm > 0:
        reg_threads = warps_per_block * warp_size
        regs_block = reg_threads * int(reg_per_thread)
        if reg_gran > 1:
            regs_block = _safe_cdiv(regs_block, int(reg_gran)) * int(reg_gran)
        limits["regs"] = int(max_regs_sm) // regs_block
    if smem_per_block and smem_per_block > 0 and max_smem_sm and max_smem_sm > 0:
        sb = smem_per_block
        if smem_gran > 1:
            sb = _safe_cdiv(sb, smem_gran) * smem_gran
        limits["smem"] = int(max_smem_sm // sb)

    active_blocks = min(limits.values()) if limits else 0
    bottlenecks = [k for k, v in limits.items() if v == active_blocks]
    active_warps = active_blocks * warps_per_block
    occ = Fraction(active_warps, max_warps_sm) if max_warps_sm > 0 else Fraction(0)
    return {
        "warps_per_block": warps_per_block,
        "limits": limits,
        "active_blocks": active_blocks,
        "bottlenecks": bottlenecks,
        "active_warps": active_warps,
        "max_warps_sm": max_warps_sm,
        "occupancy": occ,
    }


def grid_blocks(dims, block_dims):
    """N-dimensional (1D/2D/3D/4D) grid coverage, full blocks, boundary blocks, and wasted threads."""
    if isinstance(dims, (int, float)):
        dims = (int(dims),)
    if isinstance(block_dims, (int, float)):
        block_dims = (int(block_dims),)
    if len(dims) != len(block_dims) or not dims:
        raise ValueError("dims 与 block_dims 维度必须一致且非空")
    grid = []
    full = []
    valid = 1
    total_threads = 1
    for d, b in zip(dims, block_dims):
        d, b = int(d), int(b)
        if d <= 0 or b <= 0:
            raise ValueError("维度必须为正整数")
        g = _safe_cdiv(d, b)
        grid.append(g)
        full.append(d // b)
        valid *= d
        total_threads *= g * b
    total_blocks = 1
    for g in grid:
        total_blocks *= g
    full_blocks = 1
    for f in full:
        full_blocks *= f
    tpb = 1
    for b in block_dims:
        tpb *= int(b)
    wpb = _safe_cdiv(tpb, 32)
    boundary_blocks = total_blocks - full_blocks
    return {
        "grid": tuple(grid),
        "total_blocks": total_blocks,
        "full_blocks": full_blocks,
        "boundary_blocks": boundary_blocks,
        "threads_per_block": tpb,
        "warps_per_block": wpb,
        "total_warps": total_blocks * wpb,
        "total_threads": total_threads,
        "valid_elems": valid,
        "wasted_threads": total_threads - valid,
    }


def idx_rowmajor(coords, shape):
    """Exact N-dimensional row-major linear offset (0-based): rightmost axis varies fastest."""
    if len(coords) != len(shape) or not coords:
        raise ValueError("coords 与 shape 维度必须一致")
    off = 0
    for c, s in zip(coords, shape):
        off = off * int(s) + int(c)
    return off


def idx_colmajor(coords, shape):
    """Exact N-dimensional column-major linear offset (0-based): leftmost axis varies fastest."""
    if len(coords) != len(shape) or not coords:
        raise ValueError("coords 与 shape 维度必须一致")
    off = 0
    stride = 1
    for c, s in zip(coords, shape):
        off += int(c) * stride
        stride *= int(s)
    return off


def gemm_tile(tm, tn, tk, elem_bytes=4, include_c=False):
    """Exact tiled GEMM arithmetic intensity and data traffic (1 FMA = 2 FLOP)."""
    tm, tn, tk, eb = int(tm), int(tn), int(tk), int(elem_bytes)
    if min(tm, tn, tk, eb) <= 0:
        raise ValueError("分块维度与字节数必须为正整数")
    flops = 2 * tm * tn * tk
    a_elems = tm * tk
    b_elems = tk * tn
    in_scalars = a_elems + b_elems
    total_scalars = in_scalars + (tm * tn if include_c else 0)
    in_bytes = total_scalars * eb
    return {
        "flops": flops,
        "a_scalars": a_elems,
        "b_scalars": b_elems,
        "total_scalars": total_scalars,
        "total_bytes": in_bytes,
        "flop_per_load": Fraction(flops, total_scalars),
        "flop_per_byte": Fraction(flops, in_bytes),
    }


def gemm_groups(mr, nc, k_blocks):
    """Unique A/B input blocks loaded for an mr x nc output-block group across k_blocks K-steps."""
    mr, nc, kb = int(mr), int(nc), int(k_blocks)
    if min(mr, nc, kb) <= 0:
        raise ValueError("块数必须为正整数")
    unique = (mr + nc) * kb
    naive = 2 * mr * nc * kb
    return {
        "output_blocks": mr * nc,
        "unique_input_blocks": unique,
        "naive_input_blocks": naive,
        "saved_blocks": naive - unique,
    }


def conv_halo(out_h, out_w, k_h, k_w=None, stride=1, dilation=1):
    """2D convolution input tile dimensions, halo overhead, and average input reuse."""
    if k_w is None:
        k_w = k_h
    oh, ow, kh, kw, st, dil = map(int, (out_h, out_w, k_h, k_w, stride, dilation))
    if min(oh, ow, kh, kw, st, dil) <= 0:
        raise ValueError("卷积参数必须为正整数")
    in_h = (oh - 1) * st + (kh - 1) * dil + 1
    in_w = (ow - 1) * st + (kw - 1) * dil + 1
    in_elems = in_h * in_w
    out_elems = oh * ow
    total_reads = out_elems * kh * kw
    return {
        "in_tile": (in_h, in_w),
        "in_elems": in_elems,
        "out_elems": out_elems,
        "halo_elems": in_elems - out_elems,
        "total_reads": total_reads,
        "avg_reuse": Fraction(total_reads, in_elems),
    }


def bank_conflicts(items, num_banks=32, word_bytes=4, mode="word", broadcast=True):
    """Compute exact shared-memory or register-file bank conflicts and rounds needed.

    mode:
      'bank': items are direct bank IDs (no broadcast dedup)
      'word': items are word addresses; bank = w % num_banks (same word broadcasts if broadcast=True)
      'byte': items are byte addresses; word = addr // word_bytes; bank = word % num_banks
    """
    seq = list(items)
    if not seq or len(seq) > MAX_SEQ_LEN:
        raise ValueError("访问列表为空或过长")
    nb = int(num_banks)
    wb = int(word_bytes)
    if nb <= 0 or wb <= 0:
        raise ValueError("num_banks 与 word_bytes 必须为正整数")

    if mode == "bank":
        counts = collections.Counter(int(x) % nb for x in seq)
    elif mode == "word":
        words = [int(x) for x in seq]
        if broadcast:
            words = list(dict.fromkeys(words))
        counts = collections.Counter(w % nb for w in words)
    elif mode == "byte":
        words = [int(x) // wb for x in seq]
        if broadcast:
            words = list(dict.fromkeys(words))
        counts = collections.Counter(w % nb for w in words)
    else:
        raise ValueError("mode 仅支持 'bank' / 'word' / 'byte'")

    max_way = max(counts.values()) if counts else 0
    hottest = sorted(b for b, c in counts.items() if c == max_way)
    return {
        "unique_banks": len(counts),
        "max_conflict_way": max_way,
        "rounds": max_way,
        "hottest_banks": hottest[:8],
    }


def sectors_32b(byte_addrs, sector_bytes=32):
    """Count distinct aligned memory sectors (default 32 B) touched by a list of byte addresses."""
    seq = [int(x) for x in byte_addrs]
    if not seq or len(seq) > MAX_SEQ_LEN:
        raise ValueError("地址列表为空或过长")
    sb = int(sector_bytes)
    if sb <= 0:
        raise ValueError("sector_bytes 必须为正整数")
    secs = sorted(set(a // sb for a in seq))
    return {"sector_count": len(secs), "sectors": secs[:16]}


def pipeline_time(stages, batches):
    """Exact N-stage pipeline total time for `batches` batches with ideal inter-batch overlap."""
    st = [float(x) for x in stages]
    n = int(batches)
    if not st or n <= 0:
        raise ValueError("stages 必须非空且 batches 为正整数")
    pipe_total = sum(st) + (n - 1) * max(st)
    seq_total = n * sum(st)
    return {
        "pipeline_total": pipe_total,
        "sequential_total": seq_total,
        "bottleneck_stage": max(st),
        "speedup": Fraction(seq_total).limit_denominator(1000) / Fraction(pipe_total).limit_denominator(1000)
        if pipe_total > 0
        else 0,
    }


def cann_tiling(total_elems, tile_elems, num_blocks, elem_bytes=4, num_queues=3, double_buf=2, extra_bufs=0):
    """Ascend C block tiling distribution (quotient/remainder + prefix offsets) & UB byte budget."""
    n, tile, nb = int(total_elems), int(tile_elems), int(num_blocks)
    if min(n, tile, nb) <= 0:
        raise ValueError("total_elems, tile_elems, num_blocks 必须为正整数")
    total_tiles = _safe_cdiv(n, tile)
    exact_div = (n % tile == 0)
    q, rem = divmod(total_tiles, nb)
    blocks = []
    cur_tile = 0
    for b in range(min(nb, 32)):
        cnt = q + (1 if b < rem else 0)
        start = cur_tile * tile
        end = min(n, (cur_tile + cnt) * tile)
        blocks.append((b, cnt, start, end))
        cur_tile += cnt
    tile_bytes = tile * int(elem_bytes)
    ub_bytes = (int(num_queues) * int(double_buf) + int(extra_bufs)) * tile_bytes
    return {
        "total_tiles": total_tiles,
        "exact_divisible": exact_div,
        "base_tiles": q,
        "rem_blocks": rem,
        "active_blocks": min(nb, total_tiles),
        "empty_blocks": max(0, nb - total_tiles),
        "tile_bytes": tile_bytes,
        "ub_bytes": ub_bytes,
        "blocks_b_cnt_start_end": blocks,
    }


# ---------------------------------------------------------------------------
# Layer 1: Restricted AST Python Micro-Sandbox Interpreter
# ---------------------------------------------------------------------------

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
    ast.LShift: _safe_lshift,
    ast.RShift: _safe_rshift,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}

UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
    ast.Not: operator.not_,
}

CMP_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

SAFE_FUNCS = {
    # Math & basic builtins
    "ceil": math.ceil,
    "floor": math.floor,
    "min": min,
    "max": max,
    "abs": abs,
    "round": _safe_round,
    "int": int,
    "float": float,
    "bool": bool,
    "sum": _safe_sum,
    "pow": _safe_pow,
    "sqrt": math.sqrt,
    "log2": math.log2,
    "log10": math.log10,
    "log": math.log,
    "gcd": _safe_gcd,
    "lcm": _safe_lcm,
    "cdiv": _safe_cdiv,
    "Fraction": _safe_fraction,
    # Collections & simulation
    "len": len,
    "set": set,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "range": _safe_range,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "any": any,
    "all": all,
    "bin": bin,
    "hex": hex,
    "count_freq": _safe_count_freq,
    # 8 Generalized GPU/CANN Domain Primitives
    "fp32": fp32,
    "ieee754": ieee754,
    "occupancy": occupancy,
    "grid_blocks": grid_blocks,
    "idx_rowmajor": idx_rowmajor,
    "idx_colmajor": idx_colmajor,
    "gemm_tile": gemm_tile,
    "gemm_groups": gemm_groups,
    "conv_halo": conv_halo,
    "bank_conflicts": bank_conflicts,
    "sectors_32b": sectors_32b,
    "pipeline_time": pipeline_time,
    "cann_tiling": cann_tiling,
}

SAFE_CONSTS = {
    "pi": math.pi,
    "e": math.e,
    "True": True,
    "False": False,
    "None": None,
}

# Strictly whitelisted safe methods on plain Python list/set/dict ONLY (zero dunder escape)
SAFE_METHODS = {
    list: {"append", "count"},
    set: {"add"},
    dict: {"get", "keys", "values", "items"},
}


class SafeSandbox:
    def __init__(self):
        self.env = {}
        self.prints = []
        self.expr_results = []
        self.steps = 0

    def _tick(self):
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise ValueError(f"计算步数超限（上限 {MAX_STEPS} 步）")

    def _print(self, *args):
        if len(self.prints) >= 24:
            return
        self.prints.append(" ".join(format_value(a) for a in args))

    def _assign_target(self, target, val):
        if isinstance(target, ast.Name):
            if target.id.startswith("__") or target.id in SAFE_FUNCS or target.id in SAFE_CONSTS:
                raise ValueError(f"非法变量名: {target.id}")
            self.env[target.id] = _check_val(val)
        elif isinstance(target, (ast.Tuple, ast.List)):
            seq = list(val)
            if len(seq) != len(target.elts):
                raise ValueError("解包数量不匹配")
            for t, v in zip(target.elts, seq):
                self._assign_target(t, v)
        elif isinstance(target, ast.Subscript):
            container = self._eval(target.value)
            idx = self._eval(target.slice)
            if not isinstance(container, (list, dict)):
                raise ValueError("仅支持 list/dict 下标赋值")
            if isinstance(container, dict) and len(container) >= MAX_SEQ_LEN:
                raise ValueError("字典项超限")
            container[idx] = _check_val(val)
        else:
            raise ValueError("不支持的赋值目标")

    def _eval(self, node):
        self._tick()
        if isinstance(node, ast.Constant):
            return _check_val(node.value)
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in SAFE_CONSTS:
                return SAFE_CONSTS[node.id]
            raise ValueError(f"未定义变量: {node.id}")
        if isinstance(node, ast.UnaryOp):
            fn = UNARY_OPS.get(type(node.op))
            if not fn:
                raise ValueError("不支持的一元运算符")
            val = self._eval(node.operand)
            if type(node.op) is ast.Invert and not isinstance(val, int):
                raise ValueError("按位取反仅支持整数")
            return _check_val(fn(val))
        if isinstance(node, ast.BinOp):
            fn = BIN_OPS.get(type(node.op))
            if not fn:
                raise ValueError("不支持的二元运算符")
            left = self._eval(node.left)
            right = self._eval(node.right)
            if type(node.op) is ast.Mult:
                if isinstance(left, (str, list, tuple)) and isinstance(right, int) and len(left) * abs(right) > MAX_SEQ_LEN:
                    raise ValueError("序列重复超限")
                if isinstance(right, (str, list, tuple)) and isinstance(left, int) and len(right) * abs(left) > MAX_SEQ_LEN:
                    raise ValueError("序列重复超限")
            if type(node.op) in (ast.BitAnd, ast.BitOr, ast.BitXor) and not (
                isinstance(left, int) and isinstance(right, int)
            ):
                raise ValueError("位运算仅支持整数")
            return _check_val(fn(left, right))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res = True
                for v in node.values:
                    res = self._eval(v)
                    if not res:
                        return res
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for v in node.values:
                    res = self._eval(v)
                    if res:
                        return res
                return res
            raise ValueError("不支持的逻辑运算符")
        if isinstance(node, ast.Compare):
            left = self._eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                fn = CMP_OPS.get(type(op))
                if not fn:
                    raise ValueError("不支持的比较运算符")
                right = self._eval(comp)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self._eval(node.body if self._eval(node.test) else node.orelse)
        if isinstance(node, ast.Tuple):
            if len(node.elts) > MAX_SEQ_LEN:
                raise ValueError("元组过长")
            return tuple(self._eval(e) for e in node.elts)
        if isinstance(node, ast.List):
            if len(node.elts) > MAX_SEQ_LEN:
                raise ValueError("列表过长")
            return [self._eval(e) for e in node.elts]
        if isinstance(node, ast.Set):
            if len(node.elts) > MAX_SEQ_LEN:
                raise ValueError("集合过长")
            return {self._eval(e) for e in node.elts}
        if isinstance(node, ast.Dict):
            if len(node.keys) > MAX_SEQ_LEN:
                raise ValueError("字典过长")
            return {self._eval(k): self._eval(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Slice):
            return slice(
                self._eval(node.lower) if node.lower else None,
                self._eval(node.upper) if node.upper else None,
                self._eval(node.step) if node.step else None,
            )
        if isinstance(node, ast.Subscript):
            container = self._eval(node.value)
            if not isinstance(container, (list, tuple, dict, str, range)):
                raise ValueError("不支持对该对象下标访问")
            idx = self._eval(node.slice)
            return _check_val(container[idx])
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return self._eval_comp(node)
        if isinstance(node, ast.Call):
            return self._eval_call(node)
        raise ValueError(f"不允许的语法元素: {type(node).__name__}")

    def _eval_comp(self, node):
        out = []
        saved_env = dict(self.env)

        def run_gens(gen_idx):
            if gen_idx == len(node.generators):
                if len(out) >= MAX_SEQ_LEN:
                    raise ValueError("推导式结果超限")
                out.append(self._eval(node.elt))
                return
            gen = node.generators[gen_idx]
            if gen.is_async:
                raise ValueError("不支持异步推导式")
            it = self._eval(gen.iter)
            cnt = 0
            for item in it:
                cnt += 1
                if cnt > MAX_LOOP_ITERS:
                    raise ValueError("推导式迭代超限")
                self._tick()
                self._assign_target(gen.target, item)
                if all(self._eval(cond) for cond in gen.ifs):
                    run_gens(gen_idx + 1)

        try:
            run_gens(0)
        finally:
            self.env = saved_env
        return set(out) if isinstance(node, ast.SetComp) else out

    def _eval_call(self, node):
        args = [self._eval(a) for a in node.args]
        kwargs = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise ValueError("不支持 **kwargs 展开")
            kwargs[kw.arg] = self._eval(kw.value)
        if len(args) + len(kwargs) > 16:
            raise ValueError("函数参数过多")

        if isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname == "print":
                self._print(*args)
                return None
            fn = SAFE_FUNCS.get(fname)
            if not fn:
                raise ValueError(f"不允许调用函数: {fname}")
            res = fn(*args, **kwargs)
            if isinstance(res, (range,)):
                return res
            if hasattr(res, "__iter__") and not isinstance(res, (str, bytes, list, tuple, dict, set)):
                res = list(res)
            return _check_val(res)

        if isinstance(node.func, ast.Attribute):
            obj = self._eval(node.func.value)
            attr = node.func.attr
            allowed = SAFE_METHODS.get(type(obj))
            if not allowed or attr not in allowed:
                raise ValueError(f"不允许调用方法: {type(obj).__name__}.{attr}")
            if attr in ("append", "add") and len(obj) >= MAX_SEQ_LEN:
                raise ValueError("容器元素数量超过上限")
            res = getattr(obj, attr)(*args, **kwargs)
            if attr in ("keys", "values", "items"):
                res = list(res)
            return _check_val(res)

        raise ValueError("不支持的函数调用形式")

    def _exec_stmt(self, stmt):
        self._tick()
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Break):
            raise _BreakSignal()
        if isinstance(stmt, ast.Continue):
            raise _ContinueSignal()
        if isinstance(stmt, ast.Assign):
            val = self._eval(stmt.value)
            for tgt in stmt.targets:
                self._assign_target(tgt, val)
            return
        if isinstance(stmt, ast.AugAssign):
            fn = BIN_OPS.get(type(stmt.op))
            if not fn:
                raise ValueError("不支持的增量运算符")
            cur = self._eval(stmt.target)
            rhs = self._eval(stmt.value)
            self._assign_target(stmt.target, fn(cur, rhs))
            return
        if isinstance(stmt, ast.Expr):
            val = self._eval(stmt.value)
            if val is not None:
                self.env["_"] = val
                self.expr_results.append((ast.unparse(stmt.value), val))
            return
        if isinstance(stmt, ast.If):
            branch = stmt.body if self._eval(stmt.test) else stmt.orelse
            for s in branch:
                self._exec_stmt(s)
            return
        if isinstance(stmt, ast.For):
            it = self._eval(stmt.iter)
            cnt = 0
            for item in it:
                cnt += 1
                if cnt > MAX_LOOP_ITERS:
                    raise ValueError(f"循环次数超限（上限 {MAX_LOOP_ITERS}）")
                self._assign_target(stmt.target, item)
                try:
                    for s in stmt.body:
                        self._exec_stmt(s)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
            else:
                for s in stmt.orelse:
                    self._exec_stmt(s)
            return
        raise ValueError(f"不允许的语句类型: {type(stmt).__name__}")

    def run(self, code: str) -> str:
        if len(code) > MAX_CODE_LEN:
            raise ValueError(f"代码过长（上限 {MAX_CODE_LEN} 字符）")
        tree = ast.parse(code, mode="exec")
        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > MAX_AST_NODES:
            raise ValueError(f"代码结构过于复杂（上限 {MAX_AST_NODES} 节点）")
        for stmt in tree.body:
            self._exec_stmt(stmt)

        lines = []
        if self.prints:
            lines.extend(self.prints)
        if self.expr_results:
            for expr_src, val in self.expr_results[-8:]:
                lines.append(f"{expr_src} = {format_value(val)}")
        # Also report assigned variables (concisely) if nothing was printed or expr-returned, or for quick reading
        var_items = [(k, v) for k, v in self.env.items() if k != "_"]
        if not lines and var_items:
            for k, v in var_items[-12:]:
                lines.append(f"{k} = {format_value(v)}")
        elif var_items and not self.prints:
            # Include key variables alongside bare expression if concise
            existing = "\n".join(lines)
            for k, v in var_items[-8:]:
                line = f"{k} = {format_value(v)}"
                if line not in existing:
                    lines.insert(0, line)
        return "\n".join(lines) if lines else "（执行完成，无输出）"


# ---------------------------------------------------------------------------
# Normalization, Extraction & Public Tool Protocol
# ---------------------------------------------------------------------------

def _normalize_code(raw: str) -> str:
    s = raw.strip()
    trans = str.maketrans({
        "×": "*",
        "÷": "/",
        "（": "(",
        "）": ")",
        "；": ";",
        "，": ",",
        "＝": "=",
        "−": "-",
        "—": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    })
    return s.translate(trans)


def evaluate(code: str) -> str:
    """Safely run restricted Python code in SafeSandbox and return formatted output."""
    cleaned = _normalize_code(code)
    if not cleaned:
        raise ValueError("空代码")
    return SafeSandbox().run(cleaned)


_FENCE_RE = re.compile(r"```(?:calc|py|python)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_CALC_PREFIX_RE = re.compile(r"^\s*(?:[`*>\-•]*\s*)?(?:CALC|PY)\b\s*[:：]?\s+(.+?)\s*[`*]*$", re.IGNORECASE)


def extract_code(reply: str):
    """Extract CALC/PY code (either fenced ```calc/py/python block or CALC-prefixed lines) from model reply."""
    if not reply:
        return None
    text = reply.split("</think>")[-1].strip()

    # 1. Check explicitly tagged ```calc / ```py / ```python block first
    m_fence = _FENCE_RE.search(text)
    if m_fence:
        body = m_fence.group(1).strip()
        lines = []
        for ln in body.splitlines():
            m = _CALC_PREFIX_RE.match(ln)
            lines.append(m.group(1) if m else ln)
        joined = "\n".join(lines).strip()
        if joined and len(joined) <= MAX_CODE_LEN:
            if not re.search(r"#include\b|__global__|__aicore__|void\s+\w+\s*\(", joined):
                return joined

    # 2. Check CALC/PY prefixed lines (single or multi-line)
    calc_lines = []
    in_calc_block = False
    for raw_ln in text.splitlines():
        ln = raw_ln.rstrip()
        m = _CALC_PREFIX_RE.match(ln.strip())
        if m:
            calc_lines.append(m.group(1).strip())
            in_calc_block = True
        elif in_calc_block and ln.strip() and not re.match(r"^(?:最终答案|依据|解析|答案|说明|注|```)", ln.strip()):
            if raw_ln.startswith((" ", "\t")) or re.match(r"^(?:elif|else|for|if|print\(|[A-Za-z_]\w*\s*=)", ln.strip()):
                calc_lines.append(ln)
            else:
                in_calc_block = False
    if calc_lines:
        return "\n".join(calc_lines)
    return None


# Backward-compatible alias
extract_expressions = extract_code


def request(reply: str):
    """If reply invokes CALC/PY tool, safely execute it and return formatted result; else None."""
    code = extract_code(reply)
    if code is None:
        return None
    try:
        res = evaluate(code)
        code_preview = code if len(code) <= 180 else code[:177] + "..."
        return f"已执行：\n{code_preview}\n精确结果：\n{res}"
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError, KeyError, IndexError, RecursionError) as exc:
        return f"代码执行失败（{exc}）。请修正语法或参数后再输出一行 CALC 重算，或直接核对作答。"


_CALC_CUE_RE = re.compile(
    r"(?:计算|求|等于多少|是多少|为多少|多少个|多少字节|多少次|多少块|几块|几个|几次|几倍|几轮|"
    r"最多|最少|至少|至多|上限|最大|最小|占用率|occupancy|比例|占比|百分比|%|"
    r"吞吐|带宽|算术强度|flop|gflop|tflop|加速比|周期|延迟|耗时|步长|stride|扇区|事务|bank|冲突|"
    r"下标|索引|编号|偏移|offset|总字节|字节数|字节|kib|mib|gib|kb|mb|gb|bytes?|"
    r"共享内存|shared|寄存器|register|线程块|总线程|warp|线程束|分歧|发散|浪费|越界|余数|整除|"
    r"取整|ceil|floor|padding|对齐|tile|分块|迭代|循环|流水|矩阵|维度|shape|ub|l1|gm|tiling|"
    r"fp16|fp32|fp64|bf16|int8|float|double|half|ieee|尾数|指数|偏置|舍入|fraction|"
    r"dim3|blockdim|griddim|threadidx|blockidx|openmp|firstprivate|reduction|卷积|掩码|光环)",
    re.IGNORECASE,
)

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_OPT_NUM_RE = re.compile(r"(?:^|\n)\s*[A-H][\.、:：\)\s]+[^\n]*\d", re.IGNORECASE)


def should_enable(q: str, tool=None) -> bool:
    """Enable unified computation sandbox for any question containing numerical/algorithmic cues."""
    if not q:
        return False
    if tool and tool.get("pick"):
        return False
    nums = _NUM_RE.findall(q)
    if len(nums) >= 2:
        return True
    if len(nums) == 1 and (_CALC_CUE_RE.search(q) or _OPT_NUM_RE.search(q)):
        return True
    return False


_HINT_RULES = [
    (
        re.compile(r"fp32|fp16|bf16|ieee|尾数|指数|偏置|舍入|fraction|浮点", re.I),
        "浮点可用 fp32(x) 单精度舍入、ieee754(sign, exp, 'frac_bits', bias=127) 解析位域。",
    ),
    (
        re.compile(r"占用率|occupancy|驻留|寄存器|共享内存|sm\b", re.I),
        "SM占用率可用 occupancy(tpb, reg_per_thread=0, smem_per_block=0, max_threads_sm=2048, max_blocks_sm=32, max_regs_sm=65536, max_smem_sm=0)。",
    ),
    (
        re.compile(r"越界|网格|grid|块内|线性|编号|行主序|列主序|下标|偏移|blockdim|threadidx|dim3", re.I),
        "网格/索引可用 grid_blocks(dims, block_dims)、idx_colmajor((x,y,z),(dx,dy,dz))（x最快）、idx_rowmajor((r,c),(H,W))（最右维最快）。",
    ),
    (
        re.compile(r"gemm|矩阵乘|分块|tile|分组|flop", re.I),
        "矩阵分块可用 gemm_tile(tm, tn, tk, elem_bytes=4)、gemm_groups(mr, nc, k_blocks)。",
    ),
    (
        re.compile(r"卷积|掩码|光环|halo|邻域", re.I),
        "2D卷积可用 conv_halo(out_h, out_w, k_h, k_w, stride=1, dilation=1)。",
    ),
    (
        re.compile(r"bank|冲突|扇区|sector|对齐|合并", re.I),
        "Bank冲突/扇区可用 bank_conflicts(items, num_banks=32, word_bytes=4, mode='word'|'bank'|'byte')、sectors_32b(byte_addrs)。",
    ),
    (
        re.compile(r"流水|重叠|h2d|d2h|批次|几批", re.I),
        "流水线总耗时可用 pipeline_time(stages, batches)。",
    ),
    (
        re.compile(r"cann|ascend|ub|tiling|双缓冲|逻辑块|核函数", re.I),
        "Ascend C切分与UB核算可用 cann_tiling(total_elems, tile_elems, num_blocks, elem_bytes=4, num_queues=3, double_buf=2, extra_bufs=0)。",
    ),
]


def message(enabled: bool, q: str = "") -> str:
    """Concise prompt teaching CALC sandbox + only the 1-2 most relevant domain primitives."""
    if not enabled:
        return ""
    hints = []
    if q:
        for pat, desc in _HINT_RULES:
            if pat.search(q):
                hints.append(desc)
                if len(hints) >= 2:
                    break
    hint_str = (" " + " ".join(hints)) if hints else ""
    return (
        "本题涉及数值/位表示/索引/资源计算，严禁心算。"
        "需要计算时，第一轮只输出一行 `CALC 表达式`（或多行 ```calc\\nPython代码\\n```，不要写解析或最终答案），本机沙箱将精确求值并在第二轮返回给你再作答。"
        "支持赋值、if/for、列表推导、len/set/count_freq/ceil/floor/cdiv/Fraction/print；幂用 `**`，参数须代入题面具体数字。"
        "示例：`CALC grid_blocks((130, 70), (32, 16))` 或 `CALC gx=ceil(130/16); gy=ceil(65/8); gx*gy`。"
        + hint_str
        + "若完全无需计算则直接答题。"
    )
