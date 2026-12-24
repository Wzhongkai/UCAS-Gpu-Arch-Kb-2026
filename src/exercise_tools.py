"""Typed, non-executing adapters for exercise templates and existing quant / calc.js sheets.

Each adapter receives just the question and its shared material. Only bind()
sees the choices. It never accepts a reference answer. Missing sheet fields stay null. Never run pasted code.
"""

import math
import re
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import quant


class Evidence(str):
    """The proof is displayable even if its target cannot be identified."""

    def __new__(cls, proof, value, unit):
        obj = str.__new__(cls, proof)
        obj.value, obj.unit = value, unit
        return obj


def focus(q):
    return re.split(r"[。？?]|\((?:单选|多选)\)", q.rstrip("。?"))[-1]


def target(q, proof, *rules):
    """A target must be unique before looking at the options."""
    ask = focus(q)
    matches = [r for r in rules if re.search(r[0], ask) and r[1] is not None]
    if len(matches) != 1:
        return proof
    _, value, *unit = matches[0]
    return Evidence(proof, value, unit[0] if unit else "")


def bind(parsed, evidence, ref, shared=""):
    if not isinstance(evidence, Evidence) or not parsed or parsed["multiple"] or parsed["selectFalse"]:
        return
    q = quant.norm(parsed["stem"])
    if re.search(
        r"错误|不正确|不可能|不包括|除外|不等于|至多相差|不属于|至少比|反例|哪项不|错误的是|最多比|之差|之和.*之和|改写|改动|翻倍后|减半后|换成|若将|假如",
        q,
    ):
        return
    # No mixed units, and no letter guessing if two alternatives are equivalent.
    val, unit = evidence.value, evidence.unit
    ask = focus(q)
    if re.search(
        r"(?<!地址)(?<!不)相差|多少倍|增幅|减少了|变化量|(?:线程|块)数之比|字节偏移量|每两个|不满足", ask
    ):
        return
    requested = re.search(r"(?<![a-z])(?:kib|kb|mib|mb|gb/s|gib/s|字节|%)(?![a-z])", ask)
    if (
        requested
        and unit not in ("roofline", "mask")
        and {"字节": "b"}.get(requested[0], requested[0]) != unit
    ):
        return
    if unit == "roofline":
        matches = []
        intensity, bottleneck = val
        if re.search("两位|2位", (shared or "") + q):
            intensity = Fraction(ratio(intensity.numerator, intensity.denominator))
        for o in parsed["options"]:
            m = re.fullmatch(
                r"(\d{1,12}(?:\.\d{1,8})?)flop/b,(带宽受限|算力受限|位于交点)", quant.norm(o["text"])
            )
            if not m:
                return
            if Fraction(m[1]) == intensity and m[2] == bottleneck:
                matches.append(o["letter"])
        if len(matches) != 1:
            return
        pick = matches[0]
        val, unit = f"{intensity} FLOP/B，{bottleneck}", ""
    elif unit == "mask":
        pairs = [(o["letter"], quant.norm(o["text"])) for o in parsed["options"]]
        if not all(len(t) == len(val) and re.fullmatch("[01]+", t) for _, t in pairs):
            return
        chosen = [key for key, t in pairs if t == val]
        if len(chosen) != 1:
            return
        pick = chosen[0]
    else:
        if (
            unit == "%"
            and "%" not in q
            and not all("%" in quant.norm(o["text"]) for o in parsed["options"])
        ):
            return
        if isinstance(val, Fraction) and val.denominator != 1:
            if re.search("两位|2位", (shared or "") + q):
                val = ratio(val.numerator, val.denominator)
        # Numeric options are never evaluated as code or expressions.
        if any(
            not re.fullmatch(
                r"[+-]?\d{1,17}(?:\.\d{1,8})?" + (r"(?:" + re.escape(unit) + r")?" if unit else ""),
                quant.norm(o["text"]),
            )
            for o in parsed["options"]
        ):
            return
        decision = quant.pick(parsed, quant.exact(Fraction(val), str(evidence), re.escape(unit)))
        if not decision:
            return
        pick = decision["pick"]
    display_unit = {"mask": "", "b": " B", "kib": " KiB", "gb/s": " GB/s"}.get(unit, unit)
    why = f"{evidence}\n本问结果 {val}{display_unit}，唯一匹配 {pick}。"
    return dict(
        mode="本机公式验算 · 题型模板",
        answer=f"【课程验算】\n{why}\n最终答案 {pick}",
        pick=pick,
        calculator=True,
        ref=ref,
        math=why,
    )


def ratio(n, d):
    return format((Decimal(n) / d).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "f")


def sheet(tool, values, proof):
    return dict(tool=tool, name=quant.NAMES[tool], values=values, why=proof, template=True)


def unique(pattern, s):
    vals = set(re.findall(pattern, s))
    return next(iter(vals)) if len(vals) == 1 else None


def number(pattern, s):
    return quant.get(s, pattern)


def numeric_tuple(pattern, s):
    found = unique(pattern, s)
    return tuple(map(int, found)) if found else ()


def warps(n, w, predicate):
    """Count active lanes, mixed warps and entirely idle warps, including a short last warp."""
    if not 1 <= n <= 1024 or not 1 <= w <= 128:
        raise ValueError("unsupported block or warp width")
    active = mixed = empty = 0
    for start in range(0, n, w):
        lanes = range(start, min(start + w, n))
        count = sum(predicate(i) for i in lanes)
        active += count
        mixed += 0 < count < len(lanes)
        empty += count == 0
    return active, mixed, empty


def paired(s, q, w):
    # Guard against the distinct adjacent-pair mapping.
    pair = re.search(
        r"(?:int|unsigned|size_t)?(\w+)=2\*blockidx\.x\*blockdim\.x\+threadidx\.x;(?:int)?(\w+)=\1\+blockdim\.x;",
        s,
    )
    n = number(r"(?:向量|数组)?长(?:度)?(?:为|=|是)?(\d+)", s)
    b = number(r"每(?:个)?(?:线程)?块(?:有|含)?(\d+)个?线程", s)
    if not (pair and n and b and b <= 1024 and re.search("最少|最小", s)):
        return ""
    first, second = pair.groups()
    if (
        s.count("if(") != 2
        or re.search(r"(?:\+\+|--|\+=|-=)", s)
        or not all(
            re.search(r"if\(" + re.escape(v) + r"<\w+\)\{?\w+\[" + re.escape(v) + r"\]=", s)
            for v in (first, second)
        )
    ):
        return ""
    guards = re.findall(r"if\(\w+<(\w+)\)", s)
    if len(set(guards)) != 1 or (guards[0].isdigit() and int(guards[0]) != n):
        return ""
    g = quant.ceil(n, 2 * b)
    base = (g - 1) * 2 * b
    a, d = min(b, n - base), max(0, n - base - b)
    result = (
        f"每块覆盖 2×{b} 项，共 {g} 块。末块基址 {base}，第一段有效 {a}，第二段有效 {d}。"
        f"写两项 {d} 个线程，只写一项 {a - d} 个。两条 if 分别有 "
        f"{int(0 < a < b and a % w != 0)}、{int(0 < d < b and d % w != 0)} 个混合束。"
    )
    t = number(r"threadidx\.x=(\d+)", q)
    if t is not None and t < b and re.search("最后|末块", q):
        result += f"末块线程 {t} 的两个下标为 {base + t} 和 {base + t}+{b}={base + t + b}。"
    return target(
        q,
        result,
        (r"网格.*几.*块|总块数|需要多少个?(?:线程)?块|(?:最少|至少).*?(?:几|多少)个?(?:线程)?块", g),
        (
            r"第二项.*下标|" + re.escape(second) + r".*(?:多少|下标|值)",
            base + t + b if t is not None and t < b and re.search("最后|末块", q) else None,
        ),
        (r"末块.*写两项|最后一块.*写两项", d),
        (r"(?:末块|最后一块).*只写一项", a - d),
        (r"第二条if.*(?:混合|分歧)", int(0 < d < b and d % w != 0)),
        (r"第一条if.*(?:混合|分歧)", int(0 < a < b and a % w != 0)),
    )


def calculate(key, stem, shared=""):
    """Return (short evidence, optional native sheet). Invalid or ambiguous inputs abstain."""
    if len(stem) + len(shared or "") > 24000:
        return "", None
    q = quant.norm(stem).replace("`", "")
    s = quant.norm(
        re.sub(r"/\*.*?\*/|//[^\n]*", "", (shared or "") + "\n" + stem, flags=re.DOTALL)
    ).replace("`", "")
    # In a latency ratio both accesses are fully specified regardless of replacement wording.
    if key == "calc-roofline" and "延迟" in q and "周期" in q:
        s = s.replace("替换", "")
    if re.search(
        r"(?<!\d)\d+\.\d+(?!\d|f\b)|(?:从|按)1(?:开始|起)|(?:非|没有)最小|步长不为|列优先展开|省略边界|不保证对齐",
        s,
    ):
        return "", None
    if key == "kernel-transpose":
        override = unique(r"pad(?:改成|改为)(\d{1,4})后", q)
        if override is not None and s.count("pad=") == 1:
            s = re.sub(r"pad=\d+", "pad=" + override, s)
            s = re.sub(r"pad(?:改成|改为)\d{1,4}后", "新行宽下", s)
    if re.search(
        r"\d{10,}|(?<=\d)\.\d(?!\d*f\b)|[yz]最快|改为|改成|调整为|更换|替换|删去|去掉|假设|从1开始|从1起算|跨步|膨胀|grid.stride|多像素",
        s,
    ):
        return "", None
    if (
        key.startswith("calc-")
        and re.search(r"__global__|threadidx\.|tl\.program_id", s)
        and key != "calc-index"
    ):
        return "", None
    if (
        key.startswith("calc-")
        and shared
        and not re.match(r"^(?:统一|通用|默认|作答|计算|题目)?(?:约定|说明|规则|假定)", shared.strip())
    ):
        # A second set of input data could override a standalone textbook formula.
        return "", None
    if re.search(
        r"每线程[一二两三四五六七八九0-9]+(?:项|个元素).*(?:改|变)|向上舍入|保留[三四五六3456]位|不计尾块|仅统计完整|无效线程不启动",
        s,
    ):
        return "", None
    w = quant.width(s)
    if not w or w > 128:
        return "", None
    if re.search(
        r"stride[=:]?[2-9]|步长(?:为|=)?[2-9]|(?<!不)翻转|从1开始|从一开始|有放回|重复执行|非最小|反向编号|向下舍入",
        s,
    ):
        return "", None
    try:
        return _dispatch(key, s, q, w)
    except (ArithmeticError, ValueError):
        return "", None


def _dispatch(key, s, q, w):
    slug = key.split("-", 1)[-1]
    if slug == "paired":
        return paired(s, q, w), None
    if slug == "launch":
        n = number(r"(?:向量|数组)(?:的)?长(?:度)?(?:为|=|是)?(\d+)", q)
        b = number(r"每(?:个)?(?:线程)?块(?:有|含|包含)?(\d+)个?线程", q)
        if (
            n
            and b
            and b <= 1024
            and re.search(r"线程(?:负责|处理)?(?:一|1)个?(?:项|元素|数据|位置)", q)
            and re.search(r"最少|最小|至少", q)
        ):
            g = quant.ceil(n, b)
            proof = f"ceil({n}/{b})={g} 块，启动 {g * b} 线程，多出 {g * b - n}。"
            return target(
                q,
                proof,
                (r"(?<!每)块数|(?:至少|需要|最少|启动).*?(?:几|多少)个?(?:线程)?块", g),
                (r"启动线程总数|总共启动多少个?线程$", g * b),
                (r"越界线程数|多少个?线程越界", g * b - n),
            ), sheet(2, [n, b, w], proof)
    if slug == "index":
        shape = numeric_tuple(r"(\d+)行(\d+)列", q)
        pos = numeric_tuple(r"元素\((\d+),(\d+)\)", q)
        if (
            shape
            and pos
            and "紧密" in q
            and pos[0] < shape[0]
            and pos[1] < shape[1]
            and ("行主序" in q) != ("列主序" in q)
        ):
            m, n = shape
            i, j = pos
            proof = f"行主序 {i}×{n}+{j}={i * n + j}，列主序 {j}×{m}+{i}={j * m + i}。"
            return target(
                q,
                proof,
                (r"一维元素下标", i * n + j if "行主序" in q else j * m + i if "列主序" in q else None),
            ), sheet(8, [m, n, i, j, None], proof)
        v = numeric_tuple(r"块长(\d+),blockidx\.x=(\d+),threadidx\.x=(\d+)", q)
        if v and v[2] < v[0] and f"连续{2 * v[0]}项" in q:
            b, g, t = v
            if "相邻两项" in q or "等长两段" in q:
                delta = 2 * t + 1 if "相邻两项" in q else t + b
                return target(
                    q,
                    f"第二项下标为块起点 {2 * b * g} 加块内偏移 {delta}，得到 {2 * b * g + delta}。",
                    (r"第二项全局下标", 2 * b * g + delta),
                ), None
    if slug in ("image", "grid", "corner", "divergence"):
        text = s if slug == "image" else q
        dims = numeric_tuple(
            r"宽(?:度)?(?:为|=)?(\d+)[、,]?高(?:度)?(?:为|=)?(\d+)", text
        ) or numeric_tuple(r"(?:图像|图片)(?:大小|尺寸)?(?:为|=)?(\d+)x(\d+)", text)
        block = numeric_tuple(r"(?:块|每组|blockdim)(?:尺寸|大小)?(?:为|=)?\(?(\d+)[x,](\d+)", text)
        width = number(r"wavefront宽(?:度)?(?:为)?(\d+)", text) if "wavefront" in text else w
        if slug == "image":
            guard = re.search(r"if\(([a-z_]\w*)<width&&([a-z_]\w*)<height\)", text)
            if not guard or text.count("if(") != 1:
                return "", None
            for axis, var in zip("xy", guard.groups()):
                if f"{var}=blockidx.{axis}*blockdim.{axis}+threadidx.{axis};" not in text:
                    return "", None
        if slug == "divergence" and ("||" in text or "或" in text or "<=" in text):
            return "", None
        if (
            dims
            and block
            and width
            and width <= 128
            and min(*dims, *block) > 0
            and block[0] * block[1] <= 1024
            and "最小" in text
        ):
            x, y = dims
            bx, by = block
            g = quant.ceil(x, bx) * quant.ceil(y, by)
            mix, total, off, _ = quant.pixels(x, y, bx, by, width)
            n = g * bx * by
            corner = ((x - 1) % bx + 1) * ((y - 1) % by + 1)
            proof = (
                f"网格 {g} 块，{total} 束。混合 {mix}，未分歧 {total - mix}（含全无效 {off}）。"
                f"角块有效 {corner}，无效 {bx * by - corner}。全图无效 {n - x * y}，有效率 {ratio(100 * x * y, n)}%。"
            )
            return target(
                q,
                proof,
                (r"线程组$|几个线程块$|网格.*块数$", g),
                (r"执行束|共启动多少个warp|总warp数", total),
                (r"右下角.*(?:无效线程|线程不写)", bx * by - corner),
                (r"右下角.*有效线程", corner),
                (r"全图无效线程", n - x * y),
                (r"全图.*(?:占比|百分比)", Fraction(100 * x * y, n), "%"),
                (r"(?<!未)(?<!不)(?:分歧|发散)(?:warp|线程束)", mix),
                (r"(?:未|不)(?:分歧|发散)(?:warp|线程束)", total - mix),
            ), sheet(0, [x, y, bx, by, width], proof)
    if slug in ("reduce", "reduction"):
        text = q if slug == "reduce" else s
        b = number(r"(\d+)个?线程(?:做|执行|进行|,输入)", text)
        rnd = number(r"第(\d+)轮", focus(q))
        inter = bool(re.search("交错(?:寻址)?[归规]约", text)) or (
            "gap*=2" in text and "%(2*gap)==0" in text
        )
        half = bool(re.search("连续(?:寻址)?折半", text)) or ("gap/=2" in text and "if(tid<gap)" in text)
        if not b or b > 1024 or b & (b - 1) or inter == half:
            return "", None
        rounds = b.bit_length() - 1
        proof = f"共 {rounds} 轮，合计 {b - 1} 次加法。"
        text = (
            text.split("(单选)")[0]
            if "(单选)" in text
            else text.replace("多少次__syncthreads()", "多少次同步")
        )
        if slug == "reduction" and text.count("__syncthreads()") == 2 and text.count("for(") == 1:
            if text.find("__syncthreads()") < text.find("for(") < text.rfind("__syncthreads()"):
                proof += f"循环前一次、每轮一次，每线程 {rounds + 1} 次同步。"
            if f"从1到{b}的连续整数" in text:
                proof += f"输入和为 {b * (b + 1) // 2}。"
        if rnd and rnd <= rounds:
            active, mixed, _ = warps(b, w, lambda i: i % (1 << rnd) == 0 if inter else i < b >> rnd)
            proof += f"第 {rnd} 轮，{active} 个线程加，{mixed} 个混合束。"
            return target(
                q,
                proof,
                (r"线程执行加法", active),
                (r"(?:warp|线程束).*(?:分歧|发散)|(?:分歧|发散)(?:warp|线程束)", mixed),
            ), sheet(11, [b, b >> rnd, w], proof) if half else None
        return (
            (
                target(
                    q,
                    proof,
                    (r"__syncthreads|几次同步", rounds + 1 if "每线程" in proof else None),
                    (r"共执行几次整数加法|加法总数", b - 1),
                    (r"dst\[0\].*值", b * (b + 1) // 2 if "输入和" in proof else None),
                ),
                None,
            )
            if rnd is None
            else ("", None)
        )
    if slug in ("conv2", "interior"):
        if slug == "conv2":
            sr = numeric_tuple(r"s=(\d+)[、,]r=(\d+)", s)
            if (
                not sr
                or "row>=r&&row<s-r&&col>=r&&col<s-r" not in s
                or "__shared__floattile[s][s]" not in s
            ):
                return "", None
            side, r = sr
        else:
            pair = numeric_tuple(r"输入块(\d+)x(\d+)", q)
            k = number(r"核边长(\d+)", q)
            if not pair or pair[0] != pair[1] or not k or k % 2 == 0 or "每格一线程" not in q:
                return "", None
            side, r = pair[0], k // 2
        if 0 <= 2 * r < side <= 32:
            active, mix, empty = warps(
                side**2, w, lambda i: r <= i // side < side - r and r <= i % side < side - r
            )
            mul = active * (2 * r + 1) ** 2
            proof = f"输出 {active} 项，混合 {mix} 束，全不计算 {empty} 束。乘法 {mul} 次，平均复用 {ratio(mul, side**2)} 次。"
            if slug == "conv2":
                proof += f"共享 tile 占 {side * side * 4} 字节。"
            return target(
                q,
                proof,
                (r"输出元素", active),
                (r"tile.*字节", side * side * 4, "b"),
                (r"分歧warp", mix),
                (r"完全不计算", empty),
                (r"次.*乘法", mul),
                (r"平均被读取", Fraction(mul, side**2)),
            ), sheet(3, [2, None, 2 * r + 1, side - 2 * r], proof)
    if slug in ("gemm", "matmul", "tilelang"):
        if slug == "gemm":
            dims = numeric_tuple(r"m=(\d+)[、,]n=(\d+)[、,]k=(\d+)", s)
            t = number(r"模板t=(\d+)", s)
            if not t or "base+=t" not in s or "__shared__float" not in s or "块为txt" not in s:
                return "", None
            a = b = k = t
            size = 4
        elif slug == "matmul":
            shape = numeric_tuple(r"a\((\d+)x(\d+)\)乘b\((\d+)x(\d+)\)", q)
            t = number(r"均按(\d+)分块", q)
            if not shape or shape[1] != shape[2] or not t:
                return "", None
            dims = shape[0], shape[3], shape[1]
            a = b = k = t
            size = None
        else:
            dims = numeric_tuple(r"m/n/k=(\d+)/(\d+)/(\d+)", q)
            tile = numeric_tuple(r"bm/bn/bk=(\d+)/(\d+)/(\d+)", q)
            if not tile or "fp16" not in q:
                return "", None
            a, b, k = tile
            size = 2
        if dims and min(*dims, a, b, k) > 0:
            m, n, depth = dims
            gx, gy, p = quant.ceil(n, b), quant.ceil(m, a), quant.ceil(depth, k)
            tail = depth - (p - 1) * k
            proof = (
                f"横向 {gx} 块，纵向 {gy} 块，共 {gx * gy} 块，K 循环 {p} 轮。"
                f"A、B 元素分别跨 {gx}、{gy} 个输出块。单级 A+B 共 {(a + b) * k} 项。"
            )
            if size:
                proof += f"单级输入 {(a + b) * k * size} 字节。"
            if slug == "matmul":
                proof += f"完整行块末轮 A 实读 {a * tail} 项。"
            if slug == "gemm":
                proof += f"右下角末轮 A 实读 {(m - (gy - 1) * a) * tail} 项，每个有效输出补零 {p * k - depth} 次。"
                if s.count("__syncthreads()") == 2 and s.count("for(") == 2:
                    proof += f"每轮两次同步，共 {2 * p} 次。"
            return target(
                q,
                proof,
                (r"输出网格.*块", gx * gy),
                (r"需要几轮|循环几轮", p),
                (r"每个线程.*同步", 2 * p if "每轮两次" in proof else None),
                (r"固定一个a元素", gx),
                (r"固定一个b元素", gy),
                (r"共享.*几项", (a + b) * k),
                (r"共享.*(?:字节|多少b)", (a + b) * k * size if size else None, "b"),
                (r"右下角块.*末?一?轮.*a.*读取", (m - (gy - 1) * a) * tail),
                (r"完整行块.*从a实读", a * tail),
                (r"有效输出.*k越界补零", p * k - depth),
            ), sheet(10, [m, n, depth, a, b, k, size], proof)
    return _other(slug, s, q, w)


def _other(slug, s, q, w):
    if slug in ("dynamic", "resident"):
        text = s if slug == "dynamic" else q
        limits = numeric_tuple(r"(\d+)块、(\d+)线程、(\d+)warp", text)
        b = number(r"每块(\d+)线程", text)
        reg = number(r"每线程(?:实际占|使用)?(\d+)个寄存器", text)
        regs = number(r"(\d+)个寄存器", text.split("每块")[0])
        cap = number(r"(\d+)kib共享内存", text.split("每块")[0])
        if not (limits and b and b <= 1024 and reg and regs and cap and min(limits) > 0):
            return "", None
        if slug == "dynamic":
            parts = numeric_tuple(r"=buf\+(\d+)\+(\d+)\*lane;", text)
            if not parts or "extern__shared__floatbuf[]" not in text or f"slot<{parts[1]};" not in text:
                return "", None
            mem = 4 * (parts[0] + parts[1] * b)
        else:
            per = number(r"每块\d+线程、(\d+)kib共享", text)
            if not per:
                return "", None
            mem = 1024 * per
        blocks, threads, warps_max = limits
        u = quant.ceil(b, w)
        caps = [blocks, threads // b, warps_max // u, regs // (b * reg), cap * 1024 // mem]
        k = min(caps)
        proof = (
            f"每块 {b * reg} 个寄存器、{mem} 字节共享。按块数、线程、warp、寄存器、共享的上限依次为 {caps}。"
            f"驻留 {k} 块，{k * b} 线程，合计 {quant.fmt(k * mem / 1024)} KiB，占用率 {ratio(100 * k * u, warps_max)}%。"
        )
        return target(
            q,
            proof,
            (r"每块.*字节动态共享", mem, "b"),
            (r"只看共享内存", caps[4]),
            (r"只看寄存器", caps[3]),
            (r"驻留块数|综合.*驻留几个线程块", k),
            (r"驻留线程数", k * b),
            (r"驻留块合计共享内存", Fraction(k * mem, 1024), "kib"),
            (r"占用率", Fraction(100 * k * u, warps_max), "%"),
        ), sheet(1, [b, threads, blocks, warps_max, reg, regs, mem, cap, None, w], proof)
    if slug in ("conv1", "dot"):
        text = s if slug == "conv1" else q
        arr = unique(r"(?:输入(?:src=)?|n=)\[([0-9,、-]+)\]", text)
        mask = unique(r"(?:掩码(?:mask=)?|m=)\[([0-9,、-]+)\]", text)
        if (
            not arr
            or not mask
            or max(len(arr), len(mask)) > 512
            or re.search(r"(?<!不)翻转|反转|步长[2-9]", text)
        ):
            return "", None
        xs = [int(x) for x in re.split("[,、]", arr)]
        ms = [int(x) for x in re.split("[,、]", mask)]
        n, m = len(xs), len(ms)
        if m % 2 == 0 or n < m:
            return "", None
        if slug == "conv1":
            if (
                "col=pos+tap-radius" not in s
                or "src[col]*mask[tap]" not in s
                or number(r"radius=(\d+)", s) != m // 2
                or number(r"length=(\d+)", s) != n
            ):
                return "", None
            mode = "same"
        else:
            mode = unique(r"valid|same|full", q)
        if not mode:
            return "", None
        pad = {"valid": 0, "same": m // 2, "full": m - 1}[mode]
        i = number(r"(?:dst|p)\[(\d+)\]", q)
        if i is not None and i < n + 2 * pad - m + 1:
            terms = [(xs[i + j - pad], v) for j, v in enumerate(ms) if 0 <= i + j - pad < n]
            if not all(abs(x) < 1000000 for x in xs + ms):
                return "", None
            proof = f"左补 {pad} 项，输出下标 {i} 的输入起点 {i - pad}，有效项乘积和 {sum(x * y for x, y in terms)}。"
            proof = target(q, proof, (r"(?:dst|p)\[\d+\].*(?:值|多少)", sum(x * y for x, y in terms)))
            # Native sheet indexes the same-mode output. Do not pass a full or valid index as-is.
            if mode == "same":
                return proof, sheet(4, [arr.replace("、", ","), mask.replace("、", ","), i, 0], proof)
            return proof, None
        if slug == "conv1" and "if(col>=0&&col<length)" in s:
            return target(
                q,
                f"完整窗口 {n - m + 1} 个。跳过越界时掩码读取 {n * m - pad * (pad + 1)} 次。",
                (r"全部掩码", n - m + 1),
                (r"读取mask", n * m - pad * (pad + 1)),
            ), None
    if slug in ("traffic", "burst"):
        if slug == "burst":
            n = number(r"一个(\d+)线程块", s)
            offset = number(r"offset=(\d+)", s)
            seg = number(r"对齐的(\d+)b段", s)
            align = number(r"首地址(\d+)b对齐", s)
            if not (
                n
                and seg
                and align
                and align % seg == 0
                and offset is not None
                and "src[offset+tid]" in s
                and "float*src" in s
                and "tid=threadidx.x" in s
            ):
                return "", None
            start = 4 * offset
        else:
            n = number(r"连续读取(\d+)个float", q)
            start = number(r"段起点(\d+)b", q)
            seg = number(r"突发段(\d+)b", q)
        if n and seg and start is not None:
            useful = 4 * n
            count = quant.ceil(start % seg + useful, seg)
            actual = count * seg
            proof = (
                f"起点偏移 {start} B，首束有效 {min(w, n) * 4} B，合计有效 {useful} B，跨 {count} 段，"
                f"实际 {actual} B，多传 {actual - useful} B。"
            )
            peak = number(r"峰值(\d+)gb/s", s)
            if peak:
                proof += f"带宽上界 {ratio(peak * useful, actual)} GB/s。"
            return target(
                q,
                proof,
                (r"偏移多少字节", start, "b"),
                (r"第一个warp.*有效", min(n, w) * 4, "b"),
                (r"有效请求", useful, "b"),
                (r"几次突发|多少次突发", count),
                (r"实际传输", actual, "b"),
                (r"没有被.*使用", actual - useful, "b"),
                (r"有效(?:带宽|吞吐).*上界", Fraction(peak * useful, actual) if peak else None, "gb/s"),
            ), sheet(7, [n, 4, seg, start % seg], proof)
    if slug in ("bank", "transpose"):
        text = s if slug == "transpose" else q
        banks = number(r"(\d+)个bank", text)
        dims = numeric_tuple(r"floattile\[(\d+)\]\[(\d+)(?:\+pad)?\]", text)
        if not (banks and dims and dims[0] >= w and "4b" in text):
            return "", None
        col = 0
        rows, stride = dims
        if slug == "transpose":
            pad = number(r"pad=(\d+)", text)
            col = number(r"threadidx\.y=(\d+)", text)
            if pad is None or col is None or "tile[tx][ty]" not in s or "起点在bank0" not in s:
                return "", None
            stride += pad
        elif "tile[t][0]" not in q or "完整warp" not in q:
            return "", None
        if not stride or col >= stride:
            return "", None
        touched = min(w, banks // math.gcd(stride, banks))
        proof = (
            f"行跨度 {stride} 字，分配 {rows * stride * 4} B。按列读相邻 lane 差 {stride * 4} B，"
            f"涉及 {touched} 个 bank，最多 {quant.ceil(w, touched)} 路。"
        )
        lane = number(r"lane(\d+)", q)
        if lane is not None and lane < w and "tile[ty][tx]=" in text:
            proof += f"该 lane 写入 bank {(col * stride + lane) % banks}。"
            return target(q, proof, (r"写入.*bank", (col * stride + lane) % banks)), None
        return target(
            q,
            proof,
            (r"分配量", rows * stride * 4, "b"),
            (r"相邻(?:lane|线程).*字节", stride * 4, "b"),
            (r"不同的?bank", touched),
            (r"冲突路数|几路冲突", quant.ceil(w, touched)),
        ), sheet(6, [banks, w, stride, col], proof)
    if slug in ("triton", "softmax"):
        text = s if slug == "softmax" else q
        nw = number(r"num_warps=(\d+)", text)
        n = number(r"(?:一行|、)(\d+)列", text)
        vector = number(r"向量长(\d+)", text)
        if n and "最小2的幂" in text:
            width = 1 << (n - 1).bit_length()
            proof = f"行宽 {n} 上取 2 的幂为 {width}，每行屏蔽 {width - n} 项。"
            rows = number(r"输入(\d+)行", text)
            if rows:
                proof += f"总屏蔽 {rows * (width - n)} 项。"
            if rows and nw and re.search(r"寄存器|驻留|几批", focus(q)):
                return programs(text, w, nw, rows, q), None
            return target(
                q,
                proof,
                (r"block_size|block等于", width),
                (r"mask掉多少列", width - n),
                (r"一共屏蔽", rows * (width - n) if rows else None),
            ), sheet(9, [n, width, nw, w], proof)
        b = number(r"每个程序处理(\d+)个位置", q)
        if vector and b and nw:
            proof = f"需 {quant.ceil(vector, b)} 个程序，完整块平均每线程 {ratio(b, nw * w)} 项。"
            return target(
                q, proof, (r"平均每线程", Fraction(b, nw * w)), (r"程序实例", quant.ceil(vector, b))
            ), sheet(9, [vector, b, nw, w], proof)
    if slug == "programs":
        nw = number(r"用(\d+)warp", q)
        if nw:
            return programs(q, w, nw), None
    if slug == "roofline":
        nums = numeric_tuple(r"每项做(\d+)flop,全局读写合计(\d+)个fp32。峰值(\d+)gflop/s,带宽(\d+)gb/s", q)
        if nums and min(nums) > 0:
            f, n, p, g = nums
            proof = f"算术强度 {f}/{n * 4}={ratio(f, n * 4)} FLOP/B，分界 {p}/{g}={ratio(p, g)} FLOP/B。"
            proof += (
                "带宽受限。" if f * g < p * n * 4 else "算力受限。" if f * g > p * n * 4 else "位于交点。"
            )
            if "算术强度" in q and "瓶颈" in q:
                label = "带宽受限" if f * g < p * n * 4 else "算力受限" if f * g > p * n * 4 else "位于交点"
                proof = Evidence(proof, (Fraction(f, n * 4), label), "roofline")
            return proof, sheet(5, [f, n, 4, p / 1000, g], proof)
    if slug == "mpi" and "余项" in q:
        args = numeric_tuple(r"(\d+)个元素均分给(\d+)个进程", q)
        i = number(r"进程(\d+)", q)
        z = number(r"每项(\d+)b", q)
        if args and i is not None and i < args[1] and "从小到大" in q and "从0起" in q:
            n, p = args
            size = n // p + int(i < n % p)
            return target(
                q,
                f"进程 {i} 分到 {size} 项，起始下标 {i * (n // p) + min(i, n % p)}。"
                + (f"共 {size * z} B。" if z else ""),
                (r"分到几项", size),
                (r"有效载荷", size * z if z else None, "b"),
            ), None
    if slug == "fft" and "实数" in q and re.search("非冗余|半谱|非负频率", q):
        n = number(r"(?:长度|点数|n)(?:为|=|是)?(\d+)", q)
        z = number(r"每个复数(?:占|为)?(\d+)(?:b|字节)", q)
        if n and "一维" in q:
            return target(
                q,
                f"非冗余半谱 {n // 2 + 1} 个复数。" + (f"共 {(n // 2 + 1) * z} B。" if z else ""),
                (r"(?:几|多少)个?复数", n // 2 + 1),
                (r"多少b", (n // 2 + 1) * z if z else None, "b"),
            ), None
    return extra(slug, s, q, w)


def programs(s, w, nw, rows=None, q=None):
    sm = number(r"(\d+)个sm", s)
    reg = number(r"每线程实际(?:使用|用)(\d+)个寄存器", s)
    caps = numeric_tuple(r"(\d+)个寄存器、(\d+)warp(?:和|、最多)(\d+)块", s)
    if not (sm and reg and caps and nw and min(caps) > 0):
        return ""
    usage = nw * w * reg
    a, b, c = caps[0] // usage, caps[1] // nw, caps[2]
    k = min(a, b, c)
    proof = f"每程序 {usage} 个寄存器。按寄存器、warp、块上限分别为 {a}、{b}、{c}，每 SM 驻留 {k} 个，整卡 {k * sm} 个。"
    proof += f"整批调度需 {quant.ceil(rows, k * sm)} 批。" if rows and k else ""
    return target(
        q or s,
        proof,
        (r"仅看寄存器", a),
        (r"仅看warp", b),
        (r"每个程序.*寄存器", usage),
        (r"合并.*每sm|综合.*每个sm", k),
        (r"整卡同时", k * sm),
        (r"几批", quant.ceil(rows, k * sm) if rows and k else None),
    )


def extra(slug, s, q, w):
    if slug == "paths":
        data = numeric_tuple(
            r"if\(tid<(\d+)\)\{value\+=(\d+);if\(tid%(\d+)==(\d+)\)value\*=(\d+);\}else\{value-=(\d+);\}", s
        )
        slots = numeric_tuple(
            r"执行(\d+)条公共指令,外层真路径另执行(\d+)条,内层真路径再执行(\d+)条,外层假路径另执行(\d+)条",
            s,
        )
        init = number(r"输入元素均为(\d+)", s)
        if (
            data
            and slots
            and init is not None
            and f"一个{w}线程块" in s
            and f"发射占{w}个槽" in s
            and "tid=threadidx.x" in s
        ):
            t, inc, mod, rem, factor, dec = data
            if not mod or t > w or rem >= mod:
                return "", None
            inner = sum(i % mod == rem for i in range(t))
            counts = (w, t, inner, w - t)
            used = sum(a * b for a, b in zip(slots, counts))
            total = w * sum(a for a, b in zip(slots, counts) if b)
            if not total:
                return "", None
            out = (t - inner) * (init + inc) + inner * (init + inc) * factor + (w - t) * (init - dec)
            proof = f"外真 {t}，内真 {inner}，外假 {w - t}。输出和 {out}。有效线程指令 {used}，发射槽 {total}，利用率 {ratio(used * 100, total)}%。"
            return target(
                q,
                proof,
                (r"外层else", w - t),
                (r"内层.*掩码.*1", inner),
                (r"输出.*之和", out),
                (r"有效线程指令", used),
                (r"simd利用率", Fraction(100 * used, total), "%"),
            ), None
    if slug == "child":
        n = number(r"length=(\d+)", s)
        jobs = number(r"jobs=(\d+)", s)
        p = number(r"父网格.*?一个(\d+)线程块", s)
        b = number(r"<<<blocks,(\d+)>>>", s)
        if not (
            p
            and n
            and jobs
            and b
            and b <= 1024
            and p <= 1024
            and "if(job<jobs)" in s
            and "job=threadidx.x" in s
            and f"blocks=(length+{b - 1})/{b}" in s
            and "dst+job*length" in s
            and "if(pos<length)" in s
            and "pos=blockidx.x*blockdim.x+threadidx.x" in s
        ):
            return "", None
        j = min(p, jobs)
        blocks = j * quant.ceil(n, b)
        total = blocks * b
        proof = f"{j} 个父线程各发射一次，子块共 {blocks} 个，子线程 {total} 个，未写 {total - j * n} 个。"
        # An ordinal ("the k-th block") counts from one. An index is already zero based.
        ordinal = number(r"第(\d+)个?(?:线程)?块", q)
        index = number(r"(?:blockidx\.x|块号|块编号)(?:为|=|是)?(\d+)", q)
        thread = number(r"(?:threadidx\.x|线程号|线程)(?:为|=|是)?(\d+)", q)
        if ordinal and index is None and not re.search("第0块|第0个|从0计第|第一个块编号为1", s):
            index = ordinal - 1
        if (
            index is not None
            and thread is not None
            and (ordinal is None or ordinal == index + 1)
            and re.search("最后一个有效父线程|末个有效父线程", q)
            and "第" + str(thread) + "个线程" not in q
            and thread < b
            and index * b + thread < n
        ):
            idx = (j - 1) * n + index * b + thread
            return target(
                q,
                proof
                + f"子块 blockIdx.x={index}，线程号 {thread}，下标 {j - 1}×{n}+{index}×{b}+{thread}={idx}。",
                (r"写入.*下标", idx),
            ), None
        return target(
            q,
            proof,
            (r"启动几次", j),
            (r"子网格.*几个线程块", blocks),
            (r"子线程总数", total),
            (r"子线程没有写", total - j * n),
        ), None
    if slug == "budget":
        args = numeric_tuple(r"每块(\d+)线程,每线程占(\d+)个共享float,另有全块共用的(\d+)个float", q)
        cap = number(r"每sm(\d+)kib", q)
        if args and cap and "仅考虑共享" in q and args[0]:
            b, p, f = args
            n = b * p + f
            if not n:
                return "", None
            k = cap * 1024 // (n * 4)
            return target(
                q,
                f"每块 {b}×{p}+{f}={n} 个 float，占 {n * 4} 字节。仅看共享可放 {k} 块。",
                (r"每块float", n),
                (r"每块字节", n * 4, "b"),
                (r"最多块数", k),
            ), None
        regs = numeric_tuple(r"(\d+)个寄存器,要同时放(\d+)块,每块(\d+)线程", q)
        if regs and min(regs) > 0:
            r, k, b = regs
            return target(
                q, f"按总量向下取整 {r}//({k}×{b})={r // (k * b)}。", (r"每线程.*寄存器", r // (k * b))
            ), None
    if slug == "mask":
        size = number(r"(\d+)个线程", q)
        cond = numeric_tuple(r"if\(id<(\d+)\)\{if\(id%(\d+)==(\d+)\)x;elsey;\}elsez;", q)
        if size and size <= 128 and cond and cond[1] and "最左位是线程0" in s and "最右" not in s:
            k, d, r = cond
            masks = [
                "".join("1" if fn(i) else "0" for i in range(size))
                for fn in (
                    lambda i: i < k,
                    lambda i: i < k and i % d == r,
                    lambda i: i < k and i % d != r,
                    lambda i: i >= k,
                )
            ]
            proof = "按线程 0 在最左，外层真、X、Y、Z 掩码依次为 " + "、".join(masks) + "。"
            return target(
                q,
                proof,
                *[
                    (pattern, m, "mask")
                    for pattern, m in zip(("尚未做内层", "执行x", "执行y", "执行z"), masks)
                ],
            ), None
    if slug == "simd":
        n = number(r"(\d+)(?:轮迭代|个线程紧凑)", q)
        if n:
            groups = quant.ceil(n, w)
            if "每轮独占一个线程" in q:
                return target(q, f"最少 ceil({n}/{w})={groups} 束。", (r"最少几个warp", groups)), None
            a = number(r"全体执行(\d+)条", q)
            b = number(r"继续执行(\d+)条", q) or number(r"重组执行(\d+)条", q)
            if a and b and ("全部有效线程继续" in q or "每束仅1个线程" in q):
                h = n if "全部有效线程继续" in q else groups
                g2 = quant.ceil(h, w) if "紧凑重组" in q else groups
                used = n * a + h * b
                allslots = w * (groups * a + g2 * b)
                return target(
                    q,
                    f"两段分别发射 {groups}、{g2} 束。有效 {used}，总槽位 {allslots}，利用率 {ratio(100 * used, allslots)}%。",
                    (r"simd利用率", Fraction(100 * used, allslots), "%"),
                ), None
    if slug in ("padding", "reads", "halo"):
        dim = 2 if slug == "halo" else 1
        nm = numeric_tuple(
            r"输入长(?:度)?(?:为|=)?(\d+)[,、]掩码长(?:度)?(?:为|=)?(\d+)", q
        ) or numeric_tuple(r"n=(\d+)[、,]m=(\d+)", q)
        if dim == 2:
            shape = numeric_tuple(r"输入(\d+)x(\d+)、核(\d+)x(\d+)", q)
            if not shape or shape[0] != shape[1] or shape[2] != shape[3] or "same" not in q:
                return "", None
            nm = shape[0], shape[2]
        if nm and nm[0] >= nm[1] and nm[1] % 2 and "步长为2" not in q:
            n, m = nm
            r = m // 2
            complete = (n * m) ** dim
            active = (n * m - r * (r + 1)) ** dim
            padded = (n + m - 1) ** dim - n**dim
            if slug == "padding":
                i = number(r"valid的p\[(\d+)\]", q)
                proof = f"valid 长 {n - m + 1}，full 长 {n + m - 1}，same 合计补 {m - 1}。"
                if i is not None and i < n - m + 1:
                    proof += f"对应 full 下标 {i + m - 1}。"
                return target(
                    q,
                    proof,
                    (r"valid有几个输出", n - m + 1),
                    (r"full有几个输出", n + m - 1),
                    (r"same两端合计", m - 1),
                    (r"在full中对应", i + m - 1 if i is not None and i < n - m + 1 else None),
                ), None
            proof = f"same 外补 {padded} 格。含补零共 {complete} 次，跳过越界 {active} 次，少 {complete - active} 次。"
            if "valid" in q:
                proof = f"valid 共有 {n - m + 1} 个窗口，每窗 {m} 项，共 {(n - m + 1) * m} 次。"
            if "平均" in q:
                proof += f"含补零数组每格平均 {ratio(complete, n + m - 1)} 次。"
            return target(
                q,
                proof,
                (r"补零也乘", complete),
                (r"跳过越界.*省", complete - active),
                (r"跳过越界(?:,共|后乘法)", active),
                (r"补零格总数", padded),
                (r"valid.*掩码共读", (n - m + 1) * m),
                (r"含补零.*平均", Fraction(complete, n + m - 1)),
            ), sheet(3, [dim, n, m, None], proof) if "valid" not in q else None
    if slug == "reuse":
        parts = numeric_tuple(r"([123])维内部输出块每维(\d+),核每维(\d+)", q)
        if parts and min(parts) > 0:
            d, t, k = parts
            side = t + k - 1
            uses, loads = (t * k) ** d, side**d
            return target(
                q,
                f"输入边 {side}，共加载 {loads} 项，逐项读 {uses} 次，复用比 {ratio(uses, loads)}。",
                (r"每维多长", side),
                (r"加载多少个", loads),
                (r"平均|几倍", Fraction(uses, loads)),
            ), sheet(3, [d, None, k, t], "") if k % 2 else None
    if slug == "bandwidth":
        vals = numeric_tuple(r"时钟(\d+)mhz,每周期传两次,总位宽(\d+)bit", q)
        if vals and min(vals) > 0:
            x, b = vals
            return target(
                q,
                f"峰值 {x}×2×{b}/8000={ratio(x * 2 * b, 8000)} GB/s。",
                (r"峰值", Fraction(x * 2 * b, 8000), "gb/s"),
            ), None
        size = number(r"(\d+)阶fp32方阵", q)
        ms = number(r"耗时(\d+)ms", q)
        if size and ms and re.search(r"c\+?=ab", q) and "只计必需" in q:
            count = 4 if "c+=ab" in q else 3
            amount = count * size * size * 4
            return target(
                q,
                f"必需读写 {count} 个方阵，共 {amount} B，除以 {ms}×10⁶ 得 GB/s。",
                (r"有效带宽", Fraction(amount, ms * 10**6), "gb/s"),
            ), None
    if slug == "allocation":
        dims = numeric_tuple(r"(\d+)x(\d+)个double", q)
        if dims and "完整复制" in q:
            z = dims[0] * dims[1] * 8
            return target(q, f"共 {z // 8} 个 double，复制 {z} B。", (r"字节数", z, "b")), None
        args = numeric_tuple(r"网格(\d+)块,每块\d+线程,共享一个长度为(\d+)的int数组。每sm(\d+)kib", q)
        if args and min(args) > 0:
            g, n, cap = args
            z = n * 4
            return target(
                q,
                f"每块一份 {z} B，累计 {g} 份共 {g * z} B，仅按容量单 SM 可放 {cap * 1024 // z} 份。",
                (r"创建几个", g),
                (r"容量相当", cap * 1024 // z),
                (r"累计分配", g * z, "b"),
            ), None
    if slug == "parallel":
        args = numeric_tuple(r"(\d+)个有效父线程各启动一次子网格,每个子网格处理(\d+)项,每块(\d+)线程", q)
        if args and min(args) > 0 and "一线程一项" in q and "最少" in q:
            g, n, b = args
            return target(
                q,
                f"共 {g} 个子网格，每个 {quant.ceil(n, b)} 块。",
                (r"启动总次数", g),
                (r"子块总数", g * quant.ceil(n, b)),
            ), None
        g = number(r"启动(\d+)个gang", q)
        n = number(r"(\d+)次迭代", q)
        if g and n and "每gang调一次foo" in q and "每次调一次bar" in q:
            return target(
                q, f"组外层调用 {g} 次，分摊后的迭代共 {n} 次。", (r"foo的总", g), (r"bar的总", n)
            ), None
    if slug == "roofline":
        pair = numeric_tuple(r"全局读(\d+)周期,一次共享读(\d+)周期", q)
        if pair and pair[1]:
            return target(
                q, f"只计一次延迟，比例 {pair[0]}/{pair[1]}。", (r"延迟之比", Fraction(*pair))
            ), None
    return "", None
