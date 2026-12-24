"""Bounded checks for introductory GPU exercises. No question IDs or answer keys."""
import ast
import html
import re
import unicodedata
from fractions import Fraction


def norm(s):
    s = html.unescape(unicodedata.normalize("NFKC", s))
    s = re.sub(r"\\(?=[_*]|\s*$)", "", s, flags=re.M)
    return " ".join(s.strip(" \n\r\t●•").split()).lower().replace("×", "x").replace("−", "-")


def tight(s):
    return norm(s).replace(" ", "").rstrip(";\\●•")


def number(s):
    """Only small arithmetic expressions, including properly grouped thousands."""
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s.strip()).replace("x", "*")
    if len(s) > 96 or not re.fullmatch(r"[\d +*/()\-]+", s) or re.search(r"\d{13}", s):
        return None

    def visit(t):
        if isinstance(t, ast.Constant) and type(t.value) is int:
            return Fraction(t.value)
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return -visit(t.operand)
        if isinstance(t, ast.BinOp):
            a, b = visit(t.left), visit(t.right)
            if isinstance(t.op, ast.Add):
                return a + b
            if isinstance(t.op, ast.Sub):
                return a - b
            if isinstance(t.op, ast.Mult):
                return a * b
            if isinstance(t.op, ast.Div):
                return a / b
        raise ValueError

    try:
        return visit(ast.parse(s, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def bind(opts, predicate, proof, multi=False, strict=False):
    hits = [key for key, option in opts if predicate(option)]
    if len(hits) == 1 or (multi and hits):
        return proof, "".join(hits)
    if strict:
        return proof.rstrip("。") + ("。存在等价选项" if hits else "。没有匹配的选项，请核对原文"), ""


def numeric(opts, result, proof):
    return bind(opts, lambda s: number(s) == result, proof, strict=all(number(s) is not None for _, s in opts))


def matrix(s, opts, original):
    code = tight(s)
    if not re.search(r"matrixadd|matrixaddition|矩阵相加|矩阵加法", code):
        return
    if re.search(r"column-major|列主序|转置|transpose|pitch|leadingdimension", code):
        return
    if "i<rows" not in code or "j<cols" not in code:
        return
    sig = re.search(r"matrixadd\w*\(([^)]+)\)", code)
    if not sig:
        return
    names = re.findall(r"\*(\w+)(?:,|$)", sig[1])
    if len(names) != 3 or len(set(names)) != 3:
        return
    out, a, b = names
    if "out" not in out or not all(tight(o).startswith(out + "[") for _, o in opts):
        return
    idx = r"\[(?:i\*cols|cols\*i)\+j\]|\[j\+(?:i\*cols|cols\*i)\]"
    def correct(o):
        t = re.sub(idx, "[]", tight(o))
        return t in (f"{out}[]={a}[]+{b}[]", f"{out}[]={b}[]+{a}[]")
    def spelling(v):
        token = re.search(r"\b" + re.escape(v) + r"\b", original, re.I)
        return token[0] if token else v
    dest, src1, src2 = map(spelling, names)
    proof = "行主序每行有 cols 个元素。令 k=i*cols+j，三个数组的偏移必须一致，" + f"{dest}[k]={src1}[k]+{src2}[k]。"
    return bind(opts, correct, proof, strict=True)


def warp_stats(w, h, bx, by, warp=32):
    """Count partial predicates within each physical warp, including a short final warp."""
    if min(w, h, bx, by, warp) <= 0 or bx * by > 1024:
        raise ValueError
    nx, rx = divmod(w, bx)
    ny, ry = divmod(h, by)
    total = (nx + bool(rx)) * (ny + bool(ry)) * ((bx*by + warp-1)//warp)
    mixed = 0
    for cw, cx in ((bx, nx), (rx, int(bool(rx)))):
        for ch, cy in ((by, ny), (ry, int(bool(ry)))):
            if cx * cy and (cw, ch) != (bx, by):
                for start in range(0, bx*by, warp):
                    lanes = range(start, min(start + warp, bx*by))
                    valid = sum(i % bx < cw and i // bx < ch for i in lanes)
                    mixed += cx * cy * (0 < valid < len(lanes))
    return total, mixed, (rx or bx) * (ry or by)


def grid(s, q, opts):
    if not re.search(r"warps?|wraps?|last block|线程束|最后一个块", q):
        return
    if re.search(r"warp size|threads per warp|grid.stride|多个元素|each thread (?:computes|calculates) (?:two|[2-9])", s):
        return
    length = re.search(r"vector length is (\d{1,10})", s)
    block = re.search(r"block size (?:is|of) (\d{1,4}) threads", s)
    xy = re.search(r"(\d{1,9}) pixels in the x.*?(\d{1,9}) pixels in the y", s)
    tile = re.search(r"(\d{1,4})\s*x\s*(\d{1,4}) array of threads", s)
    square = re.search(r"block size of (\d{1,4})\s*x\s*(\d{1,4}) on a (\d{1,9})\s*x\s*(\d{1,9}) matrix", s)
    code = tight(s)
    zh = re.search(r"(?:向量长度|向量大小)\s*(?:为|是|=)?\s*(\d{1,10})", s)
    zb = re.search(r"(?:每(?:个)?(?:线程)?块(?:包含|含有|含|有)?|(?:线程)?块大小(?:为|是|=)?)\s*(\d{1,4})\s*(?:个)?线程", s)
    if zh and zb and re.search(r"每(?:个)?线程.{0,10}(?:一个|1个)元素", s) and "边界" in s:
        w, h, bx, by = int(zh[1]), 1, int(zb[1]), 1
    elif length and block and "one output element" in s and "boundary" in s:
        w, h, bx, by = int(length[1]), 1, int(block[1]), 1
    elif xy and tile and "row<m" in code and "col<n" in code:
        w, h, bx, by = map(int, (*xy.groups(), *tile.groups()))
    elif square and square[3] == square[4] and "row<width" in code and "col<width" in code:
        bx, by, w, h = map(int, square.groups())
    else:
        return
    if h > 1 and ("&&" not in code or code.count("if(") != 1 or "col=blockidx.x*blockdim.x+threadidx.x" not in code):
        return
    if min(w, h, bx, by) < 1 or bx*by > 1024:
        return
    total, mixed, last = warp_stats(w, h, bx, by)
    why = f"网格 {(w+bx-1)//bx}×{(h+by-1)//by}，每块 {(bx*by+31)//32} 个 warp，共 {total} 个。"
    if "last block" in q and "divided" in q:
        return bind(opts, lambda o: o == f"{last} and {bx*by-last}",
                    why + f"右下角块有效 {last}，越界 {bx*by-last}。")
    if re.search(r"(?:warps|wraps).*?diverg|分歧.*(?:线程束|warp)|(?:线程束|warp).*分歧", q):
        return numeric(opts, mixed, why + f"按 x 最快排列，只有同一 warp 内边界判断有真有假才分歧，共 {mixed} 个。")
    if re.search(r"warps (?:will be |are )?generated|生成多少.*线程束", q):
        return numeric(opts, total, why)


def dim3(s, opts):
    shape = re.search(r"two (\d{1,6})\s*x\s*(\d{1,6}) matrices", s)
    limit = re.search(r"up to (\d{1,4}) threads per block", s)
    if not (shape and limit and shape[1] == shape[2] and "tiled matrix multiplication" in s):
        return
    side, cap = int(shape[1]), int(limit[1])
    def fits(o):
        params = re.fullmatch(r"dim3dimgrid\((\d+),(\d+),1\);dim3dimblock\((\d+),(\d+),1\)", re.sub(r"\.0+(?=[,)])", "", tight(o)))
        if params and all(len(v) <= 6 for v in params.groups()):
            x, y, a, b = map(int, params.groups())
            return a == b and a*b <= cap and x*a == y*b == side
    return bind(opts, fits, f"方形分块每线程一项，要求两维 grid×block 都为 {side}，且 block.x×block.y ≤ {cap}。")


def polynomial(expr, symbols):
    """Canonical polynomial, with bounded degree. Symbols can also be affine forms."""
    def plus(a, b, sign=1):
        out = a.copy()
        for k, v in b.items():
            out[k] = out.get(k, 0) + sign * v
        return {k: v for k, v in out.items() if v}

    def times(a, b):
        out = {}
        for i, x in a.items():
            for j, y in b.items():
                if len(i) + len(j) > 6:
                    raise ValueError
                k = "".join(sorted(i + j))
                out[k] = out.get(k, 0) + x*y
        return {k: v for k, v in out.items() if v}

    def visit(t):
        if isinstance(t, ast.Name) and t.id in symbols:
            return symbols[t.id]
        if isinstance(t, ast.Constant) and type(t.value) is int and t.value < 10000:
            return {"": Fraction(t.value)} if t.value else {}
        if isinstance(t, ast.BinOp):
            a, b = visit(t.left), visit(t.right)
            if isinstance(t.op, ast.Add):
                return plus(a, b)
            if isinstance(t.op, ast.Sub):
                return plus(a, b, -1)
            if isinstance(t.op, ast.Mult):
                return times(a, b)
            if isinstance(t.op, ast.Pow) and b == {"": 2}:
                return times(a, a)
            if isinstance(t.op, ast.Div) and list(b) == [""]:
                return times(a, {"": 1/b[""]})
        raise ValueError

    try:
        if len(expr) <= 96 and re.fullmatch("[a-z0-9+*/()^-]+", expr):
            return visit(ast.parse(expr.replace("^", "**"), mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError):
        pass
    return None


def halo(s, q, opts):
    if "halo" not in s or re.search(r"full convolution|valid convolution|stride|padding of|dilat", s):
        return
    if "1d" in s and re.search(r"array(?: n)? of size n\b", s) and re.search(r"mask(?: m)? of size m\b", s):
        dim = 1
    elif "2d" in s and "nxn" in tight(s) and "mxm" in tight(s):
        dim = 2
    else:
        return
    symbols = {"n":{"n":1}, "m":{"m":1}, "r":{"m":Fraction(1,2), "":Fraction(-1,2)}}
    def parse_poly(o):
        expanded = re.sub(r"(?<=[0-9mn])(?=[mnr])", "*", tight(o).replace("x", "*"))
        return polynomial(expanded, symbols)

    if "how many halo cells" in q or "halo 元素总数" in q:
        expr = "m-1" if dim == 1 else "(n+m-1)^2-n^2"
        reason = "含 halo 的每轴长度 n+m−1，扣除原输入区域。"
    elif "how many multiplications" in q and "halo cells are" in q:
        if "halo cells are not treated as multiplications" in q:
            expr = "n*m-r*(r+1)" if dim == 1 else "(n*m-r*(r+1))^2"
            reason = "按奇数掩码、n≥m，半径 r=(m−1)/2。跳过补零时每轴两端合计少 r(r+1) 次，二维要将两轴的有效配对数相乘。"
        elif "halo cells are treated as multiplications" in q:
            expr = "n*m" if dim == 1 else "n^2*m^2"
            reason = "每个输出均执行完整掩码的乘法，包含乘零，不能扣除边界。"
        else:
            return
    elif dim == 1 and "average" in q and "shared memory" in q and "including the halo" in q:
        def mean(o):
            parts = tight(o).split("/")
            return (len(parts) == 2 and parts[1].startswith("(") and parts[1].endswith(")")
                    and parse_poly(parts[0]) == parse_poly("n*m") and parse_poly(parts[1]) == parse_poly("n+m-1"))
        return bind(opts, mean, "长度不变时 n 个输出各读 m 次，含两端 halo 共装入 n+m−1 个位置，平均 nm/(n+m−1) 次。")
    else:
        return
    goal = parse_poly(expr)
    if goal is not None:
        return bind(opts, lambda o: parse_poly(o) == goal, reason + "结果为 " + expr + "。",
                    strict=all(parse_poly(o) is not None for _, o in opts))


def convolution(s, q, opts):
    if "convolution" not in s and "卷积" not in s:
        return
    if re.search(r"flipp|revers|翻转|stride|dilat|periodic|循环卷积|valid padding|replicat|mirror", s):
        return
    arrays = re.search(r"\bn\s*=\s*[\[{]([0-9, \-]+)[]}] .*?\bm\s*=\s*[\[{]([0-9, \-]+)[]}]", s)
    index = re.search(r"\bp\s*\[\s*(\d{1,5})\s*\]", q)
    if arrays and index and ("1d" in s or "一维" in s):
        if not all(len(v) <= 512 and re.fullmatch(r"-?\d{1,8}(?:(?: *, *| +)-?\d{1,8})*", v.strip()) for v in arrays.groups()):
            return
        data, mask = [[int(v) for v in re.split("[, ]+", a.strip())] for a in arrays.groups()]
        i = int(index[1])
        if i >= len(data) or len(mask) % 2 != 1 or len(mask) > 31:
            return
        start = i - len(mask)//2
        window = [data[j] if 0 <= j < len(data) else 0 for j in range(start, start+len(mask))]
        value = sum(a*b for a, b in zip(window, mask))
        return numeric(opts, value, f"按课程默认的同序模板，中心对齐、越界补零。P[{i}] = {window} · {mask} = {value}。")
    one = re.search(r"1d convolution mask \[([01, ]{3,62})\]", s)
    if one:
        bits = re.split("[, ]+", one[1].strip())
        if bits.count("1") == 1 and len(bits) % 2 == 1:
            offset = bits.index("1") - len(bits)//2
            label = {-1:"shift right", 0:"repeat the value", 1:"shift left"}.get(offset)
            return bind(opts, lambda o: o == label, f"同序模板仅取 N[i{offset:+d}]，输出相对于输入平移 {-offset} 格。")
    checked = halo(s, q, opts)
    if checked:
        return checked
    cube = re.search(r"mask is a cube with (\d{1,4}) elements on each side", s)
    if cube and "tiled 3d" in s and "trend" in q and "input tile width" in q and int(cube[1]) > 1:
        k = int(cube[1])
        return bind(opts, lambda o: re.fullmatch(rf"increases with the width of (?:the )?tile size with a limit of {k**3}", o),
                    f"输入边长 T，对应输出边长 T−{k-1}，平均访问 {k}³×((T−{k-1})/T)³ 次，随 T 增大趋近 {k**3}。")

def address_claims(s, q, opts):
    # Educational convention: a uniform load is broadcast, not a consecutive lane address.
    code = tight(s)
    if not ("coalesc" in q or "judging criterion" in q):
        return
    if "col=blockidx.x*blockdim.x+threadidx.x;" not in code or "row=blockidx.y*blockdim.y+threadidx.y;" not in code:
        return
    if re.search(r"column-major|transpose|stride|broadcast|列主序", q):
        return
    access = r"\b[a-z_]\w*\[\s*row\s*\*\s*\w+\s*\+\s*\w+\s*\]|\b[a-z_]\w*\[\s*\w+\s*\*\s*\w+\s*\+\s*col\s*\]"
    def agrees(o):
        seen = set()
        for clause in re.split(r"\bbut\b", o):
            clause = clause.strip()
            items = re.findall(access, clause)
            if not items or not re.search(r"\b(?:are|is)(?: (?:both|all|not|coalesced))*[.]?$", clause):
                return False
            contiguous = not re.search(r"\bnot\b", clause)
            for item in items:
                ref = tight(item)
                if ref not in code or ref in seen or ref.endswith("+col]") != contiguous:
                    return False
                seen.add(ref)
        return len(seen) >= 2
    if all("coalesced" in option for _, option in opts):
        return bind(opts, agrees, "按课堂的连续地址判据，固定行与循环下标。相邻 x 线程的 col 连续增加，末项为 +col 的地址连续，固定地址的读取是广播。")


def memory(s, q, opts, multi):
    code = tight(s)
    if ("bank conflict" in q and "__shared__float" in code and
            not re.search(r"without|instead|replace|changing|remove|already padded", q)):
        # Classic 32x32 transpose. Do not infer a conflict from a declaration alone.
        targets = []
        for name, width in re.findall(r"__shared__float(\w+)\[(\w+)\]\[\2\];", code):
            if width not in ("tile_dim", "32") or re.search(r"tile_dim\s*=?\s*(?!32\b)\d+", s):
                continue
            if name + "[threadidx.x][threadidx.y]=" in code:
                targets.append((name, width))
        if len(targets) == 1:
            name, width = targets[0]
            fix = re.search(r"remed|avoid|eliminat|padding|解决|消除", q)
            target = f"{name}[{width}][{width}+1]" if fix else name
            return bind(opts, lambda o: tight(o) == target,
                        f"按常用的 32 bank、32 列 float 方块，{name}[tx][ty] 跨行写，步长 32 个字，映射到同一 bank 的不同地址。给该数组末维加 1 后步长为 33。")
    if "row-major" in q and "coalesced" in q and not re.search(r"column-major|transpos|non-coalesced", q):
        if "which input matrix" in q and "m*n" in code and "multiplication" in q:
            if "tiled" in q and "non-tiled" not in q:
                return bind(opts, lambda o: tight(o) in ("m,n","n,m","mandn","both"),
                            "常规共享内存分块中，加载 M 和 N 的两个子块都由相邻 x 线程按行连续读取。")
            if "simple" in q or "naive" in q:
                return bind(opts, lambda o: o == "n", "朴素乘法固定 k，M[row,k] 同址广播，N[k,col] 随相邻 x 连续变化。")
        if multi and "col=blockidx.x*blockdim.x+threadidx.x;" in code:
            refs = [tight(o) for _, o in opts if o not in ("neither", "none")]
            if refs and all(t in code and re.fullmatch(r"\w+\[\w+\*\w+\+\w+\]", t) for t in refs):
                return bind(opts, lambda o: tight(o).endswith("+col]"),
                            "按连续地址判据固定循环下标，threadIdx.x 加一时 col 加一。末项为 +col 的数组连续，只有 row 和循环下标的数组为同址访问。", multi)
    if "two" in s and "vector addition" in s and ("two sections" in s or "coalesced" in s):
        if "first element" in q and "two sections" in s:
            def first(o):
                expr = re.sub(r"^(?:int)?i=", "", tight(o))
                for var, token in (("blockidx.x","b"), ("blockdim.x","d"), ("threadidx.x","t")):
                    expr = expr.replace(var, token)
                return polynomial(expr, {v:{v:1} for v in "bdt"}) == {"bd":2, "t":1}
            return bind(opts, first,
                        "每块处理两个连续段。块起点为 2×blockIdx.x×blockDim.x，第一段内的偏移是 threadIdx.x。")
        if "second element" in q and "coalesced" in s:
            j = r"i\+blockdim\.x"
            return bind(opts, lambda o: re.fullmatch(rf"if\({j}<n\)c\[{j}\]=a\[{j}\]\+b\[{j}\]", tight(o)),
                        "第一段相邻线程访问连续元素，第二段整体平移 blockDim.x。边界判断和三个数组必须都用平移后的下标。")
    if "local memory" in q and "on-chip" in s and "software programmable cache" in s and "thread-block" in s:
        target = "block" if "scope" in q else "shared memory" if re.search("resid|located", q) else None
        return bind(opts, lambda o: o == target, "按题干明确定义的片上、块内协作缓存理解，对应 CUDA shared memory，作用域是线程块。CUDA 通常所称 local memory 则是线程私有。")


def runtime(s, q, opts, multi):
    if "cudamemcpyasync" in q and "types of copies" in q and multi and "overlap" not in q:
        if all(re.fullmatch(r"from (host|device) to (host|device)", o) for _, o in opts):
            return bind(opts, lambda o: True, "cudaMemcpyAsync 支持 H→H、H→D、D→H 和 D→D。允许该方向不保证与内核实际重叠。", True)
    if "concurrent copy" in s and "copy" in q and "cudastreamcreate" in s:
        def valid(o):
            m = re.fullmatch(r"cudamemcpyasync\(\w+,\w+,\w+,cudamemcpy(?:hosttodevice|devicetohost),(\w+)\)", tight(o))
            return m and f"cudastreamcreate(&{m[1]})" in tight(s) and f",{m[1]}>>>" not in tight(s)
        return bind(opts, valid, "带 stream 参数的异步拷贝用 cudaMemcpyAsync，独立计算放另一条流。重叠还取决于锁页内存和设备能力。")
    if re.search("allocat", q) and ("pinned memory" in q or "host-side global memory" in q):
        size = re.search(r"(\d+) bytes of pinned memory for (\w+)", q)
        count = re.search(r"array of (\w+) (integer|float|double) elements", q)
        if not size and not count:
            return
        dtype = {"integer":"int", "float":"float", "double":"double"}
        need = size[1] if size else f"{count[1]}*sizeof({dtype[count[2]]})"
        def valid(o):
            m = re.fullmatch(r"(cudahostalloc|cudamallochost)\((?:\(void\*\*\))?&(\w+),([^,]+)(?:,(\w+))?\)", tight(o))
            if not m or (size and m[2] != size[2]) or m[3] != need:
                return False
            return m[4] in ("0","cudahostallocdefault","cudahostallocmapped","cudahostallocportable","cudahostallocwritecombined") if m[1] == "cudahostalloc" else m[4] is None
        return bind(opts, valid, f"主机锁页分配传入指针的地址 &ptr，字节数为 {need}。cudaMallocHost 接收两参，cudaHostAlloc 还要第三参 flags。映射访问另需平台支持。")
    if "directly access host memory" in q and "management" in q:
        return bind(opts, lambda o: o in ("zero-copy memory", "zero-copy", "mapped host memory"),
                    "GPU 直接访问映射的锁页主机内存对应 zero-copy。统一内存还可能发生页迁移。")
    if "#pragma acc parallel" in s and "how many times" in q:
        m = re.search(r"#pragmaaccparallelnum_gangs\((\d{1,6})\)\{(\w+)\(\);#pragmaaccloopgangfor\(inti=0;i<(\w+);i\+\+\)\{(\w+)\(i\);\}\}", tight(s))
        if m:
            g, first, n, second = m.groups()
            return bind(opts, lambda o: tight(o) == f"{first}(){g}times,{second}(){n}times",
                        f"按题设启动 {g} 个 gang，循环外的 {first} 每 gang 一次，gang 循环把 {n} 次迭代分配给各 gang，{second} 总计 {n} 次。")


def simt_paths(s, q, opts):
    """Interpret a small, structured if/else subset. Lanes are numbered from zero."""
    import operator
    cmp = {"<":operator.lt, "<=":operator.le, "==":operator.eq,
           ">":operator.gt, ">=":operator.ge, "!=":operator.ne}
    width = (re.search(r"warp(?: size| 大小)?.{0,36}?(?:increases to|增至|变为|改为|扩大到)\s*(\d{1,2})(?!\d)", q)
             or re.search(r"warp\s*(?:size|大小)\s*(?:of|is|=|为|是|:)\s*(\d{1,2})\b", s))

    # Keep PC labels independent of whether the opening brace precedes the comment.
    s = re.sub(r"//\s*(?:程序计数器\s*)?(?:pc\s*[:=]?\s*)?([a-z])\b", r"// pc = \1", s)
    s = re.sub(r"(\)|\belse)\s*\{\s*(// pc = \w+)", r"\1 \2 {", s)
    var = re.search(r"int\s+(\w+)\s*=\s*threadidx\.x\s*;", s)
    if not var or not width or not 0 < int(width[1]) <= 64 or "blockidx" in s:
        return
    if re.search(r"partial warp|last warp|second warp|inactive|else\s+if|warp\s+[1-9]", s):
        return
    constants = dict(re.findall(r"int\s+(\w+)\s*=\s*(\d{1,6})\s*;", s))
    for name in constants:
        override = re.search(rf"(?<![a-z0-9_]){re.escape(name)}\s*=\s*(\d{{1,6}})\b", q)
        if override:
            constants[name] = override[1]
    conditional = rf"\bif\s*\(\s*{var[1]}\s*(?:%\s*(?P<mod>\d{{1,6}})\s*)?(?P<op><=|>=|==|!=|<|>)\s*(?P<limit>\w+)\s*\)"
    label = r"//\s*pc\s*=\s*(?P<pc>\w+)"
    event = re.compile(conditional + r"|\belse(?=\s*(?://\s*pc\s*=\s*\w+\s*)?\{)|" + label + r"|[{}]")
    code = s[var.end():]
    # A stem may quote one of the guards. Do not parse that quote as another branch.
    stop = re.search(r"__syncthreads\s*\(\s*\)\s*;\s*(?:// pc = \w+\s*)?\}", code)
    if stop:
        code = code[:stop.end()]
    if re.search(r"instruction \w+ \(the (?:if|else) block\)", q):
        return
    if re.search(rf"\b{var[1]}\s*(?:\+\+|--|[-+*/%]?=(?!=))", code):
        return
    tokens = list(event.finditer(code))
    branches = len(re.findall(r"\bif\s*\(", code))
    if not branches or sum(bool(m["op"]) for m in tokens) != branches:
        return
    live = set(range(int(width[1])))
    masks, stack, joins = {}, [], set()
    awaiting = closed = None
    split = 0
    levels, join_of = {}, {}
    for m in tokens:
        if m["op"]:
            if awaiting is not None:
                return
            limit = constants.get(m["limit"], m["limit"])
            if not re.fullmatch(r"\d{1,6}", limit):
                return
            modulus = int(m["mod"] or width[1])
            if not modulus:
                return
            yes = {lane for lane in live if cmp[m["op"]](lane % modulus, int(limit))}
            no = live - yes
            split += int(bool(yes and no))
            awaiting = (live, yes, no)
            closed = None
        elif m[0] == "else":
            if closed is None:
                return
            live = closed[2]
            awaiting = (closed[0], live, None)
            closed = None
        elif m[0] == "{":
            if awaiting is None:
                return
            stack.append(awaiting)
            live = awaiting[1]
            awaiting = closed = None
        elif m[0] == "}":
            if not stack:
                break
            closed = stack.pop()
            live = closed[0]
        elif m["pc"]:
            pc = m["pc"]
            if pc in masks:
                return
            masks[pc] = live
            if awaiting is not None:
                levels.setdefault(len(stack), []).append(pc)
            if closed and closed[2] is None:
                joins.add(pc)
                for branch in levels.pop(len(stack), []):
                    join_of[branch] = pc
    if stack or awaiting is not None:
        return
    if re.search(r"how many (?:instructions|branches).*divergence|分支发散.*(?:多少|数量|几条)", q):
        return numeric(opts, split, f"逐层在当前活跃线程中计算谓词。真假两侧都有线程的分支指令共 {split} 条。")
    if re.search(r"收敛点|汇合点|post[- ]dominator", q) and len(joins) == branches:
        proof = "各对分支的首次汇合位置为 " + "，".join(f"{k.upper()}→{v.upper()}" for k,v in join_of.items()) + "。"
        if all(re.fullmatch(r"pc\s*=\s*\w+\s*是.{0,12}(?:收敛点|汇合点)", o) for _,o in opts):
            unique = list(dict.fromkeys(join_of.values()))
            if len(unique) == 3 and any(re.search("最内层|中间层|全局|最外层", o) for _, o in opts):
                def agrees(o):
                    part = re.fullmatch(r"pc\s*=\s*(\w+)\s*是(最内层|中间层|全局|最外层)的?(?:收敛点|汇合点)", o)
                    if part:
                        return part[1] == unique[{"最内层":0,"中间层":1,"全局":2,"最外层":2}[part[2]]]
                if all(agrees(o) is not None for _,o in opts):
                    return bind(opts, agrees, proof, multi=True)
        named = re.findall(r"(?:pc\s*=?\s*|instruction\s+|和\s*)([a-z])\b", q)
        if named and all(i in join_of for i in named):
            targets = {join_of[i] for i in named}
            if len(targets) == 1:
                return bind(opts, lambda o: re.sub(r"^pc\s*=?\s*", "", o) in targets, proof)
    mask = (re.search(r"active mask for instruction (\w+)", q)
            or re.search(r"pc\s*=?\s*([a-z])(?=时|处|的|\s|[,?])", q))
    if mask and mask[1] in masks:
        active = masks[mask[1]]
        if "threadidx.x" in q and "活跃" in q and "掩码" not in q:
            if len(active)==1:
                return numeric(opts, next(iter(active)), f"逐层过滤分支后，{mask[1].upper()} 处仅有线程 {next(iter(active))} 活跃。")
            return
        if not re.search(r"active mask|掩码|mask", q):
            return
        indices = list(range(int(width[1])))
        if re.search(r"(?:lane|thread)\s*0 (?:on the |is )?right|最低位", s):
            indices.reverse()
        bits = "".join("1" if i in active else "0" for i in indices)
        order = "右" if indices[0] else "左"
        return bind(opts, lambda o: tight(o) == bits,
                    f"分支判定指令用进入该分支前的掩码。{mask[1].upper()} 处活跃线程为 {sorted(active)}。线程 0 在{order}，掩码 {bits}。")
    if "reconvergence pc" in q and len(joins) == branches and joins <= {o for _, o in opts}:
        return bind(opts, lambda o: o in joins, "每个 if/else 取两路径重新合并的共同后继，得到 " +
                    "、".join(t.upper() for t in sorted(joins)), multi=True)


def execution(s, q, opts, multi):
    if "occupancy" in q and multi and re.search(r"(?:highest|maximum|limits?|decided by|决定|限制)", q):
        resource = r"(?:the )?(?:(?:maximum|total) (?:amount|number) of |amount of )?(?:share(?:d)? memory|registers|blocks|threads|warps) per (?:sm|simt core|multiprocessor)"
        if all(re.fullmatch(resource, o) for _, o in opts):
            return bind(opts, lambda o: True,
                        "每 SM 取线程束、线程、块、寄存器、共享内存所允许的最小驻留块数。寄存器或共享内存不足和线程或块数达上限，均能使新增块无法驻留。", True)
    threads = re.search(r"each thread needs (\d{1,6}) (\d{1,4})-byte data in shared memory", s)
    single = re.search(r"each thread needs (\d{1,4})-byte data in registers and shared memory respectively", s)
    extra = re.search(r"each block needs (\d{1,6}) (\d{1,4})- *byte elements in shared memory", s)
    capacity = re.search(r"(\d{1,6}) *kb share(?:d)? memory per simt core", s)
    cap = re.search(r"maximum number of threads is (\d{1,6})", s)
    if ((threads or single) and extra and capacity and cap and multi and "possible block sizes" in q
            and "memory" in q and all(re.fullmatch(r"\d{1,5}", o) for _, o in opts)
            and not re.search(r"registers per thread|threads per block is|at least \d+ blocks", s)):
        unit = int(threads[1])*int(threads[2]) if threads else int(single[1])
        fixed = int(extra[1])*int(extra[2])
        if not unit:
            return
        reg_cap = re.search(r"total number of (\d{1,4})-byte registers is (\d{1,10})", s)
        reg_limit = (int(reg_cap[1])*int(reg_cap[2]))//unit if single and reg_cap else 1024
        limit = int(capacity[1])*1024
        return bind(opts, lambda o: 0 < int(o) <= min(1024,reg_limit,int(cap[1])) and unit*int(o)+fixed <= limit,
                    f"仅按题给线程与共享内存约束检查单块可行性，{unit}×T+{fixed} ≤ {limit} 字节。每核最大块数是上限，无需每个候选都同时驻留到上限。", True)
    if "simd" in s and "each thread executes a single iteration" in s:
        lanes = re.search(r"a warp .*?consists of (\d{1,4}) threads", s)
        loop = re.search(r"for\(i=0;i<(\d{1,10});i\+\+\)", tight(s))
        if lanes and loop and int(lanes[1]) > 0 and int(loop[1]) > 0:
            n, w = int(loop[1]), int(lanes[1])
            warps = (n+w-1)//w
            proof = f"按题设每次迭代对应一个线程，{n} = {n//w}×{w} + {n%w}，共 {warps} 个 warp。"
            if "how many active threads" in q:
                return numeric(opts, n, proof)
            if "how many warps" in q and "launched" in q:
                return numeric(opts, warps, proof)
            # One unconditional arithmetic instruction, two dependent conditionals,
            # and three gated assignments. Require separate independent sign inputs.
            shape = (r"\{(\w+)\[i\]=(\w+)\[i\]\*(\w+)\[i\];if\(\1\[i\]<0\)\{"
                     r"\3\[i\]=\1\[i\]\*\2\[i\];if\(\3\[i\]<0\)\{"
                     r"\1\[i\]=\1\[i\][+-]\d+;\}\1\[i\]=\1\[i\][+-]\d+;\}\}")
            body = re.search(shape, tight(s))
            if ("minimum" in q and "6 instructions" in s and body and len(set(body.groups())) == 3):
                return numeric(opts, Fraction(2*n + 4*warps, 6*w*warps),
                               proof+"每个有效线程都执行前两条。每个 warp 至少让一个线程走到最深分支，即可发射其余四条且只占一个 lane。")
    if ("simt stack" in s or ("warp" in s and "threadidx.x" in s and "//" in s)) and "if" in s and not re.search(r"\b(?:return|break|continue|goto)\b|\b(?:switch|for|while)\s*\(", s):
        return simt_paths(s, q, opts)


# Role mapping, not equivalence of physical implementations.
ROLES = {
    "computeunit": {"sm", "streamingmultiprocessor", "multiprocessor"},
    "ndrange": {"grid"}, "workitem": {"thread"}, "workgroup": {"threadblock", "block"},
    "clcreatebuffer": {"cudamalloc"}, "clreleasememobject": {"cudafree"},
    "clenqueuereadbuffer": {"cudamemcpy", "cudamemcpyasync"},
    "clenqueuewritebuffer": {"cudamemcpy", "cudamemcpyasync"},
    "clenqueuefillbuffer": {"cudamemset"},
}
for d, axis in enumerate("xyz"):
    for fn, var in (("local_id", "threadidx"), ("local_size", "blockdim"), ("group_id", "blockidx"),
                    ("num_groups", "griddim")):
        ROLES[f"get_{fn}({d})"] = {var+"."+axis}
    ROLES[f"get_global_size({d})"] = {f"griddim.{axis}*blockdim.{axis}", f"blockdim.{axis}*griddim.{axis}"}


def compare_cl(q, opts, negative, multi):
    if not ("opencl" in q and "cuda" in q and "compar" in q):
        return
    known = set().union(*ROLES.values()) | {"streamingprocessor", "cudacore", "sp"}
    hits, facts = [], []
    for key, option in opts:
        pair = re.fullmatch(r"(?:an? )?(.+?) in opencl is like (?:an? )?(.+?) in cuda\.?", option)
        if not pair:
            return
        lhs, rhs = [re.sub(r"\(\.*\)$", "", tight(t).replace("-", "")) for t in pair.groups()]
        if lhs not in ROLES or rhs not in known:
            return
        ok = rhs in ROLES[lhs]
        if ok != negative:
            hits.append(key)
        facts.append(f"{key} 项，{pair[1]} 对应 {sorted(ROLES[lhs], key=lambda t:(len(t), t))[0]}，类比{'成立' if ok else '不成立'}。")
    if len(hits) == 1 or (hits and multi):
        return "\n".join(facts), "".join(hits)


def separate_material(stem):
    """Also accept material pasted above a labelled question in the same box."""
    if "\n" in stem and len(stem) <= 20000:
        lines = stem.strip().splitlines()
        markers = [i for i, line in enumerate(lines) if re.match(
            r"^\s*(?:[（(](?:单选|多选|单项选择|多项选择)[)）]|(?:问题|提问|question)\s*[:：])", line, re.I)]
        if len(markers) == 1 and markers[0] > 0:
            block = "\n".join(lines[:markers[0]])
            ask = "\n".join(lines[markers[0]:])
            if (len(block) >= 16 and len(ask.strip()) > 5 and
                    not re.search(r"[?？]|(?:^|\n)\s*(?:[A-H][.、]|\([A-H]\))\s", block)):
                return block, ask
    return "", stem


def solve(parsed, shared=""):
    if not parsed or not parsed.get("options"):
        return
    stem = parsed["stem"]
    if not shared:
        shared, stem = separate_material(stem)
    q = norm(stem)
    s = norm((shared or "") + "\n" + stem)
    opts = [(o["letter"], norm(o["text"])) for o in parsed["options"]]
    multi = parsed["multiple"]
    if any(len(o) > 1024 for _, o in opts) or len(s) > 20000:
        return
    result = compare_cl(q, opts, parsed["selectFalse"], multi)
    focus = re.split(r"[,?。.]\s+", q.rstrip("?"))[-1]
    if not result and not parsed["selectFalse"] and not re.search(r"\b(?:except|excluding|not)\b|不考虑|错误的是", focus):
        if not multi:
            result = matrix(s, opts, (shared or "") + stem) or grid(s, q, opts) or dim3(s, opts) or convolution(s, q, opts) or address_claims(s, q, opts)
        result = result or memory(s, q, opts, multi) or runtime(s, q, opts, multi) or execution(s, q, opts, multi)
    if result is None:
        from course_reasoning import reason
        result = reason(s, q, opts, multi, parsed["selectFalse"])
    if result:
        proof, pick = result
        return dict(mode="课程验算 · 按题面计算与核对", pick=pick, answer="【课程验算】\n" + proof + "\n最终答案 " + (pick or "待核对"))
