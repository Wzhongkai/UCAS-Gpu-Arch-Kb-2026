"""Small interpreters for explicitly specified GPU exercises.

Keep extraction separate from calculating and binding. Unknown units, ambiguous
conditions or incomplete option vocabularies fall back to the existing RAG path.
"""
import re
from fractions import Fraction

from course_checks import bind, number, numeric, tight, warp_stats


def unique(pattern, text):
    values = {int(m[1]) for m in re.finditer(pattern, text)}
    return values.pop() if len(values) == 1 else None


def image_grid(s, q, opts):
    if "threadidx.x" not in s or "threadidx.y" not in s or "blockidx.z" in s:
        return
    if re.search(r"grid.stride|每线程处理多个|多像素|第二个元素|转置|transpose", s):
        return
    code = tight(s)
    if not re.search(r"if\(\(*row<m\)*&&\(*col<n\)+\{",code) or code.count("if(")!=1:
        return
    if not all(x in code for x in ("blockidx.x*blockdim.x+threadidx.x", "blockidx.y*blockdim.y+threadidx.y",
                                   "row<m", "col<n")):
        return
    h = unique(r"\bm\s*=\s*(\d{1,8})\b", s)
    w = unique(r"\bn\s*=\s*(\d{1,8})\b", s)
    block = re.search(r"(\d{1,4})\s*x\s*(\d{1,4})\s*(?:的)?(?:二维)?(?:线程块|array of threads|thread block)", s)
    warp = unique(r"warp\s*(?:有|包含|大小为|size\s*(?:of|is|=))\s*(\d{1,3})", s)
    if not block:
        block = re.search(r"(?:线程块(?:尺寸|大小)?|blockdim)\s*(?:为|是|=)\s*(\d{1,4})\s*x\s*(\d{1,4})", s)
    if not warp:
        warp = unique(r"每(?:个)?(?:warp|线程束)\s*(?:包含|为|有)\s*(\d{1,3})", tight(s))
    if not (h and w and block and warp and warp <= 128):
        return
    bx, by = map(int, block.groups())
    size = bx * by
    if not 1 <= size <= 1024:
        return
    nx, ny = (w+bx-1)//bx, (h+by-1)//by
    count = nx * ny
    proof = f"宽 {w} 高 {h}，按 x、y 分别向上取整，网格 {nx}×{ny}，共 {count} 块。"
    x = unique(r"blockidx\.x\s*=\s*(\d{1,8})", q)
    y = unique(r"blockidx\.y\s*=\s*(\d{1,8})", q)
    if x is not None and y is not None and "线程" in q:
        if not (x < nx and y < ny):
            return
        cols, rows = min(w-x*bx, bx), min(h-y*by, by)
        active = rows * cols
        idle = bool(re.search(r"无效|不处理|越界", q))
        if not idle and "有效" not in q:
            return
        return numeric(opts, size-active if idle else active,
                       proof+f"该块覆盖 {rows} 行、{cols} 列，有效 {active}，无效 {size-active}。")
    if "blockidx." in q or "每块" in q:
        return
    if re.search(r"simd\s*(?:利用率|utilization)", q) and "线程数" in q:
        ratio = Fraction(w*h, count*size)
        return bind(opts, lambda o: o.endswith("%") and number(o[:-1]) == int(ratio*100+Fraction(1,2)),
                    proof+f"每块 {size} 线程，利用率 {w*h}/{count*size} ≈ {float(ratio):.2%}。")
    if re.search(r"warp|线程束", q) and not re.search(r"有效|活跃|空闲", q):
        total, mixed, _ = warp_stats(w, h, bx, by, warp)
        ans = total
        if re.search("发散|分歧|diverge", q):
            ans = total-mixed if re.search(r"未|不发生|non.diverg", q) else mixed
        return numeric(opts, ans, proof+f"每块 {(size+warp-1)//warp} 个 warp，一共 {total} 个，其中 {mixed} 个真假混合。")
    if re.search(r"线程块(?:的)?(?:数量|总数|个数)|多少个?线程块", q):
        return numeric(opts, count, proof)


def residency(s, q, opts, multi):
    # Count explicitly sized words, never treat the SM limits as required usage.
    if not re.search(r"每个?\s*sm", s):
        return
    cap = unique(r"(\d{1,8})\s*个\s*4\s*字节(?:基本存储)?单元", s)
    per = unique(r"每个?线程(?:需要|使用|占用)\s*(\d{1,5})\s*个(?:共享内存基本单元|4\s*字节的?共享内存(?:空间|单元))", s)
    fixed = unique(r"每(?:个?线程)?块(?:另外|额外)?需要(?:额外的?)?\s*(\d{1,6})\s*个基本(?:存储)?单元", s)
    max_blocks = unique(r"最多驻留\s*(\d{1,5})\s*个线程块", s)
    max_threads = unique(r"(?:及|最多驻留|最多)\s*(\d{1,7})\s*个线程(?!块)", s)
    regs = unique(r"(\d{1,9})\s*个\s*4\s*字节寄存器", s)
    kb = unique(r"(\d{1,7})\s*(?:kb|kib)\s*共享内存",s)
    if kb and cap and kb*1024 != cap*4:
        return
    if not all((cap, per, max_threads, max_blocks, regs)) or fixed is None or fixed >= cap:
        return
    if re.search(r"每线程(?:使用|需要)\s*\d+\s*个寄存器", s):
        return
    limit = min((cap-fixed)//per, max_threads, 1024)
    proof = f"用 4 字节单元计，线程数 T 必须满足 {per}×T+{fixed} ≤ {cap}，单块最多 {limit} 线程。"
    if re.search(r"线程块大小|线程块的大小", q) and "单元" not in q:
        if not all(re.fullmatch(r"\d{1,6}", o) for _,o in opts):
            return
        return bind(opts, lambda o: 0 < int(o) <= limit, proof, multi)
    threads = unique(r"(?:块大小|每块线程数|每块线程数量)\s*(?:为|=|是)\s*(\d{1,5})", s)
    if threads is None:
        choices = re.search(r"候选\s*(\d{1,5}(?:\s*[,、]\s*\d{1,5})+)", s)
        feasible = {int(v) for v in re.findall(r"\d+", choices[1]) if 0 < int(v) <= limit} if choices else set()
        if len(feasible)!=1:
            return
        threads = feasible.pop()
    if not threads or threads > limit:
        return
    used = threads*per+fixed
    blocks = min(cap//used, max_threads//threads, max_blocks)
    proof += f"选定 {threads} 线程后每块需要 {used} 个单元。"
    if "每个线程" in q and "寄存器" in q and "可能" in q and multi:
        if not all(re.fullmatch(r"\d{1,6}", o) for _,o in opts):
            return
        bound = regs//threads
        return bind(opts, lambda o: 0 < int(o) <= bound, proof+f"按题面寄存器总量，单块驻留时每线程至多 {regs}//{threads}={bound} 个。", True)
    if "共享内存" in q and "单元" in q and "单块" in q:
        return numeric(opts, used, proof)
    proof += f"驻留块数取 min({cap}//{used}, {max_threads}//{threads}, {max_blocks})={blocks}。"
    if re.search("驻留多少个?线程块|驻留块数|可能的线程块数量", q):
        return numeric(opts, blocks, proof)
    if "占用率" in q and threads % 32 == max_threads % 32 == 0:
        pct = 100*Fraction(threads*blocks, max_threads)
        return bind(opts, lambda o: o==f"{float(pct):g}%", proof+f"占用率 {blocks}×{threads}/{max_threads}={float(pct):g}%。",
                    strict=all(re.fullmatch(r"\d+(\.\d+)?%",o) for _,o in opts))


def convolution_1d(s, q, opts):
    if "卷积" not in s or re.search(r"步长[为= ]+[2-9]|膨胀|扩张|二维|跳过|不计|不含|不执行", s):
        return
    def vector(name):
        m = re.search(rf"\b{name}\s*=\s*\{{\s*(-?\d{{1,6}}(?:\s*[,、]\s*-?\d{{1,6}}){{0,255}})\s*\}}", s)
        if m:
            return [int(i) for i in re.split("[,、]", m[1])]
    data, mask = vector("n"), vector("m")
    if not data or not mask or len(mask)%2==0 or len(mask)>len(data):
        return
    n,m = len(data),len(mask)
    valid = n-m+1
    proof = f"信号长 {n}，掩码长 {m}。"
    if "连续" in q and "相同" in q and "有效" in q and "完全" in q and "同尺寸" in q:
        return numeric(opts, valid, proof+f"三种模式均包含完全重叠的 {valid} 个输出。")
    modes = {"有效":(valid,0), "同尺寸":(n,m//2), "完全":(n+m-1,m-1)}
    matches = [mode for mode in modes if mode in q]
    if len(matches)!=1:
        return
    length,pad = modes[matches[0]]
    proof += f"两端各补 {pad} 个，输出长 {length}。"
    if re.search("halo|填充多少|填充.*数量",q) and re.search("单元|格|填充量",q):
        return numeric(opts, pad if re.search(r"每侧|单侧|一侧",q) else 2*pad, proof)
    if re.search(r"尺寸是多少|长度是多少|的尺寸为",q):
        return numeric(opts,length,proof)
    if ("乘法" in q and "次数" in q) or "多少次乘法" in q:
        return numeric(opts, length*m,proof+f"计入补零乘法，{length}×{m}={length*m} 次。")
    index = unique(r"p\[(\d+)\]",q)
    if index is not None and index < length and "不翻转" in s and not re.search(r"反转|逆序|改为",q):
        start=index-pad
        pairs=[(data[start+i],v) for i,v in enumerate(mask) if 0<=start+i<n]
        result=sum(a*b for a,b in pairs)
        return numeric(opts, result, proof+" + ".join(f"{a}×{b}" for a,b in pairs)+f" = {result}。")


def triton(s, q, opts):
    if not re.search(r"\btriton\b|\btl\.", s):
        return
    if re.search("改为|禁用|多行|multiple rows|without",q):
        return
    if "softmax" in s and re.search(r"block_size|next_power_of_2",q):
        cols = unique(r"n_cols\s*(?:=|is)\s*(?:n_elements\s*=\s*)?(\d{1,9})", q)
        if cols and "next_power_of_2" in s and not re.search("smaller|larger|最多|小于",q):
            size = 1 << (cols-1).bit_length()
            return numeric(opts,size,f"一块覆盖一整行，{cols} 向上取 2 的幂为 {size}，多余的列用 mask 屏蔽。")
    if "output" in q and "how many times" in q and "tl.arange" in s and "thread" in q:
        size = unique(r"block_size\s*=\s*(\d{1,7})", q)
        warps = unique(r"num_warps\s*=\s*(\d{1,3})", s)
        if warps is None and "default" in q and "num_warps" in q and "num_warps =" not in s:
            warps = 4
        if size and warps and "v100" in s and size%(32*warps)==0:
            return numeric(opts,size//(32*warps),f"每个 program 有 {warps} 个 warp，共 {warps*32} 个线程，完整块平均每线程处理 {size}//{32*warps} 个元素。")
    if "softmax" not in s or not re.search("maximum number of blocks|最多能驻留|最大.*块数", q):
        return
    nwarps = unique(r"num_warps\s*(?:is set as|is|=)\s*(\d{1,3})",q)
    width = unique(r"(\d{1,3}) threads/warp",s)
    wmax = unique(r"(\d{1,4}) warps/sm",s)
    bmax = unique(r"(\d{1,4}) blocks/sm",s)
    if not all((nwarps, width, wmax, bmax)) or nwarps > wmax:
        return
    count = min(bmax, wmax//nwarps)
    proof = f"按 warp 和块数限制，每 SM 最多 min({bmax}, {wmax}//{nwarps})={count} 块。"
    if "maxnreg" in q:
        reg = unique(r"maxnreg[^0-9]{0,110}(\d{1,4})\b", q)
        total = unique(r"(\d{1,8}) 个 32 位寄存器/sm", s)
        if not reg or not total or reg > 255:
            return
        count=min(count,total//(reg*width*nwarps))
        proof+=f"按每线程 {reg} 个寄存器计，另受 {total}//({reg}×{width}×{nwarps}) 约束，上限 {count} 块。"
    elif re.search(r"register|shared memory|寄存器|共享内存",q):
        return
    return numeric(opts,count,proof)



def concepts(s, q, opts, multi):
    """Require every option to have a known meaning before making a multi-pick."""
    def classify(positive, negative, proof):
        def verdict(o):
            t = tight(o).rstrip("。.")
            yes = re.fullmatch(positive, t)
            no = re.fullmatch(negative, t)
            if bool(yes) != bool(no):
                return bool(yes)
        if all(verdict(o) is not None for _,o in opts):
            return bind(opts, verdict, proof, multi)

    if "operand collector" in q and "component" in q:
        return classify(r"arbit(?:er|rator)s?|register(?:file)?banks?|crossbars?|collectorunits?",
                        r"warpschedulers?|(?:l1|l2|data|instruction)cache|dram|tensorcores?|alus?|sm",
                        "收集源操作数时，仲裁器协调寄存器分体读取，交叉开关把数据交给收集单元。")
    if re.search(r"tile\s*级|tile.level", q) and re.search("编程语言|programming languages",q):
        return classify(r"cutile|triton|tilelang",r"python|java|c\+\+|c|fortran",
                        "cuTile、Triton 和 TileLang 直接提供 tile 或 block 级抽象。通用宿主语言本身不提供这一抽象。")
    if re.search("programming methods|编程方法", q) and "gpu" in s and "kernel" in s and not re.search("only|仅|层次|high.level|low.level",q):
        return classify(r"ptx|cuda(?:c\+\+)?|sass|triton|opencl|tilelang|hip",
                        r"cublas|cudnn|nvdisasm|cuobjdump|nsight(?:compute)?|nvprof|html|sql",
                        "可通过 CUDA 等语言、Triton 等 DSL、PTX 中间表示或 SASS 机器指令层次实现 GPU 内核。")
    if re.search(r"tensor\s*core",q) and re.search(r"cuda\s*库|libraries",q) and not re.search("仅|只|原生|直接|only|特定",q):
        return classify(r"(?:cublas(?:lt)?|cudnn|cutlass|cusparse(?:lt)?|tensorrt)(?:(?:或|/|or)(?:cublas(?:lt)?|cusparse(?:lt)?))?",
                        r"nvcc|nvprof|nvlink|nsight|cuobjdump|cudart|ptxas|nvdisasm",
                        "矩阵乘、卷积、稀疏运算及推理库可以在硬件、形状和数据类型允许时调用 Tensor Core。编译和检查工具不属于这些算子库。")
    if re.search(r"锁页内存|page.locked|pinned memory",q) and re.search(r"目的|用途|作用",q):
        return classify(r"(?:从)?(?:设备端?|gpu)直接访问(?:主机端?|cpu)(?:的)?内存|(?:实现|允许|支持)?(?:主机端?和设备端?数据的?)?零(?:中间)?拷贝(?:\(zero-copy\))?|(?:支持|实现)?异步(?:传输|拷贝)",
                        r"(?:从)?(?:主机端?|cpu)直接访问(?:设备端?|gpu)(?:的)?内存|以上都不是|增加显存容量",
                        "锁页主机内存支持异步 DMA，配合映射可由设备直接访问主机数据，实现零拷贝。它不授权 CPU 直接解引用设备显存。")
    if "寄存器" in q and re.search("优化寄存器|寄存器.*优化",q):
        return classify(r"(?:减少|降低)(?:线程块|每线程|每块)(?:使用的)?寄存器(?:总量|数量|用量)|(?:避免|防止|减少)(?:线程的?)?寄存器溢出|复用(?:线程的?)?寄存器|缩短变量生命周期",
                        r"线程块(?:使用的)?寄存器总量不超过gpu(?:的)?寄存器总量(?:限制)?|增加寄存器溢出|强制所有变量溢出",
                        "复用寄存器、缩短变量生命周期可以降低寄存器压力。受限资源按 SM 或块核算，不能把整张卡的寄存器总数当作单块预算。")
    if re.search(r"cuda\s*编程优化的?(?:方法|手段|方式)",q):
        return classify(r"(?:计算(?:kernel|核函数)|访存|内存访问|gpu硬件组成部分的?|原子操作(?:相关)?的?|编译选项)优化|优化(?:计算核函数|访存|寄存器使用|编译选项)(?:,并有效利用cuda性能分析工具)?|减少(?:主机和设备间的数据传输|分支发散)|合并访存|使用性能分析工具",
                        r"禁用所有缓存|增加分支发散|频繁分配和释放显存|增加不必要的同步",
                        "计算核、数据访问、硬件资源利用、原子争用以及编译和性能分析都是可独立优化的方面。")
    if "t.alloc_" in s and re.search("存储|存放|位于", q) and "内存" in q and not re.search("溢出|spill",q):
        name = re.search(r"(?:变量\s*)?\b([a-z_]\w*?)\s*(?:存储|存放|位于)",q)
        if name:
            alloc = set(re.findall(r"\b"+re.escape(name[1])+r"\s*=\s*t\.alloc_(fragment|shared)\(",s))
            if len(alloc)==1:
                target={"fragment":"寄存器", "shared":"共享内存"}[next(iter(alloc))]
                return bind(opts,lambda o:o==target, f"根据 {name[1]} 的分配表达式判断，fragment 用于寄存器片段，shared 表示共享内存。本变量对应{target}。")


def interval_check(s, q, opts, multi):
    """Compare explicit, unqualified event dates only against a known interval."""
    if not re.search(r"哪些事件|哪些日期|哪一天|哪些天|哪些时间|发生在|落在|处于|位于|属于.{0,8}期间", q):
        return
    if re.search(r"未|除外|之前|之后|早于|晚于|不含|不在|不属于|以外|最近|最早|最晚|截至今日|到今天|工作日|周末|星期|同时|且|假设|若|另定", s):
        return
    from datetime import date
    from course_notes import interval
    bounds = interval(s, date.today())
    if not bounds:
        return
    label, start, end = bounds
    values = {}
    for key, opt in opts:
        m = re.fullmatch(r"(?:[\w]{1,12}在)?(20\d\d)(?:年|[-./])(\d\d?)(?:月|[-./])(\d\d?)日?"
                         r"(?:发布|上市|挂牌|举行|发生|开幕|上线)?[。.]?", opt)
        if not m:
            return
        try:
            values[opt] = date(*map(int, m.groups()))
        except ValueError:
            return
    proof = f"按{label}，从 {start} 到 {end}，含首尾两日。"
    for key, opt in opts:
        day = values[opt]
        position = "早于起点" if day < start else "晚于终点" if day > end else "在范围内"
        proof += f"{key} 项 {day} {position}。"
    return bind(opts, lambda opt: start <= values[opt] <= end, proof, multi)


def reason(s, q, opts, multi, negative):
    # This check covers the argument-passing misconception, not arbitrary
    # OpenCL true/false questions, where several statements may be false.
    if negative and not multi and "opencl" in q and "statement" in q:
        matches = [k for k,o in opts if re.search(r"(?:input arguments|kernel arguments).*must be passed.*(?:cl|dl)enqueu(?:e)?(?:ndrange)?kernel",o)]
        if len(matches)==1 and all(k in matches or re.search(r"clcreatebuff|clbuildprogram|__kernel",o)
                                   and not re.search(r"\b(?:never|not|only|no)\b",o) for k,o in opts):
            return "用 clSetKernelArg 绑定参数，入队函数负责配置并提交执行。缓冲区属于 context，物理分配可延后。",matches[0]
    if negative or re.search(r"\b(?:except|excluding|incorrect|not|false)\b|不正确|不应|不支持|错误的|不包括|不能|不属于",q):
        return
    if re.search("学期|课程期间|上课期间|本课期间|这门课期间", q):
        result = interval_check(s, q, opts, multi)
        if result:
            return result
    if multi or "驻留" in q or "单元" in q or "占用率" in q or "线程块大小" in q:
        result = residency(s,q,opts,multi)
        if result:
            return result
    if not multi:
        result = image_grid(s,q,opts) or convolution_1d(s,q,opts) or triton(s,q,opts)
        if result:
            return result
    return concepts(s,q,opts,multi)
