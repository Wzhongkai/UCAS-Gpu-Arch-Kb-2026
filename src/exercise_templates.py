"""Small, inspectable GPU method cards. Match code or the stem, never options or keys."""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import exercise_tools
from course_checks import separate_material

BOOKS = Path(__file__).resolve().parents[1] / "books"
FILES = {"kernel": "Kernel_Reasoning.md", "calc": "GPU_Calculation_Methods.md"}

# Each signature is a conjunction. More specific code patterns precede general ones.
KERNEL = {
    "softmax": (r"tl\.program_id", r"tl\.arange", r"tl\.exp|softmax", r"tl\.load"),
    "child": (
        r"<<<[^>]+>>>",
        r"__global__",
        r"threadidx\.x",
        r"子网格|父线程|父网格|child|parent|dynamicparallelism",
    ),
    "dynamic": (r"extern__shared__", r"threadidx", r"每sm|寄存器|驻留|占用率|动态共享|occupancy|registers"),
    "reduction": (r"__syncthreads", r"for\(|while\(", r"\]\+=\w+\[", r"\*=2|/=2|>>=1|<<=1"),
    "gemm": (
        r"__shared__",
        r"\]\[",
        r"__syncthreads",
        r"\]\[\w+\]\*\w+\[\w+\]\[",
        r"gemm|矩阵乘|matmul|k轮|乘b\(",
    ),
    "transpose": (r"__shared__", r"\]\[", r"threadidx\.y", r"transpose|转置|bank映射|pad="),
    "conv2": (r"__shared__", r"threadidx\.y", r"mask\[|卷积|conv|掩码", r"for\(", r"\]\["),
    "conv1": (r"threadidx\.x", r"for\(", r"radius|半径|卷积|conv", r"mask\[|掩码|filter\["),
    "paired": (r"blockidx\.x", r"2\*block(?:idx|dim)\.x|blockdim\.x\*2", r"\+blockdim\.x", r"threadidx\.x"),
    "burst": (r"threadidx\.x", r"突发|对齐.{0,8}段|burst|传输段", r"offset|偏移", r"\["),
    "paths": (r"if\([^)]*[<>]", r"if\([^)]*%", r"else", r"threadidx\.x", r"simd|发射|路径|活跃|掩码|槽位"),
    "image": (
        r"blockidx\.x",
        r"blockidx\.y",
        r"threadidx\.x",
        r"threadidx\.y",
        r"&&",
        r"图像|像素|width|height|image",
    ),
}

CALC = {
    "fft": (r"fft|傅里叶", r"半谱|实数|非冗余|非负频率|r2c"),
    "mpi": (r"进程|mpi", r"余项|均分|载荷|scatterv|均匀分"),
    "parallel": (r"gang|有效父线程|子网格|动态并行", r"迭代|调用|启动|子块|发射|循环"),
    "tilelang": (r"tilelang|bm/bn/bk", r"缓冲|网格|共享|循环|分块|bm"),
    "programs": (r"sm", r"寄存器", r"程序|program", r"warp"),
    "triton": (r"triton|softmax", r"向量|列|行宽|block|mask|num_warps|程序实例"),
    "allocation": (r"cudamemcpy|数组|副本", r"字节数参数|累计|容量相当|复制到|一份|创建几个"),
    "roofline": (r"roofline|算术强度|全局读|全局/共享", r"flop|瓶颈|延迟|周期"),
    "bandwidth": (r"显存时钟|hbm|方阵|c\+?=ab", r"mhz|位宽|带宽|gb/s"),
    "traffic": (r"突发|段长|传输段|burst", r"偏移|起点|连续|带宽|吞吐|对齐"),
    "bank": (r"bank|存储体", r"冲突|不同bank|tile\[|padding|列读"),
    "matmul": (r"矩阵乘|乘b\(|gemm|matmul", r"协作|输出块|分块|tile|轮数"),
    "interior": (r"卷积|核边长", r"中心|输出条件|输入块", r"warp|分歧|不计算"),
    "reuse": (r"内部输出块|输入块每维|卷积复用|核每维", r"复用|输入|载入|共享"),
    "halo": (r"二维卷积|输入\d+x\d+", r"核\d+x\d+|四角|halo|补零格|省几次"),
    "dot": (r"输入\[|信号\[|一维卷积|n=\[", r"掩码\[|卷积核|mask\[|m=\[", r"p\[|输出值|求值"),
    "reads": (r"n=\d+[,、]m=\d+|掩码|卷积", r"读几次|读取次数|乘法|补零也乘|几次读取"),
    "padding": (r"掩码长|卷积长度|卷积输出", r"full|valid|same|补零|结果对齐"),
    "reduce": (r"归约|规约|reduction", r"轮|加法|分歧|折半|交错"),
    "simd": (r"simd|重组|尾束|独占一个线程", r"利用率|指令|warp|迭代"),
    "mask": (r"掩码|activemask|活跃线程", r"else|if\(|嵌套|分支|汇合"),
    "budget": (r"每线程|每个线程", r"共用|同时放|反推|分得|寄存器预算"),
    "resident": (r"sm", r"共享内存|寄存器", r"占用率|驻留|满载|occupancy"),
    "divergence": (r"图像|图片|像素|边界判断|x<宽", r"分歧|发散|diverg", r"warp|线程束"),
    "corner": (r"右下角|角块|全图|末块", r"有效|无效|占比|不写", r"宽|图像|像素|高"),
    "grid": (r"每组|线程组|二维网格|图像|像素", r"执行束|wavefront|warp宽|线程组"),
    "index": (r"行主序|列主序|相邻两项|等长两段|线性下标", r"下标|第二项|矩阵|映射"),
    "launch": (
        r"向量长|数组长|一维启动|线程处理一项|一线程一项",
        r"每(?:个)?(?:线程)?块|块长|尾部|线程总数|块数",
    ),
}


def compact(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s`]+", "", text).replace("×", "x").replace("−", "-")


@lru_cache(maxsize=1)
def records():
    cards = {}
    for group, name in FILES.items():
        path = BOOKS / name
        if not path.is_file():
            continue
        for chunk in re.split(r"^## ", path.read_text(encoding="utf-8-sig"), flags=re.MULTILINE)[1:]:
            heading, body = chunk.strip().split("\n", 1)
            slug, title = heading.split(" | ", 1)
            key = f"{group}-{slug}"
            cards[key] = dict(
                id=key,
                c=0,
                kind="考点",
                title=title,
                body=body.strip(),
                source=name,
                links=[],
                study_note=body.strip(),
            )
    return cards


def match(stem, shared=""):
    """Prefer code structure. Ignore the general conventions in shared prose."""
    if not stem or len(stem) + len(shared or "") > 24000:
        return
    cards = records()
    query = compact(stem)
    src = (shared or "") + "\n" + stem
    if re.search(r"__aicore__|ascend\s*c|__kernel\s+void|tque<", src, re.IGNORECASE):
        return
    code = compact(re.sub(r"/\*.*?\*/|//[^\n]*", " ", src, flags=re.DOTALL))
    if re.search(r"threadidx\.|__global__|tl\.program_id|__shared__", code):
        for slug, patterns in KERNEL.items():
            if all(re.search(p, code) for p in patterns):
                return cards.get("kernel-" + slug)
    for card in cards.values():
        if compact(card["title"]) == query:
            return card
    # Inline pastes sometimes include the full conventions above the labelled question.
    query = re.split(r"\((?:单选|多选|单项选择|多项选择)\)", query)[-1]
    for slug, patterns in CALC.items():
        if all(re.search(p, query) for p in patterns):
            return cards.get("calc-" + slug)
    if len(query) < 70:
        for card in cards.values():
            if compact(card["title"]) in query:
                return card


def lookup(stem, shared="", parsed=None):
    """Route exactly one card. Calculation precedes independent option binding."""
    if not shared:
        shared, stem = separate_material(stem)
    card = match(stem, shared)
    if not card:
        return None, "", None, None
    proof, guide = exercise_tools.calculate(card["id"], stem, shared)
    rule = exercise_tools.bind(parsed, proof, card["id"], shared)
    text = f"【计算方法·{card['title']}】\n{card['body']}"
    if proof:
        text = "【本机参数验算】" + str(proof) + "\n" + text
    return card, text, guide, rule
