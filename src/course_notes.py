"""Small topic-indexed supplements. Match the question, never the answer key or paper."""
import re
from datetime import date
from course_checks import norm

# UCAS 2026 autumn teaching week 2, Wednesday. Exam date confirmed by the course user.
TERM_START = date(2026, 8, 31)
FIRST_LECTURE = date(2026, 9, 9)
EXAM = date(2026, 12, 30)

# Keep course conventions next to the exceptions that would change the conclusion.
CARDS = (
    (r"occupancy|占用率|驻留块",
     "驻留上限", "线程数或 warp 数上限、每 SM 最大块数、寄存器总量和共享内存容量均限制驻留。分别向下取整再取最小值。可启动一块、能同时驻留多块和达到峰值占用率是三个问题。"),
    (r"best performance|block size.*(?:recommend|performance)|线程块.*(?:调优|性能)",
     "性能调优", "CUDA Best Practices 的经验建议包括线程数取 warp 大小的倍数，从 128–256 开始试，多个块驻留时每块至少 64 线程可作起点。多个较小块能隐藏等待，还要减少主机与设备传输。这些都是调优建议，不能当作硬件合法性的限制。"),
    (r"reasons?.{0,45}shared memory|合并访存|coalesced|strided access",
     "全局访存", "按 x 最快的相邻线程固定循环变量。行主序中下标 +col 连续，同行同 k 是广播，按课程连续地址判据另列。朴素乘法右矩阵 B[k*N+col] 已连续。分块时两个输入可按行协作加载。共享内存转置可以消除跨步访存、提高全局加载效率和有效带宽。讨论优化目的时，increase bandwidth 通常指提高实际达到的带宽。仅在明确写出 peak、theoretical 或 physical 时按物理峰值判断。"),
    (r"bank conflict|存储体冲突",
     "共享内存", "32 个 bank、每字 4 字节时，bank=(字节地址/4) mod 32。不同线程读同一字可广播。跨行写 float tile[tx][ty] 若行宽 32，步长 32 同 bank 不同址，末维补一使步长变为 33。检查读写语句和实际行宽。"),
    # https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clSetKernelArg.html
    (r"opencl",
     "OpenCL", "work-item、work-group、NDRange、compute unit 分别类比线程、线程块、网格、SM。clCreateBuffer 在 context 中建逻辑对象，实际物理分配可延迟。__kernel 声明内核，clBuildProgram 构建程序，clSetKernelArg 逐个设置参数，clEnqueueNDRangeKernel 负责入队。写缓冲区是复制，填充缓冲区才类似 memset。"),
    (r"openacc|#pragma acc",
     "OpenACC", "copyin 做入设备复制。gang 常映射到线程块，worker 与 vector 并行映射由编译器决定。标准没有 #barrier 指令直接等价于 __syncthreads()。parallel 区内 gang 循环外的冗余代码每 gang 执行一次，loop gang 将迭代分摊。"),
    (r"operand collector|操作数收集",
     "操作数收集器", "每条指令占用 collector unit。寄存器文件分 bank，仲裁器 arbitrator 在并发读请求间分配端口，crossbar 将各 bank 的数据送往收集单元，收齐后指令才能发射。讨论微架构时要包含数据源与仲裁、互连。"),
    # https://github.com/cloudcores/CuAssembler
    (r"programming methods|编程(?:方式|层次)",
     "内核编程层次", "广义的 GPU 内核表达可用 CUDA C++、Triton 等高层语言，也可用 PTX 虚拟指令和架构专用 SASS 机器指令。例如 CuAssembler 允许程序员手写或修改特定 GPU 的 SASS 并汇编为内核，属于非官方的低层编程手段。若限定高级语言或官方源语言接口，需缩小范围。"),
    (r"图形渲染|graphics rendering",
     "图形与计算", "消费级独立显卡包括 NVIDIA GeForce RTX、AMD Radeon RX 和摩尔线程 MTT S70、S80，都有图形渲染功能。AI 训练或计算加速器需另核实图形管线，不能只按厂商或是否支持 CUDA 判断。"),
    (r"accessed from the shared memory|平均.*(?:访问|复用)",
     "卷积复用", "平均访问次数=全部输出需要的输入读取次数÷装入的输入元素总数。1D 输出 n 个、掩码宽 m、含两侧 halo，分子 n×m，分母 n+m−1。d 维内部块、输入边长 T 时，平均为 [m(T−m+1)/T]^d。"),
    (r"convolution mask|[123]d convolution|卷积核",
     "卷积边界", "同序模板以中心对准输出位置。N[i−1] 使信号向右移，N[i+1] 使信号向左移。二维 n×n 输出、m×m 模板，含零乘法为 n²m²。跳过越界乘法时一维两端合计少 r(r+1) 项，二维按两轴有效项数相乘，r=(m−1)/2，假定 n≥r。"),
    (r"active mask|reconvergence|simt stack|重汇聚",
     "控制流", "分支指令按进入时的活动掩码执行。分支路径才使用与谓词或其反值相交后的掩码。嵌套分支各自寻找立即后支配点，按栈恢复外层掩码。"),
    (r"cudamemcpyasync|pinned memory|locked page|zero.copy|锁页内存",
     "主机与设备", "cudaMallocHost(&p,bytes) 与 cudaHostAlloc(&p,bytes,flags) 分配锁页主机内存，用 cudaFreeHost 释放。映射主机内存可零拷贝。cudaMemcpyAsync 支持主机与设备之间的四种方向，是否真正异步、能否与计算重叠另看设备、流和内存类型。"),
    (r"warps?.*(?:diverg|generat)|分歧.*(?:warp|线程束)",
     "线程束", "warp 不跨块拼接。每块向上取整，按 x 最快的顺序划分 warp。只有同一束的已启动线程在条件上同时出现真和假，才计一次分歧。整个 warp 全部越界不算分歧。"),
    (r"num_gangs\s*\(",
     "OpenACC 循环分工", "按题设有 G 个 gang。loop gang 把迭代空间分给 G 个 gang，每个 gang 再把自己的工作分给内部的 worker。这两层分工同时成立。未指定 num_workers 时，worker 数量由实现决定。通常每个 gang 执行一次 gang 循环外的顺序语句。"),
    # First trading day in the exchange notices, not the subscription date.
    # https://www.bse.cn/issue_report_meeting/200019472.html
    # https://www.sse.com.cn/disclosure/announcement/listing/ipo/c/c_20251204_10800678.shtml
    # https://www.sse.com.cn/disclosure/announcement/listing/ipo/c/c_20251216_10801769.shtml
    # https://www.hkexnews.hk/listedco/listconews/sehk/2026/0104/2026010400234_c.pdf
    (r"^(?=.*(?:上市|挂牌|首日交易|ipo))(?=.*(?:企业|厂商|公司|课程|学期|摩尔线程|沐曦|壁仞|并行科技|赞助))",
     "算力企业上市时间", "按交易所首次上市交易日逐项比较，申报和挂牌分开。并行科技 2023-11-01（北交所），摩尔线程 2025-12-05（科创板），沐曦集成电路 2025-12-17（科创板），壁仞科技 2026-01-02（港交所）。名单不证明赞助关系。"),
    (r"tl\.arange|num_warps|fused softmax|triton.*block_size",
     "Triton 的元素与线程", "每个 program 处理的元素数与线程数分开计。NVIDIA 上 num_warps×32 是每块线程数。没有另设时按 4 个 warp。按整行融合 softmax，取不小于列数的最小 2 的幂，掩码排除尾部。向量加法可用多个 program，不要求一个块装满整个向量。"),
    (r"活跃掩码|分支收敛|收敛点|活跃线程的.*threadidx",
     "嵌套分支的活跃线程", "从所有 lane 开始，逐层用当前活跃集合与判断条件求交。else 取该层父集合减去真分支。最内层结束时恢复这一层的父集合。先列活跃线程编号，再按题设位序写掩码。"),
    # https://images.nvidia.com/content/technologies/volta/pdf/volta-v100-datasheet.pdf
    # https://docs.nvidia.com/cuda/ampere-tuning-guide/
    (r"^(?=.*(?:v100|volta|ampere|a100))(?=.*(?:tf32|tensor.?core|张量核|混合精度|显存类型|属于.{0,6}架构))",
     "硬件代际与精度", "V100 属于 Volta，使用 HBM2，整卡有 5120 个 CUDA Core 和 640 个 Tensor Core。可用 FP16 输入、FP32 累加。TF32 是 Ampere 引入的 Tensor Core 计算模式，A100 支持，V100 不支持。"),
    # https://docs.mthreads.com/torchmusa/torchmusa-doc-online/introduction/
    # https://rocm.docs.amd.com/projects/HIP/en/develop/what_is_hip.html
    # 华为《Ascend C 算子开发指南》概述
    (r"^(?=.*(?:musa|rocm|\bhip\b|昇腾|ascend\s*c|cann|cuda))(?=.*(?:厂商|哪家|生态|所属|对应.*平台|编程平台|哪种芯片|编程模型的关系))",
     "平台与厂商", "NVIDIA 提供 CUDA，AMD 的 ROCm 平台包含 HIP，摩尔线程提供 MUSA。华为昇腾 AI 处理器使用 CANN 软件栈，Ascend C 是其中用于算子开发的编程语言。区分平台提供方和可移植代码支持的目标设备。"),
    # https://www.mthreads.com/product/S80  https://mthreads.com/product/S70
    # https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/
    # https://www.amd.com/en/products/graphics/desktops/radeon/7000-series.html
    (r"^(?=.*(?:mtt\s*s[78]0|rtx\s*4090|rx\s*7000|摩尔线程))(?=.*(?:渲染|游戏显卡|架构|哪家|厂商|显卡型号))",
     "显卡型号与架构", "摩尔线程 MTT S70、S80 使用春晓芯片，支持 3D 渲染。GeForce RTX 4090 是 NVIDIA Ada Lovelace 显卡。Radeon RX 7000 为 AMD 游戏显卡系列。"),
    # 2025 秋季讲评录像 34:15，期末试卷卷首。
    (None, "2025 秋季课程时间", "2025 秋季《GPU架构与编程》跨年，课程从 2025 年秋季持续到期末考试 2026-01-17，包含 2026 年 1 月上旬。若问 2025 自然年，则截至 2025-12-31。"),
    # https://welcome.ucas.ac.cn/index.php/zh-cn/rxxz/shuoshi
    # https://jwba.ucas.ac.cn/sc/course/coursetime/313709
    (None, "2026 秋季课程时间", f"国科大 2026 秋季学期 {TERM_START} 开学。GPU架构与编程第一讲是第 2 周周三 {FIRST_LECTURE}。本课程期间为 {FIRST_LECTURE} 至期末考试 {EXAM}，含首尾两日。问本学期截至考试时从 {TERM_START} 起算。考试日只用于本课，不代表全校学期结束。"),
)


def term_index(s, today):
    """Only anchor a course interval when the stem actually asks for one."""
    if re.search(r"20\d\d\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}", s):
        return
    if not re.search(r"学期|课程期间|上课期间|本课期间|开课|第一讲|开学|期末考试|考试日期|这门课期间|课程时间|本课考试|秋季.{0,15}赞助", s):
        return
    if re.search(r"春季|夏季|自然年|公历年|日历年|题设时间|假设.{0,10}开课", s):
        return
    terms = set(re.findall(r"(20\d\d)\s*(?:年|[-—至]\s*20\d\d学年)?\s*[(]?(?:秋|学年第一学期)", s))
    if not terms and not re.search(r"20\d\d|上学期|下学期|去年|明年|往年", s):
        if TERM_START <= today <= EXAM:
            terms = {"2026"}
    if len(terms) == 1:
        title = terms.pop() + " 秋季课程时间"
        return next((i for i, card in enumerate(CARDS) if card[1] == title), None)


def interval(s, today):
    """Use exam day as a cutoff only for the course or an explicit exam cutoff."""
    scope = term_index(s, today)
    if scope is None or CARDS[scope][1] != "2026 秋季课程时间":
        return
    if re.search(r"上半|下半|截至目前|放假|开学前|考试后|期中|寒假|前一|后一|截至今天|本月|上周|上个月|过去|最近", s):
        return
    if re.search(r"(?:课程|上课|这门课|本课)期间|第一讲至期末|开课至期末", s):
        return "本课第一讲至期末考试", FIRST_LECTURE, EXAM
    if "学期" in s and re.search(r"(?:截至|到|至).{0,12}(?:期末考试|本课考试)", s):
        return "学期开学至本课期末考试", TERM_START, EXAM


def matching(stem):
    s = norm(stem)
    term = term_index(s, date.today())
    hits = [] if term is None else [term]
    hits.extend(i for i, (pattern, title, _) in enumerate(CARDS)
                if i != term and (title.lower() == s or (pattern and re.search(pattern, s))))
    return hits[:2]


def record(i):
    _, title, body = CARDS[i]
    source = {
        "算力企业上市时间": "北交所、上交所及港交所上市公告",
        "2025 秋季课程时间": "2025 秋季期末讲评录屏 34:15",
        "2026 秋季课程时间": "国科大 2026 秋季校历、GPU 课表及用户确认的考试日期",
        "硬件代际与精度": "NVIDIA V100 数据表及 Ampere 调优指南",
        "显卡型号与架构": "摩尔线程、NVIDIA、AMD 产品说明",
        "平台与厂商": "厂商开发文档与昇腾算子开发指南",
    }.get(title, "GPU 课程补充笔记")
    return dict(id=f"gpu-note-{i}", kind="考点", c=0, title=title, body=body,
                source=source, links=[])


def lookup(stem, shared=""):
    # The year or a replacement time window can also be in the shared material.
    full = stem
    if re.search(r"学期|课程期间|本课期间|上课期间|开学|开课|期末考试|考试日期|这门课期间", stem):
        if shared:
            full = shared + " " + stem
        bounds = interval(norm(full), date.today())
        if bounds:
            label, start, end = bounds
            scope = f"【本问时间范围】按{label}，起点 {start}，终点 {end}，含首尾。"
            extra = [i for i in matching(full) if CARDS[i][0] is not None]
            return "\n".join([scope] + [f"【课程要点·{CARDS[i][1]}】{CARDS[i][2]}" for i in extra])
    return "\n".join(f"【课程要点·{CARDS[i][1]}】{CARDS[i][2]}" for i in matching(full))
