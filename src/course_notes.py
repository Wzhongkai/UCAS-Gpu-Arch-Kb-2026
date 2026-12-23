"""Small topic-indexed supplements. Match the question, never the answer key or paper."""
import re
from course_checks import norm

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
)


def matching(stem):
    s = norm(stem)
    return [i for i, (pattern, title, _) in enumerate(CARDS)
            if title.lower() == s or re.search(pattern, s)][:2]


def record(i):
    _, title, body = CARDS[i]
    return dict(id=f"gpu-note-{i}", kind="考点", c=0, title=title, body=body,
                source="GPU 课程补充笔记", links=[])


def lookup(stem):
    return "\n".join(f"【课程要点·{CARDS[i][1]}】{CARDS[i][2]}" for i in matching(stem))
