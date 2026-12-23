# GPU 架构与编程及昇腾 CANN 核心原子事实与中间推论手册

> 说明：本手册基于课程课件、PMPP、GPUGPU 架构教材与《昇腾 AI 处理器架构与编程》系统整理，将跨页概念、易错参数顺序、边界推论与架构原话提炼为高密度原子事实与中间结论，用于辅助严谨推理核对。

---

## 1. CUDA 编译链、cudaMemcpy 参数顺序与 PTX 特殊寄存器速查

1. **nvcc 编译链与多架构兼容（中间推论）**：
   - 一个 `.cu` 文件同时包含主机代码与设备核函数时，`nvcc` 负责分离两者，并协调主机编译器（如 gcc/MSVC）与设备编译工具链完成编译。
   - **主机函数直接由主机编译器编译为本地 CPU 机器码，无需也绝不会翻译为 PTX**；主机通过 CUDA Runtime API 调用核函数。
   - 同一可执行程序（fat binary）可以同时携带面向不同 SM 架构的 CUBIN 二进制与 PTX 中间代码。
   - **易错推论**：嵌入 PTX 支持向更新架构的 JIT 前向兼容，但**绝不保证任何旧驱动都能接受新版本 PTX**（驱动只支持其发布时及以前的 PTX ISA 版本）。
2. **`cudaMemcpy(dst, src, count, kind)` 参数顺序与方向对照（严格规则）**：
   - 第 1 参数永远是**目标指针（dst）**，第 2 参数永远是**源指针（src）**，第 3 参数是字节数 `count`，第 4 参数是方向 `kind`。
   - **主机到设备（H2D）**：目标必须为设备指针 `d`，源必须为主机指针 `h` → 正确写法为 `cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)`；若写成 `cudaMemcpy(h, d, n, cudaMemcpyHostToDevice)` 则源与目标颠倒，错误！
   - **设备到主机（D2H）**：目标必须为主机指针 `h`，源必须为设备指针 `d` → 正确写法为 `cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost)`；若写成 `cudaMemcpy(d, h, n, cudaMemcpyDeviceToHost)` 则源与目标颠倒，错误！
3. **PTX 特殊寄存器与 SAXPY 常见指令（易混淆对照）**：
   - `%ctaid.x` = `blockIdx.x`（线程块索引）；
   - **`%ntid.x` = `blockDim.x`**（每块线程数 Number of Threads in CTA，注意不是 `threadIdx.x`！）；
   - `%tid.x` = `threadIdx.x`（块内线程索引）；`%nctaid.x` = `gridDim.x`。
   - 因此当 `%r3=%ctaid.x`、`%r4=%ntid.x`、`%r5=%tid.x` 时，`mad.lo.s32 %r1, %r4, %r3, %r5` 精确计算 `%r4 × %r3 + %r5 = blockDim.x × blockIdx.x + threadIdx.x`（即全局线程索引 `i`）。
   - `ld.global.f32` / `st.global.f32` 分别读写全局内存 FP32；`@%p1 bra BB0_2` 是**谓词条件跳转**（受 `%p1` 控制，绝非无条件跳转）。

---

## 2. CUDA 线程块线性化、整数向上取整与二维 Grid/Block 边界推论

1. **C/C++ 整数向上取整恒等式**：
   - 对任意正整数 `n` 与块大小 `B`（如 256），C/C++ 整数除法 `(n - 1) / B + 1` 恒等于 `ceil(n / B)`。
   - **特别边界**：当 `n` 恰好是 `B` 的整数倍（设 `n = k × B`）时，整数除法 `(kB - 1) / B` 向零截断为 `k - 1`（而非浮点 `k - 1/B`），再加 1 仍严格等于 `k = n / B`，不会多出多余块。
2. **二维 / 三维 Grid 与 Block 图像覆盖**：
   - 用 `bx × by` 线程块覆盖宽 `W`、高 `H` 的图像：`DimBlock(bx, by, 1)` 每块 `bx × by` 线程；`DimGrid((W-1)/bx+1, (H-1)/by+1, 1)`。
   - 当 `W` 或 `H` 不是 `bx` / `by` 的整数倍时，总启动线程数 `gridX × gridY × bx × by > W × H`，最右侧列和最底行 block 中存在越界线程，必须在核函数中用 `Row < H && Col < W` 条件保护。
3. **块内线程行主序线性化与 Warp 划分**：
   - CUDA 块内线程按行主序（**x 维变化最快，其次 y，最慢 z**）线性编号：
     - 2D 块：`tid = ty × blockDim.x + tx`（注意乘的是 `blockDim.x`，不是 `blockDim.y`！）；
     - 3D 块：`tid = tz × (blockDim.x × blockDim.y) + ty × blockDim.x + tx`。
   - Warp 大小为 32，块内总线程数 `N = bx × by × bz` 划分为 `ceil(N / 32)` 个 warp（若 `N < 32` 则只有 1 个未满 warp），warp 0 从线程 0 开始连续编号递增。
4. **SM 资源驻留上限中间推论**：
   - 若 SM 上限为 `W_max` warp、`B_max` block，每块 `T` 线程（占 `W_b = T / 32` warp），仅考虑这两项时最多驻留 `min(B_max, floor(W_max / W_b))` 块；每周期可发射的 warp 指令数取决于 warp 调度器数量（如 2 或 4），绝不等于 SM 可驻留的总 warp 数（如 64）。

---

## 3. CUDA 流（Stream）、事件（Event）偏序依赖、页锁定内存与缓冲生命周期

1. **流与事件偏序依赖（传递性推论）**：
   - 同一 CUDA 流内的操作按提交顺序严格串行（FIFO）；不同非默认流之间的操作默认并发无序。
   - 若流 `s1` 依次执行：`A → B → cudaEventRecord(e, s1) → cudaStreamWaitEvent(s1, f) → C`，且流 `s2` 执行：`cudaStreamWaitEvent(s2, e) → X → cudaEventRecord(f, s2)`：
     - 偏序链为 `A < B < e < X < f < C`（**无循环依赖！**）；
     - **中间推论**：`X` 必须在 `B` 完成后才开始；`C` 必须在 `X` 完成后才开始；且由传递性，`C` 也必然在 `B` 完成后才开始。
2. **异步传输与计算重叠前提**：
   - `cudaMemcpyAsync` 要与核函数执行真正重叠，必须同时满足：① **主机缓冲区使用页锁定内存（Pinned / Page-Locked Memory，`cudaMallocHost` / `cudaHostAlloc`）**；② 处于不同非默认流；③ 硬件具备独立拷贝引擎。若使用普通可分页内存（`malloc`），`cudaMemcpyAsync` 会退化为同步阻塞，无法与计算重叠。
3. **CUDA Events 能力边界**：
   - CUDA Event 既支持**主机线程查询并与单个流（queue/stream）同步**（`cudaEventQuery` / `cudaEventSynchronize`），也支持**跨流同步**（`cudaStreamWaitEvent`）与 GPU 端耗时测量（`cudaEventElapsedTime`）。
4. **设备缓冲与 Halo 通信生命周期安全推论**：
   - **释放时机**：必须在设备完成对输入/输出缓冲区的全部相关访问（同步完成）之后，才能释放该输入/输出缓冲，否则会引发未定义行为或数据损坏。
   - **Halo / 边界通信安全**：在发送完成之前，**必须保持被发送的旧边界数据不被修改**（避免覆盖在途数据）；在接收完成之前，不能使用尚未到达的外部 halo 数据。

---

## 4. GPU SIMT 核心微架构、重汇聚栈、锁步死锁与动态线程束形成推论

1. **SIMT 核结构与 CTA 调度（教材原话核对）**：
   - SIMT 核内部包含：大规模寄存器文件（保存每线程私有状态）、缓存子系统（`SMem`、`L1 D$`、`Tex$`、`Const$`）、指令获取/译码与 warp 调度器、功能执行单元。
   - **片上互连网络（Interconnection Network）** 用于连接 SIMT 核与各内存分区单元（L2 / 显存控制器）及其他片上部件。
   - **CTA（线程块）分发规则**：对于每个选定的 SIMT 核，如果该 SIMT 核上有足够的可用资源（线程、寄存器、共享内存、块槽位），调度器将向这个 SIMT 核发送一个 CTA。
2. **SIMT 重汇聚栈（Reconvergence Stack）三要素**：
   - 经典重汇聚栈每条表项保存的 3 类核心信息：**① 重汇聚位置（Reconvergence PC）**、**② 路径的待执行 PC（Next PC）**、**③ 该路径的活跃线程掩码（Active Mask）**。
   - 与显存刷新周期、源文件注释语言等完全无关。
3. **旧式严格锁步（Pre-Volta）束内自旋锁死锁推论**：
   - 当同一 warp 内某 lane 持锁、其他 lane 在另一条分支路径循环 `atomicCAS` 自旋等待时：若调度器一直执行自旋路径，持锁 lane 所在路径被掩码屏蔽而永远无法前进→**死锁**。
   - **关键推论**：
     - `atomicCAS` 原子获取锁本身**只能保证读写原子性，不能保证持锁者立即获得调度执行机会**；
     - 在等待循环里加入 `__syncthreads()` 全块屏障**绝不能修复问题**（反而因分支内屏障直接导致未定义/必然死锁）。
4. **动态线程束形成（Dynamic Warp Formation / Thread Compaction）**：
   - 合并来自不同原始 warp 的线程时，核心约束是：**① 候选线程的下一执行位置（Next PC）必须相同**；**② 线程到物理 lane 的映射与寄存器/执行资源冲突**。
   - **不要求**线程的数据值逐位相等，也与注释语言无关。
5. **功能单元忙碌与发射槽闲置（结构冒险关键推论）**：
   - 当某条待发射 warp 指令所需的功能单元（如 SFU、FP64、LD/ST 单元）持续忙碌时，产生**结构冒险（Structural Hazard）**，调度器无法把该指令发射出去，从而**直接导致发射槽闲置（Issue Stall / Idle Issue Slot）**！（切勿把“功能单元忙碌”误认为“不会导致发射槽闲置”！）

---

## 5. GPU 共享内存 Bank、寄存器文件缓存（RFC）与片上缓存写回/写分配策略真值表

1. **共享内存（Shared Memory）与 Bank 架构（教材原话核对）**：
   - 每个 SIMT 核具有独立的共享内存，可动态分配给驻留线程块（不同 block 之间隔离，不共享彼此的 `ds_M`/`ds_N`）。
   - 同一时钟周期内，每个 thread 只能读写一个 bank 中的一个内存地址；单个 bank 端口每周期只能服务一个不同地址（同一 32 位字的多线程读属于广播，无冲突）。
   - 因为共享内存需要服务的 thread 数量很大，所以共享内存包含的 bank 数量也很大；NVIDIA GPU 共享内存的 bank 数量可配置为 **16 或 32**。
2. **寄存器文件缓存（Register File Cache, RFC）中间推论**：
   - 统计表明约 70% 的寄存器数据在写入后仅被读取一次（短生命周期），在寄存器文件旁增加靠近执行单元的小型快速缓存层，可捕获短期频繁复用值，**减少对大主寄存器阵列的访问功耗与带宽压力**。
   - **代价与边界**：增加新层次必然带来命中判断、替换与数据搬移开销；它**不会消除编译器的寄存器分配需求**，也**不保证在缺乏局部性时必然加速**。
3. **写回 + 写分配（Write-Back + Write-Allocate）普通缓存策略真值表（务必逐项核对）**：
   - **写命中（Write Hit）**：更新缓存行数据，并将该缓存行标记为 **脏（Dirty）**；**绝不同步写穿到下一级**！
   - **写不命中（Write Miss）**：分配缓存行（从下一级加载该行到缓存后再写入），**绝不绕过缓存且不分配行**！
   - **置换脏行（Eviction of Dirty Line）**：替换脏缓存行时，**必须将其更新内容写回到下一级存储**。
   - 对比：只有“写穿透（Write-Through）”才在每次写命中时同步写到下一级；只有“非写分配（No-Write-Allocate）”才在写不命中时绕过缓存。

---

## 6. 全局内存合并访问、扇区跨度与共享内存矩阵转置推论

1. **全局内存扇区（Sector）访问数量变化推论**：
   - 连续对齐的整 warp float 读取改为**偏移 1 个 float（4 B）**后，地址跨越扇区边界 → **增加**单条 load 触及的扇区数；
   - 连续 float（步长 4 B）改为按 **128 B 跨度**读取，32 个 lane 落入最多 32 个不同扇区 → **大幅增加**触及的扇区数；
   - 仅**把目标寄存器编号改大而访问地址集合不变** → 对触及的内存扇区数**零影响**！
2. **共享内存矩阵转置（Shared-Memory Transpose）正确设计推论**：
   - 读全局内存时，连续 `tx` 沿输入矩阵行读取（自然合并），写入共享内存 `tile[ty][tx]`；
   - 写回全局内存时，为保证转置后的写操作同样合并，需要**交换块索引（`blockIdx.y` 与 `blockIdx.x` 互换）**，让连续 `tx` 沿共享内存列读出 `tile[tx][ty]` 并写入**连续的输出行**！
   - 若共享内存声明为 `tile[32][32]`，按列读 `tile[tx][ty]` 会产生 32 路 bank 冲突，因此常需填充为 `tile[32][33]`（padding）或 swizzle 消除冲突；**绝不能仅凭“全局读已合并”就断定直接转置写也能自然合并**。

---

## 7. Tensor Core WMMA 编程规范、Sub-byte 对齐与 Warp 级协作推论

1. **WMMA 基本接口与协作规则**：
   - `load_matrix_sync`、`store_matrix_sync`、`fill_fragment`、`mma_sync` 均为 **warp 级协同操作**：同一 warp 内全部 32 个线程必须共同参与并保持一致控制流。
   - **合法 vs 非法分支推论**：**按块内 warp 编号（`warpId = threadIdx.x / 32`）决定某个 warp 是否整体执行 WMMA 操作是完全合法的**（因为该 warp 内全部 32 线程走同一分支，满足 warp 级协同！）；而只让同一 warp 内部分 lane 调用 WMMA 或 `fill_fragment` 是非法的。
   - `fill_fragment` 要求同一 warp 内所有线程协同调用，并为参数 `v` 传入相同值（common value）。
   - 加载 `accumulator` fragment 及调用 `store_matrix_sync` 时，必须明确指定内存布局为 `wmma::mem_row_major` 或 `wmma::mem_col_major`（如 16×16 示例 `wmma::store_matrix_sync(c, c_frag, 16, wmma::mem_row_major)` 以行主序写回，`ldm = 16`）。
   - 乘数与累加器可用的数据类型组合有限，**具体可用组合取决于设备的计算能力（Compute Capability）**（如 sm_70 FP16、sm_75 INT8/Sub-byte、sm_80 TF32/BF16/FP64）。
2. **Sub-byte WMMA 布局、对齐与位运算（`03周 P82-P85` 完整事实）**：
   - 低于 8 位精度时，矩阵 A 的片段必须始终用 `row_major`，矩阵 B 的片段必须始终用 `col_major`。
   - `ldm` 对齐要求：4 位精度 `u4`/`s4` 必须是 **32 的倍数**（8 个元素打包在 1 个 `unsigned`/`int` 中）；1 位精度 `b1` 必须是 **128 的倍数**（**32 个 1 位元素打包在 1 个 `unsigned` 存储元素中**）。
   - `bmma_sync` 执行位矩阵乘累加 `D = (A op B) + C`：位运算 `bmmaBitOpXOR` 要求 `compute_75`（cc≥7.5），**`bmmaBitOpAND` 要求 `compute_80`（cc≥8.0）**（切勿把两者版本写反！）；累加步骤固定为 `bmmaAccumulateOpPOPC`（统计置 1 比特数）。

---

## 8. 二维居中卷积边界/角点推论 & 数值稳定与分片 Online Softmax 推导

1. **居中二维卷积（步长 1，掩码 `(2r+1)×(2r+1)`，如 `3×3` 时半径 `r = 1`）**：
   - **内部输出块 `oh × ow`**：完整输入邻域为 `(oh + 2r) × (ow + 2r)` 个元素（如 `16×16` 输出 + `3×3` 掩码 → `18×18 = 324`；`8×8` 输出 + `3×3` 掩码 → `10×10 = 100`）。
   - **左上角单像素 `(0, 0)`（图像至少 `3×3`）**：居中 `3×3` 窗口中心在 **`(0, 0)`**（不是 `(1, 1)`！），窗口覆盖 `[-1, 1] × [-1, 1]` 共 9 个位置，其中落在原图 `[0, H-1] × [0, W-1]` 内的真实像素为 `[0, 1] × [0, 1]` 共 **`2 × 2 = 4` 个**，其余 **5 个越界位置补零**（因此“左上角 9 个输入全都读真实图像”错误，“左上角窗口与原图相交 4 个像素”正确！）。
   - **左上角输出块 `oh × ow`（覆盖 `[0, oh-1] × [0, ow-1]`）**：居中卷积窗口覆盖 `[-r, oh-1+r] × [-r, ow-1+r]`，总位置 `(oh+2r)(ow+2r)`，与原图有效区域相交 **`(oh+r) × (ow+r)` 个真实像素**，越界补零位置数为 `(oh+2r)(ow+2r) - (oh+r)(ow+r)`。
     - 例：`8×8` 左上角块 + `3×3` 居中掩码（`r=1`）→ 完整输入区 `10×10 = 100`，原图只需读 `9×9 = 81` 个不同真实元素，填零位置 `100 - 81 = 19` 个！
2. **数值稳定 Softmax 与分片 Online Softmax 推导**：
   - **单行数值稳定**：对同一行所有真实 logits 减去该行最大值 `m`，使所有指数 `≤ 0` 防上溢；为凑满 tile 补位的位置在求最大值和求指数时必须视为 **`-∞`**（使 `exp(-∞) = 0`，不改变最大值与分母）；若将补位当成真实 `0` 计入分母会多出 `exp(0-m)` 导致结果错误！
   - **两片合并公式（Online Softmax / FlashAttention 核心）**：设第 1 片局部最大值与局部指数和为 `(m1, s1)`，第 2 片为 `(m2, s2)`，全局最大值为 `M = max(m1, m2)`：
     - 第 1 片对新全局分母的精确贡献为 **`s1 × exp(m1 - M)`**，第 2 片贡献为 **`s2 × exp(m2 - M)`**；
     - 全局分母 `S = s1 × exp(m1 - M) + s2 × exp(m2 - M)`，整行所有元素必须除以统一的全局分母 `S` 归一化（**绝不能**各子块独立归一化后直接拼接！）。

---

## 9. OpenCL、Thrust、PCIe 通道与带宽/迭代算法速查

1. **OpenCL 关键 API 规则**：
   - `clSetKernelArg(kernel, arg_index, arg_size, &arg_value)` 的 `arg_size` 必须与实际参数类型匹配（如 `cl_mem` 缓冲区用 `sizeof(cl_mem)`，标量 `int` 用 `sizeof(int)`，绝非总是 `sizeof(float)`）。
2. **PCIe 物理层通道（`06周 P34`）**：
   - PCIe 每条 lane 宽 **1 bit**，由 **4 根线**组成（每对 2 线单向差分传输，Gen1 每方向 2.5 Gb/s）。
3. **并行数据模型与共轭梯度迭代（`06周 P86-88, P111-113`）**：
   - Data Models 包括 Loop Parallelism、Distributed Array、Shared Queue、Shared Data 等。
   - 共轭梯度（CG）迭代中：`tmp = p^T A p`，`alpha = (r^T r) / tmp`，收敛判断可用残差范数 `sqrt(r^T r) < epsilon`（注意区分残差 `r^T r` 与 `p^T A p`）。
4. **Thrust 库**：
   - `thrust::transform_reduce(first, last, unary_op, init, binary_op)` 在单次遍历中融合变换与归约（如计算平方和 `thrust::square<double>()` + `thrust::plus<double>()`），避免分配中间数组。
5. **带宽耗时单位速算**：
   - `1 GB/s = 1000 MB/s = 1 MB/ms`；故连续读取 `X MB` 数据在 `X GB/s` 带宽下的理论最短时间为 `X / X = 1 ms`（如 `672 MB / 672 GB/s = 1 ms`）。
6. **FMA（融合乘加）与控制流图直接后支配节点（Immediate Post-Dominator）**：
   - **`fma(a, b, c)`** 在计算 `a*b + c` 时中间乘积保持无限/高精度，**只在最终加法后执行一次舍入**，与“先将 `a*b` 舍入再与 `c` 相加”相比，在相近异号数相消（catastrophic cancellation）等情形下误差更小且结果可能不同；但在部分特殊输入（如精确可表示的乘积）下结果可能相同。
   - **控制流图（CFG）直接后支配节点**：若从节点 `X` 到出口 `Exit` 的**所有路径**都必经节点 `Y`，则 `Y` 后支配 `X`；离 `X` 最近的严格后支配节点称为 `X` 的**直接后支配节点（Immediate Post-Dominator）**（也是 SIMT 分支重汇聚点！例如菱形 `S→A, S→B, A→C, B→C, C→D` 中，`S` 的直接后支配节点是 `C`，不是 `D`！）。

---

## 10. 昇腾达芬奇架构核心原子事实（《昇腾 AI 处理器架构与编程》第 2–3 章）

1. **达芬奇架构与 3D Cube 矩阵计算单元（P79, P121–P123）**：
   - 昇腾 AI 处理器以华为自研**达芬奇架构**为核心，基于高性能 **3D Cube 矩阵计算单元**，**每个矩阵计算单元可由一条指令完成 4096 次乘加计算**（FP16 下一次完成 `16×16` 与 `16×16` 矩阵乘，即 `16³ = 4096` 次 MAC）。
   - 支持标量、矢量、张量多维计算与混合精度计算；统一架构具备极高能效比与扩展性，**可支持从几十毫瓦到几百瓦的全场景芯片**。
   - **INT8 矩阵计算能力（P123）**：除 FP16 外，Cube 单元支持 INT8、UINT8、U2 等低精度；**在 INT8 下，矩阵计算单元一次可完成一个 `16×32` 矩阵与一个 `32×16` 矩阵相乘**（同样是 `16×32×16` 规模，U2 权重先转为 FP16/INT8 再计算）。
2. **AI Core 三大计算单元与 AI CPU 分工（P115–P128）**：
   - AI Core 内含 **Cube（矩阵计算单元）**、**Vector（向量计算单元，完成池化、激活等）**、**Scalar（标量计算单元，负责循环控制、分支判断、地址/参数计算与基本算术，通过同步符控制其他单元流程）**。
   - **复杂度较高的标量运算由专门的 AI CPU 通过算子完成**（而非全部塞在 AI Core 标量单元里！）。
   - **硬件化 Img2Col 与大 Z 小 Z 分形排布（P116, P128, P358）**：GPU 中通常由软件完成卷积的 Img2Col 展开，而**达芬奇架构将 Img2Col 及分形转换固化在 AI Core 专门硬件电路中完成**，显著降低数据搬移开销。
3. **指令集特征与数据通路复用（P135, P138–P140）**：
   - 昇腾指令集介于 RISC 与 CISC 之间（含标量、向量、矩阵、控制指令）：标量指令类似 RISC，而矩阵、向量与数据搬运指令类似 CISC（强功能单指令直接搬运大块数据），兼具灵活性与高效率。
   - 数据通路优化：重复使用的权重（如 `W`）可固定在输入缓冲区中多次复用；向量单元可完成池化和激活；多层网络中上一层的输出可转存回输入缓冲区直接作为下一层输入。

---

## 11. 昇腾 CANN 软件栈四层架构、Matrix 进程与 OMG/OME/IR Graph 全流程（第 4 章）

1. **昇腾 AI 软件栈四层划分（L0–L3，P145–P149）**：
   - **L3 应用使能层**：面向用户的业务应用与集成开发环境（Mind Studio 等）。
   - **L2 执行框架层**：流程编排器（Matrix）、框架管理器（Framework Manager，含 OMG、OME 和 AI 模型管家推理接口）、开源框架对接。
   - **L1 芯片使能层**：以**张量加速引擎（TBE，含标准算子加速库与自定义算子能力）**为核心，还包含 **数字视觉预处理模块（DVPP）**、**运行管理器（Runtime）**、**任务调度器（Task Scheduler，运行在专属 CPU 上）** 与 **驱动（Driver）**。
   - **L0 计算资源层**：操作系统、**AI CPU**、**AI Core** 和 **DVPP 硬件**。
2. **流程编排器（Matrix）运行进程形态（P151–P158）**：
   - **加速卡场景（Host + Device）**：由 **Matrix Agent（主机端代理子进程）**、**Matrix Daemon（设备端守护子进程）**、**Matrix Service（设备端服务子进程）** 三个子进程协同实现。
   - **Atlas 200 DK 开发者板场景**：单端部署，**只有一个软件单元运行进程**。
3. **框架管理器（OMG / OME / IR Graph）离线模型全生命周期（P147, P176–P184）**：
   - **框架管理器组成**：包含 **离线模型生成器（OMG）**、**离线模型执行器（OME）** 和 **AI 模型管家推理接口**。
   - **OMG 模型生成与解析**：先解析 Caffe/TensorFlow 模型，用**统一中间图（IR Graph，由计算节点和数据节点构成）**重新定义网络结构；可选通过自动量化工具（有偏移/无偏移量化，输出 Scale 与 Offset）结合校准集进行量化；最后编译生成离线模型文件（`.om`）。
   - **OME 离线模型加载与执行（P182）**：OME 对离线模型文件进行**反序列化**解码出可执行文件，调用执行环境存储接口申请内存并复制权重，申请运行管理器的**模型执行句柄、执行流（Stream）和事件（Event）**等资源并一一绑定（1 个执行句柄执行 1 个计算图，下辖多个执行流，事件用于不同执行流之间的同步）。

---

## 12. 昇腾自定义算子（AI CPU / Ascend C）与 TVM / 性能优化建议（第 5–6 章 & CANN 手册）

1. **AI CPU 自定义算子函数声明（P269）**：
   - `__global__`：类似 CUDA 前缀，表明是内核函数，由控制 CPU 调用，运行在 AI CPU 或 AI Core 上；
   - **`__aicpu__`**：表明该内核函数运行在 **AI CPU** 上（参数含 `inputDesc`/`outputDesc` 张量描述符、`inputArray`/`outputArray` 指针、`opAttrHandle` 属性句柄）。
2. **Ascend C 核函数与关键 API 易错核对（CANN 手册 §1.1–§2.3）**：
   - 头文件为 `#include "kernel_operator.h"`，核心命名空间为 `using namespace AscendC;`；核函数入口常写为 `extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, ...)`。
   - **双缓冲切分长度**：在开启 `BUFFER_NUM = 2` 时，单次搬运片长 **`tileLength = blockLength / tileNum / BUFFER_NUM`**（注意要除以 `BUFFER_NUM`！）。
   - **`DataCopy(dst, src, count)` 的参数顺序与单位**：第 1 参数是**目的张量 `dst`**，第 2 参数是**源张量 `src`**，第 3 参数 **`count` 是元素个数**（而非字节数！），但搬运总字节数 `count × sizeof(T)` 需满足 **32 字节对齐**（如 `half` 为 16 个元素的倍数，`float` 为 8 个元素的倍数）。例如把局部张量 `loc` 的 64 个 `float` 写回全局张量 `g[128]` 必须写 `DataCopy(g[128], loc, 64)`（写反成 `DataCopy(loc, g[128], 64)` 或把 count 写成 256 字节均错误！）。
   - **矢量逐元素运算 vs 标量广播运算 API 区分**：
     - **`Mul(dst, src0, src1, count)`**：两个同长向量逐元素相乘（向量 × 向量 → 向量）；
     - **`Muls(dst, src, scalar, count)`**：向量与单个标量相乘（带 `s` 后缀表示 scalar）；
     - **`Add` / `Adds`**：同理，`Add` 为向量 + 向量，`Adds` 为向量 + 标量；
     - **`ReduceMax(dst, src, workLocal, count)`** / `ReduceSum` 等归约 API 需传入临时工作缓冲 `workLocal`。
   - **AI Core Cube 片上存储层级分工**：矩阵乘输入左矩阵 tile 存 **`L0A`**、右矩阵 tile 存 **`L0B`**，**Cube 矩阵乘累加的片上输出结果主要保存在 `L0C`（Cube 输出累加缓冲）中**！
   - **`GlobalTensor::SetGlobalBuffer(ptr + base, len)` 偏移换算**：对于类型化指针（如 `float* ptr`，每元素 4 B），`gx.SetGlobalBuffer(ptr + base, len)` 后，`gx[k]` 对应相对 `ptr` 的元素偏移 `base + k`，字节偏移 `(base + k) × sizeof(T)`。
3. **TVM 与昇腾性能调优建议（P254, P355–P374）**：
   - **TVM 代码生成**：TVM 基于计算定义与机器学习调度优化，最终可将低层次中间表示转换成对应硬件平台的 **LLVM、CUDA、Metal、OpenCL** 等代码。
   - **分块矩阵乘循环顺序与通道对齐建议**：
     - 昇腾分块矩阵相乘常按 **`loop(K) → loop(N) → loop(M)`**（由外到内）组织循环，将循环次数最多的 `loop(M)` 放最内侧，`loop(K)` 放最外侧便于部分和在累加器中原地累加；
     - 性能建议：**FP16 模式下卷积/拼接输入输出通道建议为 16 的整数倍，INT8 模式下建议为 32 的整数倍**；矩阵乘 `M、K、N` 尽量取 **16 的倍数**；全连接算子尽量多 Batch 推理；INT8 下多个卷积间少插池化算子。
