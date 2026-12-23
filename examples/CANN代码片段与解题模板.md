# CANN 代码阅读与推理模板

按课程用法编写。按小题先锁定目标，再读取代码中的单位、循环、范围和生命周期。除完整骨架外，变量、作用域与工作区由上下文提供。伪代码与接口示意用于识别语义，具体重载、同步与支持类型请按目标芯片和工具链核对。

范围包括课程专题 cann1 至 cann8、AscendC_Syntax_and_API_Templates.md 和常见组合题。模板不保存试题答案。

接口核对可参照昇腾官方的 [TQue 队列深度说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0137.html) 和 [DataCopyPad 参数表](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0265.html)。

## 01　入口、类型与硬件

### 核函数入口与设备函数　`acode-entry`

```cpp
extern "C" __global__ __aicore__ void op(GM_ADDR x) { /* ... */ }
```

先认核函数入口，再看设备端辅助函数。课程直调入口返回 void，extern "C" 控制链接名。

**复核**　__aicore__ inline void Compute() 是设备方法，不能仅凭它认作 Host 启动入口。　（片段，关联 cann2）

### 执行空间与计算单元　`acode-space`

```cpp
__global__ __vector__ void vop(GM_ADDR x) { /* ... */ }
```

按课程工具链，__vector__ 指矢量核，__cube__ 指矩阵核，__mix__ 表示混合。__aicore__ 由编译器结合指令选择。

**复核**　纯打印示例可显式用 __vector__，勿由名称推断操作类型。　（片段，关联 cann2）

### 头文件与命名空间　`acode-header`

```cpp
#include "kernel_operator.h"
using namespace AscendC;
// 设备函数内
AscendC::GlobalTensor<float> g;
```

区分 Host 运行时头 acl/acl.h 和设备算子头。缺省命名空间时补 AscendC::。

**复核**　命名空间不决定存储位置。看 GlobalTensor 或 LocalTensor。　（片段，关联 cann2）

### 类式核函数与成员状态　`acode-class`

```cpp
KernelAdd op;
op.Init(x,y,z,n,tileNum);
op.Process();
```

沿调用顺序进入 Init，记下 this-> 成员值与队列配置，随后展开 Process 循环。局部同名变量可能遮蔽成员。

**复核**　形参 n 不会自动写入 this->n。看赋值左边。　（片段，关联 cann2）

### 模板参数与元素宽度　`acode-generic`

```cpp
template<class T>
__aicore__ inline uint32_t Bytes(uint32_t n) { return n*sizeof(T); }
```

先将 T 替换为本题实参。float/int32_t 为 4 B，half 为 2 B，int8_t 为 1 B。

**复核**　同一 count 下 half 改 float，逻辑元素数不变，所需字节翻倍。　（片段，关联 cann2）

### 直调启动语法　`acode-launch`

```cpp
op<<<P, nullptr, stream>>>(dx,dy,dz,n);
```

依次读逻辑块数、课程中保留的 l2ctrl、流，再对照函数签名绑定括号内参数。

**复核**　P 是本次逻辑块数，不能把它当作每块 CUDA 线程数。　（片段，关联 cann2）

### 逻辑块号与总数　`acode-idx`

```cpp
uint32_t b=GetBlockIdx();
uint32_t P=GetBlockNum();
```

启动 P 个块时 b 取 0 到 P−1。若每块执行一次同一语句，无分支时总执行 P 次。

**复核**　只给 b 无法推出 P。最高合法编号是 P−1。　（片段，关联 cann2）

### GM 地址与类型转换　`acode-addr`

```cpp
auto p=(__gm__ float*)x;
gx.SetGlobalBuffer(p+start,len);
```

先看强转和加法的括号。类型化指针 p+k 地址增加 k×sizeof(*p) 字节。若先在字节指针上加 k 再强转，含义不同。

**复核**　区分表达式 (float*)p+k 与 (float*)(p+k)，先确认 p 原类型。　（片段，关联 cann2）

### 数据通路与存储位置　`acode-units`

```cpp
DataCopy(xLocal,xGm[i],n);
Add(zLocal,xLocal,yLocal,n);
DataCopy(zGm[i],zLocal,n);
```

课程模型中 GM→UB/L1 为 MTE2，UB→GM 为 MTE3，L1→L0A/B 为 MTE1。Vector 用 UB，Cube 使用 A/B 输入，L0C 累加。

**复核**　先判张量所在位置，再读 DataCopy 的目的和源。　（片段，关联 cann1）

### 打印与核定位　`acode-debug`

```cpp
AscendC::printf("block=%u\n",(unsigned)GetBlockIdx());
```

仅在目标支持打印时使用，结合分支条件数执行次数。多个块的日志顺序不能证明数据依赖。

**复核**　若只有 b==0 才打印，每次启动至多一条。　（片段，关联 cann2）

## 02　分块、地址与边界

### 连续均分与块起点　`acode-equal`

```cpp
uint32_t L=N/P, start=b*L;
gx.SetGlobalBuffer((__gm__ float*)x+start,L);
```

N 个元素分给 P 个逻辑块，整除时第 b 块负责 [bL,(b+1)L)。若仅写整数除法且无尾段分支，余数未处理。

**复核**　不能自动替题中代码补上余数分配。　（片段，关联 cann3）

### 商余分配与前缀和　`acode-rem`

```cpp
uint32_t q=N/P,r=N%P;
uint32_t len=q+(b<r);
uint32_t start=b*q+(b<r?b:r);
```

前 r 块各多一个单位。起点等于前面所有块的长度和。先识别 N 的单位是行、片还是元素。

**复核**　N<P 时后 P−N 块为空，连续区间恰好覆盖 [0,N)。　（片段，关联 cann3）

### 按比例划分连续行　`acode-floor`

```cpp
uint64_t lo=uint64_t(b)*R/P;
uint64_t hi=uint64_t(b+1)*R/P;
```

先乘再整除，区间 [lo,hi)，行数 hi−lo。余数分布与前 r 块优先的商余方案可能不同。

**复核**　先除后乘会丢失余数。若 lo==hi，本块不读写。　（片段，关联 cann3）

### 按片号轮转分工　`acode-cyclic`

```cpp
uint32_t K=N/T+(N%T!=0);
for(uint32_t k=b;k<K;k+=P) { /* off=k*T */ }
```

全局片 k 属于块 k%P。若 b<K，片数为 1+(K−1−b)整除P，否则为零。最后片号 b+(片数−1)P。

**复核**　相邻片的起点差为 T，同一块两次处理的起点差为 P×T。　（片段，关联 cann3）

### 尾片有效长度与空块　`acode-tail`

```cpp
if(off>=N) return;
uint32_t left=N-off;
uint32_t count=left<T?left:T;
```

先验证 off<N，防无符号下溢。在按片循环内部应依上下文用 break 或 continue。最后一次搬入、计算、搬出均据有效范围。

**复核**　整除时最后一片长 T。N=0 时没有最后一片。非对齐长度另选搬运方式。　（片段，关联 cann3）

### 课程 tileNum 约定　`acode-tiledef`

```cpp
uint32_t T=blockLength/tileNum/BUFFER_NUM;
uint32_t loops=tileNum*BUFFER_NUM;
```

仅在看到此定义时用两式，代入检查 loops×T 能否覆盖块长。BUFFER_NUM 在此处参与切分是程序明确写出的。

**复核**　若代码直接给 T 并按 i+=T 推进，就不要再除一次缓冲数量。　（片段，关联 cann3）

### 按步长数循环次数　`acode-loop`

```cpp
for(uint32_t i=0;i<L;i+=T) { /* one tile */ }
```

L 为该块有效长度，T>0。0 起步且条件 i<L 时，次数为 L/T 向上取整。若首值为 s，用 max(0,L−s) 替换 L。

**复核**　双缓冲不自动改变循环次数。若 i 是片号且 i++，要先换算元素偏移。　（片段，关联 cann3）

### 块内偏移与全局下标　`acode-global`

```cpp
gx.SetGlobalBuffer((__gm__ float*)x+start,L);
DataCopy(a,gx[i],count);
```

记绑定时的 start。gx[i] 起点为 start+i，第 j 个局部元素对应原数组 start+i+j。循环变量若是片号 k，再把 i 换成 k×T。

**复核**　i 已按元素递增时不再乘 T。若绑定 x 而未加 start，需要看索引处是否已补。　（片段，关联 cann3）

### 元素序号换算字节地址　`acode-bytes`

```cpp
g.SetGlobalBuffer((__gm__ half*)x+base,L);
auto part=g[off];
```

相对原 x 的字节偏移=(base+off)×sizeof(T)。相对已绑定 g 的字节偏移只算 off×sizeof(T)。

**复核**　题目若问地址本身才加原首地址。元素数和字节不能直接相加。　（片段，关联 cann3）

### 从输出下标反查块和片　`acode-inverse`

```cpp
uint32_t b=j/L, u=j%L;
uint32_t k=u/T, lane=u%T;
```

仅适用连续等长块，L 为块长，T 为片长。先整除得到块号，再对块内余数分片。

**复核**　检查 j=bL+kT+lane。轮转按全局片号取模求块号。　（片段，关联 cann3）

### 二维行跨度与填充区　`acode-pitch`

```cpp
DataCopy(a,gx[r*sx],cols);
DataCopy(gz[r*sz],out,cols);
```

每行起点由该数组物理跨度决定，有效长度由 cols 决定。若题中 pitch 按字节给出，先换成元素。

**复核**　输入输出跨度可不同。末尾填充不应当作有效列写回。　（片段，关联 cann3）

### 按行复用列系数　`acode-rowreuse`

```cpp
Mul(tmp,row,gain,cols);
Add(z,tmp,bias,cols);
```

gain、bias 在行循环外搬入并出队，在最后一行之后归还。每个非空块读每组系数一次。

**复核**　R 行、A 个非空块、两组 FP32 系数各 C 项，减少 (R−A)×2×C×4 B 逻辑读取。　（片段，关联 cann3）

### 张量切片与有效范围　`acode-slice`

```cpp
GlobalTensor<float> g;
g.SetGlobalBuffer(ptr,L);
DataCopy(local,g[s],n);
```

视图绑定不搬数据。若 s,n 非负且 s+n≤L，读 [s,s+n) 位于视图内。另查原分配及对齐。

**复核**　n>0 时最后访问 s+n−1。视图长度不代表已经复制的元素个数。　（片段，关联 cann3）

## 03　队列、流水线和片上容量

### 三段流水与职责　`acode-pipe`

```cpp
for(uint32_t k=0;k<loops;++k) { CopyIn(k); Compute(k); CopyOut(k); }
```

先追一片的生产、使用、释放，再看相邻片是否能重叠。TPipe 管理队列和临时空间。

**复核**　流水线允许异步重叠，不保证耗时按阶段数等比例缩短。　（片段，关联 cann3）

### 输入队列与搬入　`acode-input`

```cpp
auto a=qx.AllocTensor<float>();
DataCopy(a,gx[i],n);
qx.EnQue(a);
```

从输入队列申请 LocalTensor，写满本片有效数据，再交给计算阶段。补空时按调用对象、参数和返回值选择。

**复核**　入队后所有权交给消费者。生产者立即 FreeTensor 可能导致过早复用。　（片段，关联 cann3）

### 计算阶段补全　`acode-compute`

```cpp
auto u=qx.DeQue<float>(); auto v=qy.DeQue<float>();
auto w=qz.AllocTensor<float>();
Sub(w,u,v,n); qz.EnQue(w);
qx.FreeTensor(u); qy.FreeTensor(v);
```

先从已有输入出队，再为结果分配新张量。用题意所需运算替换示意 Sub，输出入队，归还最后一次读取完毕的输入。

**复核**　DeQue<T>() 有返回值，EnQue(tensor) 交出已写好的对象。方法名大小写要精确。　（片段，关联 cann3）

### 输出队列与搬出　`acode-output`

```cpp
auto z=qz.DeQue<float>();
DataCopy(gz[i],z,n);
qz.FreeTensor(z);
```

消费者取得此前入队的结果，把它写回全局内存，然后将缓冲归还原队列。

**复核**　若改成 AllocTensor 会拿到新空间，无法取得生产者刚计算的那片数据。　（片段，关联 cann3）

### 队列状态与释放点　`acode-lifetime`

```cpp
auto a=q.AllocTensor<float>();
q.EnQue(a);
auto b=q.DeQue<float>();
q.FreeTensor(b);
```

画一条状态链，空闲→生产者持有→已入队→消费者持有→归还。标出首次写入与末次读取。

**复核**　出队只取走队列中的项，缓冲槽要归还才能重用。不同队列不能混还。　（片段，关联 cann3）

### 队列深度与双缓冲　`acode-depth`

```cpp
TQue<TPosition::VECIN,1> q;
pipe.InitBuffer(q,2,bytes);
```

模板深度约束连续入队未出队的能力，InitBuffer 第二个实参才是可轮转内存块数。这里深度 1，数据缓冲 2 块。

**复核**　申请量按 2×bytes 计一次。若连续 EnQue 两片后才 DeQue，要重新核对深度和缓冲数。　（片段，关联 cann3）

### 计算临时缓冲　`acode-scratch`

```cpp
TBuf<TPosition::VECCALC> tmp;
pipe.InitBuffer(tmp,T*sizeof(float));
auto t=tmp.Get<float>();
```

纯计算暂存通过 TBuf.Get<T>() 取得，不使用队列入队、出队、释放协议。缓冲来自 pipe。

**复核**　若临时张量来自 TQue.AllocTensor，仍要按原队列生命周期处理。　（片段，关联 cann3）

### 显式 UB 数据容量　`acode-ub`

```cpp
pipe.InitBuffer(qx,nx,bx);
pipe.InitBuffer(qz,nz,bz);
pipe.InitBuffer(tmp,bt);
```

列每个 InitBuffer。队列贡献块数×单块字节，TBuf 贡献字节一次。每逻辑块显式申请＝nx×bx＋nz×bz＋bt，其余队列逐项加上。

**复核**　同一行声明的 qx、qy 也要分别数。不要乘循环次数或逻辑块数。GM 视图与 Host workspace 不算 UB。　（片段，关联 cann3）

### 混合精度缓冲　`acode-mixed`

```cpp
pipe.InitBuffer(qx,2,T*sizeof(half));
pipe.InitBuffer(qz,1,T*sizeof(float));
pipe.InitBuffer(tmp,T*sizeof(float));
```

逐个队列绑定元素类型。此片段中 x 占 4T 字节，z 和暂存各占 4T，共 12T 字节，未计额外对齐。

**复核**　不能把所有缓冲统一乘输入类型大小。若单块需向上对齐，先对齐每块再乘块数。　（片段，关联 cann3）

### 由 UB 反求最大分片　`acode-capacity`

```cpp
uint32_t cap=(ub-fixed)/bytesPerElem;
uint32_t T=cap/alignElems*alignElems;
```

先扣固定开销且确认容量足够。每元素成本为各队列块数×各自元素宽度再加随片长变化的暂存成本。向下取对齐倍数。

**复核**　代入候选 T 检查总量不超预算，再试下一个对齐长度。注意 KiB 与 B。　（片段，关联 cann3）

### 每轮流量与总搬运量　`acode-traffic`

```cpp
DataCopy(a,gx[i],count);
DataCopy(b,gy[i],count);
DataCopy(gz[i],w,count);
```

每片逻辑流量按实际 DataCopy 逐条累加。此处若均为 FP32，读取 8×count B，写入 4×count B。只问读取则排除写回。

**复核**　双缓冲影响预留容量，不能自动将搬运量翻倍。尾片以真实 count 计。　（片段，关联 cann3）

### 流水线时延上界　`acode-pipeline`

```cpp
// K 个等长任务，三段耗时为 a,b,c
// ideal = a+b+c+(K-1)*max(a,b,c)
```

仅在三段资源独立、依赖许可、缓冲充足且 K≥1 时使用理想式。完全串行为 K×(a+b+c)。

**复核**　不能凭 InitBuffer 的块数直接断言实际加速倍数。　（片段，关联 cann3）

## 04　搬运、布局与同步

### 连续拷贝的参数单位　`acode-copy`

```cpp
DataCopy(local,gm[off],count);
DataCopy(outGm[off],result,count);
```

三参数连续 DataCopy 先目的后源。count 按元素，字节数为 count×sizeof(T)。InitBuffer 的长度按字节。

**复核**　只看变量名无法确定方向，检查 GlobalTensor 与 LocalTensor 的声明。结构体重载另查单位。　（片段，关联 cann4）

### 连续搬运的对齐条件　`acode-align`

```cpp
uint32_t A=32/sizeof(T);
uint32_t padded=(n+A-1)/A*A;
```

按课程普通连续搬运的 32 B 条件，float 每 8 个、half 每 16 个、int8 每 32 个对齐。检查地址偏移和长度。

**复核**　对齐后的分配量可大于 n。若 GM 仅有 n 项，不能直接按 padded 读写。　（片段，关联 cann4）

### 非对齐输入与显式填充　`acode-padin`

```cpp
DataCopyExtParams p{1,uint32_t(n*sizeof(float)),0,0,0};
DataCopyPadExtParams<float> pad{true,0,uint8_t((8-n%8)%8),0};
DataCopyPad(local,gm[off],p,pad);
```

适用支持该扩展重载的 GM→UB FP32 搬入。p.blockLen 是有效字节，左右 padding 按元素。UB 预留对齐后长度。

**复核**　不要把默认无效填充视为已知零。求最大值时零也可能破坏全负输入的结果。　（片段，关联 cann4）

### 非对齐写回　`acode-padout`

```cpp
DataCopyExtParams p{1,uint32_t(valid*sizeof(float)),0,0,0};
DataCopyPad(gz[off],out,p);
```

支持扩展重载时只写 valid 项对应的字节。GM 目标地址要有足够剩余字节。

**复核**　先确认方向。不要把输入填充参数原样追加到写回重载，也不把 UB 填充区全写回。　（片段，关联 cann4）

### 多段传输的块长与间隔　`acode-copy2d`

```cpp
DataCopyExtParams p{rows,rowBytes,gapBytes,gapBlocks,0};
DataCopyPad(local,gm,p,pad);
```

此 GM→UB 扩展接口中 blockLen 按字节，源间隔按字节，UB 侧间隔按 32 B 块。间隔从上一段尾到下一段头。

**复核**　GM 两行起点差为 rowBytes＋gapBytes。不同方向、不同结构体的单位要重新确认。　（片段，关联 cann4）

### 普通多块 DataCopy　`acode-legacycopy`

```cpp
DataCopyParams p{rows,blocks,srcGap,dstGap};
DataCopy(dst,src,p);
```

按课程普通 GM 与 UB 的 32 B 块模式，连续块长及间隔按数据块解释。逻辑有效字节为 rows×blocks×32。

**复核**　DataCopyPad、矩阵通路、扩展结构可能另定单位。按函数与重载配对，不能仅看字段名。　（片段，关联 cann4）

### 单元素读写　`acode-scalar`

```cpp
float v=x.GetValue(j);
y.SetValue(j,v);
```

支持该类型的局部张量，按元素索引读取标量或写入一个位置。先确认向量与标量流水间的依赖已满足。

**复核**　SetValue 只改一个元素，需要整片填同一常数时看 Duplicate。　（片段，关联 cann4）

### 重解释类型与数值转换　`acode-view`

```cpp
auto raw=x.ReinterpretCast<uint16_t>();
```

同一段存储换元素类型解释，保留字节表示。索引步长依新类型。

**复核**　FP32 到两个 16 位字的视图无法替代数值精度转换 Cast。　（片段，关联 cann4）

### 不同范围的同步　`acode-barrier`

```cpp
PipeBarrier<PIPE_V>();
```

针对支持此接口的矢量流水，检查前后指令是否存在资源依赖。队列移交、同流水屏障、跨核同步、Host 等流分别判断。

**复核**　PIPE_V 屏障不能保证其他逻辑块已经写完 GM。自动同步模式按题设处理。　（片段，关联 cann4）

### 跨流水事件配对　`acode-event`

```cpp
SetFlag<HardEvent::MTE2_V>(id);
WaitFlag<HardEvent::MTE2_V>(id);
```

手动模式下事件 ID 须已合法取得，前者标记搬入完成，后者使消费矢量流水等待对应事件，再读该缓冲。

**复核**　事件方向和编号都要匹配。队列已管理的移交通常无需重复加一套标志。　（片段，关联 cann4）

### 跨块原子累加　`acode-atomic`

```cpp
SetAtomicAdd<float>();
DataCopy(dst,partial,n);
SetAtomicNone();
```

限支持该模式的 UB→GM 类型与路径。先初始化目标，开启对应累加模式，搬出后复原模式。

**复核**　检查是否只想覆盖写。原子更新只能解决目标更新冲突，不充当全核屏障。　（片段，关联 cann4）

## 05　矢量语句与输出值

### Add 逐项计算　`acode-vec_Add`

```cpp
Add(w,u,v,n);
```

先查 u、v 的来源，再按同一全局下标 j 代入。若来自 x、y，目标 w 对应 x[j]+y[j]。最后经输出队列写回。

**复核**　两输入必须对应相同有效位置。 n 是本次有效元素数。　（片段，关联 cann4）

### Sub 逐项计算　`acode-vec_Sub`

```cpp
Sub(w,u,v,n);
```

先查 u、v 的来源，再按同一全局下标 j 代入。若来自 x、y，目标 w 对应 x[j]−y[j]。最后经输出队列写回。

**复核**　交换两个源会改变符号。 n 是本次有效元素数。　（片段，关联 cann4）

### Mul 逐项计算　`acode-vec_Mul`

```cpp
Mul(w,u,v,n);
```

先查 u、v 的来源，再按同一全局下标 j 代入。若来自 x、y，目标 w 对应 x[j]×y[j]。最后经输出队列写回。

**复核**　两个输入相同得到平方。不会自动对乘积求和。 n 是本次有效元素数。　（片段，关联 cann4）

### Div 逐项计算　`acode-vec_Div`

```cpp
Div(w,u,v,n);
```

先查 u、v 的来源，再按同一全局下标 j 代入。若来自 x、y，目标 w 对应 x[j]/y[j]。最后经输出队列写回。

**复核**　第二个源是分母，检查零和输入类型。 n 是本次有效元素数。　（片段，关联 cann4）

### Max 逐项计算　`acode-vec_Max`

```cpp
Max(w,u,v,n);
```

先查 u、v 的来源，再按同一全局下标 j 代入。若来自 x、y，目标 w 对应 max(x[j],y[j])。最后经输出队列写回。

**复核**　输出仍有 n 项，与 ReduceMax 区分。 n 是本次有效元素数。　（片段，关联 cann4）

### Min 逐项计算　`acode-vec_Min`

```cpp
Min(w,u,v,n);
```

先查 u、v 的来源，再按同一全局下标 j 代入。若来自 x、y，目标 w 对应 min(x[j],y[j])。最后经输出队列写回。

**复核**　不把全部位置压缩成一个值。 n 是本次有效元素数。　（片段，关联 cann4）

### Abs 一元运算　`acode-vec_Abs`

```cpp
Abs(dst,src,n);
```

适用支持此重载的局部张量类型。逐元素取源值 x，写入其绝对值，范围为前 n 项。

**复核**　保留幅值，丢掉正负号。　（片段，关联 cann4）

### Exp 一元运算　`acode-vec_Exp`

```cpp
Exp(dst,src,n);
```

适用支持此重载的局部张量类型。逐元素取源值 x，写入其自然指数 exp(x)，范围为前 n 项。

**复核**　减行最大值有助于防止指数上溢。　（片段，关联 cann4）

### Ln 一元运算　`acode-vec_Ln`

```cpp
Ln(dst,src,n);
```

适用支持此重载的局部张量类型。逐元素取源值 x，写入其自然对数 ln(x)，范围为前 n 项。

**复核**　实数有限值要求输入为正。　（片段，关联 cann4）

### Sqrt 一元运算　`acode-vec_Sqrt`

```cpp
Sqrt(dst,src,n);
```

适用支持此重载的局部张量类型。逐元素取源值 x，写入其非负平方根，范围为前 n 项。

**复核**　先核对输入是否非负。　（片段，关联 cann4）

### Reciprocal 一元运算　`acode-vec_Reciprocal`

```cpp
Reciprocal(dst,src,n);
```

适用支持此重载的局部张量类型。逐元素取源值 x，写入其1/x，范围为前 n 项。

**复核**　检查零分母。　（片段，关联 cann4）

### Rsqrt 一元运算　`acode-vec_Rsqrt`

```cpp
Rsqrt(dst,src,n);
```

适用支持此重载的局部张量类型。逐元素取源值 x，写入其1/sqrt(x)，范围为前 n 项。

**复核**　区别先开方再取负数。　（片段，关联 cann4）

### Relu 一元运算　`acode-vec_Relu`

```cpp
Relu(dst,src,n);
```

适用支持此重载的局部张量类型。逐元素取源值 x，写入其max(x,0)，范围为前 n 项。

**复核**　全负输入变成零，不做归一化。　（片段，关联 cann4）

### Adds 向量与标量　`acode-scalar_Adds`

```cpp
Adds(out,src,a,n);
```

第三项为适配源类型的标量 a，末项为元素数。每个源值 x 变为 x+a。

**复核**　对照有无 s 后缀来识别这里的标量重载，先还原每一步再代入。　（片段，关联 cann4）

### Muls 向量与标量　`acode-scalar_Muls`

```cpp
Muls(out,src,a,n);
```

第三项为适配源类型的标量 a，末项为元素数。每个源值 x 变为 x×a。

**复核**　对照有无 s 后缀来识别这里的标量重载，先还原每一步再代入。　（片段，关联 cann4）

### Maxs 向量与标量　`acode-scalar_Maxs`

```cpp
Maxs(out,src,a,n);
```

第三项为适配源类型的标量 a，末项为元素数。每个源值 x 变为 max(x,a)。

**复核**　对照有无 s 后缀来识别这里的标量重载，先还原每一步再代入。　（片段，关联 cann4）

### Mins 向量与标量　`acode-scalar_Mins`

```cpp
Mins(out,src,a,n);
```

第三项为适配源类型的标量 a，末项为元素数。每个源值 x 变为 min(x,a)。

**复核**　对照有无 s 后缀来识别这里的标量重载，先还原每一步再代入。　（片段，关联 cann4）

### 向量与标量除法　`acode-divscalar`

```cpp
Muls(out,src,1.0f/a,n);
```

这里假设 FP32 且 a 非零。课程若写 Divs 按所给定义读，直接编写前确认该版本是否提供。

**复核**　乘倒数与直接除法可能存在舍入差别，a/x 与 x/a 对应不同计算。　（片段，关联 cann4）

### 整片常数初始化　`acode-dup`

```cpp
Duplicate<float>(dst,0.0f,n);
```

局部张量前 n 项变成同一个标量。用于初始化或构造常量向量。

**复核**　n 以元素计。只清 n 项不会初始化物理缓冲剩余位置。　（片段，关联 cann4）

### 显式精度转换　`acode-cast`

```cpp
Cast(fp32,fp16,RoundMode::CAST_NONE,n);
```

示例目标为 float，源为 half。按目标类型、源类型、舍入模式、元素数解读。先转高精度再累加可减少部分舍入误差。

**复核**　降精度与转整数需查支持的舍入模式。同一元素数对应字节数会变。　（片段，关联 cann4）

### 逐行还原输出值　`acode-trace`

```cpp
DataCopy(a,gx[i],n);
Sub(w,u,v,n);
DataCopy(gz[i],out,n);
```

题问整个核函数的 z[j]，先反查负责它的块，不假定块 0。若各视图起点一致且同位置搬入搬出，直接用全局 j 求 x[j] 和 y[j]，按指令顺序代入。

**复核**　片内位置只用于定位 LocalTensor。不能用片内余数替换题给全局输入公式中的 j。　（片段，关联 cann4）

### 中间量与算子融合　`acode-chain`

```cpp
Muls(tmp,x,a,n);
Adds(out,tmp,b,n);
```

每写一个目标就更新它的表达式。示例先生成 a×x，再得到 a×x+b。中间量在 UB，不计额外 GM 写回。

**复核**　顺序反转得到 a×(x+b)。多条指令不能一概当作只舍入一次的融合乘加。　（片段，关联 cann4）

### 差的平方与平方差　`acode-square`

```cpp
Sub(d,x,y,n);
Mul(out,d,d,n);
```

逐项得到 (x−y)²。若要求均方误差，还要跨所需维度求和并除以有效元素总数。

**复核**　x²−y² 可由 (x−y)(x+y) 计算，与这里不同。　（片段，关联 cann4）

### Sigmoid 复合计算　`acode-sigmoid`

```cpp
Muls(t1,x,-1.0f,n);
Exp(t2,t1,n);
Adds(t3,t2,1.0f,n);
Reciprocal(out,t3,n);
```

局部 FP32 片依次生成 −x、exp(−x)、1+exp(−x)、其倒数。按实际暂存数核算 UB。

**复核**　x=0 时输出应为 0.5。极端输入另需数值稳定处理。　（片段，关联 cann4）

### 掩码与重复控制　`acode-mask`

```cpp
Add(dst,a,b,mask,repeatTime,params);
```

先辨认显式 mask 重载。每次活跃元素由 mask 决定，不等价于连续 count 重载。重复间移动由 params 指定。

**复核**　按课程 uint8_t repeatTime 上限 255 分批，地址也要跟着推进。不能仅扩大循环计数。　（片段，关联 cann4）

### 按条件选择　`acode-compare`

```text
// 语义示意
out[j]=(x[j]>y[j])?x[j]:y[j];
```

先按 Compare 条件产生掩码，再按具体 Select 模式决定真、假来源。注意掩码位序与打包宽度。

**复核**　题目若交换两个数据源，要重新判断真值对应哪一路。　（伪代码，关联 cann4）

## 06　归约、矩阵与高阶模式

### ReduceSum 片内求和　`acode-reducesum`

```text
// 课程简写，具体重载看工作区及是否输出索引
ReduceSum(dst,src,work,n);
```

识别归约轴、有效长度 n 和暂存 work。先得到局部求和，跨片仍需按同一规则合并。

**复核**　无效槽可用零作为单位元。若返回值还带索引，确认输出布局和片内索引到全局的转换。　（接口示意，关联 cann4）

### ReduceMax 片内最大值　`acode-reducemax`

```text
// 课程简写，具体重载看工作区及是否输出索引
ReduceMax(dst,src,work,n);
```

识别归约轴、有效长度 n 和暂存 work。先得到局部最大值，跨片仍需按同一规则合并。

**复核**　无效槽可用负无穷或类型下界作为单位元。若返回值还带索引，确认输出布局和片内索引到全局的转换。　（接口示意，关联 cann4）

### ReduceMin 片内最小值　`acode-reducemin`

```text
// 课程简写，具体重载看工作区及是否输出索引
ReduceMin(dst,src,work,n);
```

识别归约轴、有效长度 n 和暂存 work。先得到局部最小值，跨片仍需按同一规则合并。

**复核**　无效槽可用正无穷或类型上界作为单位元。若返回值还带索引，确认输出布局和片内索引到全局的转换。　（接口示意，关联 cann4）

### 跨块合并与归约边界　`acode-partial`

```text
partial[b]=local_sum
total=sum(partial[0:P])
```

每个块写独立部分和，后续在先前工作结束后用另一个阶段合并。全局均值用所有有效和除以有效个数总和。

**复核**　片长不等时不能直接平均片均值。单块队列同步不能保证所有块写回。　（伪代码，关联 cann4）

### 整行 Softmax　`acode-soft`

```text
m=max(row)
d=sum(exp(row-m))
out=exp(row-m)/d
```

行最大值和分母都只统计有效列。向量运算可用 Adds、Exp、归约及 Muls。

**复核**　每个非空有效行输出和约为 1。无效补齐列不能在指数和中贡献 1。　（伪代码，关联 cann4）

### 跨片在线 Softmax　`acode-online`

```text
M=max(m1,m2)
S=s1*exp(m1-M)+s2*exp(m2-M)
out=exp(x-M)/S
```

两片的指数和使用不同基准。先统一到较大最大值再相加。最终写回需要整行统计量，可重读输入。

**复核**　忽略空片。直接拼接两个各自归一化的结果会使总和约为 2。　（伪代码，关联 cann4）

### LayerNorm 均值与方差　`acode-norm`

```text
mu=sum(x)/n
v=sum((x-mu)**2)/n
out=(x-mu)/sqrt(v+eps)*gamma+beta
```

先定归一化范围，在有效元素上求统计量，再按特征应用缩放和偏移。

**复核**　gamma、beta 是按通道的参数。RMSNorm 的均方根统计不减均值。　（伪代码，关联 cann4）

### 矩阵乘维度与运算量　`acode-shape`

```cpp
// A[M,K] @ B[K,N] -> C[M,N]
// tiles=ceil(M/BM)*ceil(N/BN)
```

先应用转置标记，再检查公共维。每输出 K 个乘积。按一次乘加两次运算，总计 2MNK FLOP。

**复核**　每个输出 tile 沿 K 处理 ceil(K/BK) 轮。输出块数与总轮数不同。　（片段，关联 cann8）

### 高阶矩阵乘的准备　`acode-mat`

```text
using A=MatmulType<TPosition::GM,CubeFormat::ND,half>;
matmul::Matmul<A,B,C,Bias> mm;
REGIST_MATMUL_OBJ(&pipe,GetSysWorkSpacePtr(),mm,&tiling);
```

示意 B、C、Bias 也已按目标版本声明。先确定位置、格式、类型和转置属性，再绑定系统工作区和切分数据。

**复核**　ND 是矩阵布局。位置参数和元素类型分别决定地址空间与精度。确认目标命名空间。　（接口示意，关联 cann8）

### 矩阵乘整块输出　`acode-mmall`

```cpp
mm.SetTensorA(aGm);
mm.SetTensorB(bGm);
mm.IterateAll(cGm);
mm.End();
```

已初始化并按当前块设置输入输出视图和形状。检查输入转置、尾块、偏置及累加配置。

**复核**　IterateAll 处理当前对象配置的范围，整体覆盖还取决于各核分工。　（片段，关联 cann8）

### Cube 与 Vector 融合　`acode-cv`

```text
while(mm.Iterate()) { mm.GetTensorC(cLocal); /* Vector */ }
mm.End();
```

逐片取得 C 结果，在局部张量上做激活或偏置处理，再按实际坐标写回。须匹配具体 Matmul 配置与同步方式。

**复核**　与直接 IterateAll 写回 GM 的数据路径分开。使用局部结果前确认其生命周期。　（接口示意，关联 cann8）

### 矩阵物理格式与数据通路　`acode-layout`

```cpp
// GM -> L1 -> L0A/L0B -> Cube -> L0C
```

先还原逻辑形状，再按题给分形尺寸、布局与填充计算物理容量。L0A、L0B 供操作数，L0C 放累加结果。

**复核**　不要用 ND 的紧密行主序表达式直接索引未知的 NZ 布局。　（片段，关联 cann8）

## 07　Host 运行时、算子工程与框架

### AscendCL 启动和流　`acode-runtime`

```cpp
aclInit(nullptr);
aclrtSetDevice(deviceId);
aclrtStream stream=nullptr;
aclrtCreateStream(&stream);
```

按进程初始化、设备、任务流的依赖顺序建立资源。示例省略逐项返回码检查。

**复核**　成功取得流句柄之后才能将任务提交给它。　（片段，关联 cann5）

### 设备与主机缓冲　`acode-alloc`

```cpp
void *h=nullptr,*d=nullptr;
aclrtMallocHost(&h,bytes);
aclrtMalloc(&d,bytes,ACL_MEM_MALLOC_HUGE_FIRST);
```

申请前先算 bytes=元素数×元素宽度。Host 后缀表示页锁定主机内存。设备内存地址由输出指针参数回填。

**复核**　释放分别使用 aclrtFreeHost(h)、aclrtFree(d)。检查申请返回值。　（片段，关联 cann5）

### 同步拷贝与目标容量　`acode-h2d`

```cpp
aclrtMemcpy(d,cap,h,bytes,ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(h,capH,d,bytes,ACL_MEMCPY_DEVICE_TO_HOST);
```

依次为目的、目的剩余容量、源、实际字节、方向。这里只分别展示两个方向。偏移后的容量要扣除已跳过的字节。

**复核**　检查 bytes 不超过目的剩余容量和源可读范围。不要填元素数。　（片段，关联 cann5）

### 异步搬运与流顺序　`acode-async`

```cpp
aclrtMemcpyAsync(d,cap,h,nBytes,ACL_MEMCPY_HOST_TO_DEVICE,s);
op<<<P,nullptr,s>>>(d,z,n);
aclrtSynchronizeStream(s);
```

假定主机缓冲满足异步要求。按 stream 分列，先画同流提交顺序，再加事件依赖。Host 在同步成功后才复用相关资源。

**复核**　不同流之间不自动保证跨流数据依赖。异步调用返回不代表设备已完成。　（片段，关联 cann5）

### 逆序释放　`acode-resource`

```cpp
aclrtSynchronizeStream(s);
aclrtFree(d); aclrtFreeHost(h);
aclrtDestroyStream(s);
aclrtResetDevice(id); aclFinalize();
```

此示例假定仅一条流且相关任务已完成。按资源所有权逆序清理，失败分支只释放已成功创建的资源。

**复核**　销毁描述对象和释放其底层数据是两件事。应用拥有的上下文和设备不能在单个算子内随意重置。　（片段，关联 cann5）

### 返回值与错误处理　`acode-err`

```cpp
aclError rc=aclrtSynchronizeStream(s);
if(rc!=ACL_SUCCESS) { /* report and clean up */ }
```

区分请求下发失败和设备执行时失败，检查申请、复制、同步等返回值。

**复核**　若执行失败，不能把未写完的输出当成功结果。　（片段，关联 cann5）

### 编译与架构选择　`acode-build`

```text
find_package(ASC)
project(demo LANGUAGES ASC CXX)
```

片段对应课程 ASC 工具链。核函数直调和自定义算子工程的构建入口不同，目标架构随设备和工具链确定。

**复核**　编译配置不指定运行时的逻辑块总数。　（配置示意，关联 cann6）

### 自定义算子工程分工　`acode-msop`

```text
msopgen gen -i myop.json -c ai_core-ascend910b1 -lan cpp -out custom_op
```

按课程示例生成工程，目标芯片参数随实际设备改动。op_host 放注册、推导和 Tiling，op_kernel 放设备实现。

**复核**　先读题问 Host 还是设备，切分策略和核内消费位置分开。　（命令示意，关联 cann6）

### 定义与注册切分字段　`acode-tilingdef`

```cpp
BEGIN_TILING_DATA_DEF(OpTilingData)
TILING_DATA_FIELD_DEF(uint32_t,totalLength);
TILING_DATA_FIELD_DEF(uint32_t,tileNum);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MyOp,OpTilingData)
```

在课程 optiling 命名空间模板中定义两个字段并关联算子类型。Host 写入与 Kernel 读取须匹配顺序和宽度。

**复核**　结构注册与 OP_ADD 注册算子本身是不同步骤。　（片段，关联 cann6）

### Host 侧 Tiling 下发　`acode-tilinghost`

```cpp
ctx->SetBlockDim(P);
data.set_totalLength(n);
auto raw=ctx->GetRawTilingData();
data.SaveToBuffer(raw->GetData(),raw->GetCapacity());
raw->SetDataSize(data.GetDataSize());
```

先从形状取元素总数和平台容量，计算合法 P、片长及尾段，写入所有必需字段并序列化。检查容量、返回状态和实际写入长度。

**复核**　SetBlockDim 设启动规模，不会自动给自定义字段赋值。　（片段，关联 cann6）

### 设备端读取切分　`acode-tilingdev`

```cpp
GET_TILING_DATA(td,tiling);
uint32_t n=td.totalLength;
uint32_t tiles=td.tileNum;
```

设备入口收到 tiling 地址，按注册结构解析。若代码按 TILING_KEY_IS 分支，先确定 Host 设定的路径再展开。

**复核**　tiling 是描述数据，workspace 是临时存储，两者的参数位置需按核签名核实。　（片段，关联 cann6）

### 算子原型与推导　`acode-opdef`

```text
this->SetInferShape(InferShape);
this->AICore().SetTiling(TilingFunc);
// 类定义结束后
OP_ADD(MyOp);
```

算子构造中配置 Input、Output、数据类型和格式。推导回调产生结果形状或类型，TilingFunc 决定执行切分。

**复核**　一个逐元素输出可继承输入形状，归约算子要按轴更新维度。　（接口示意，关联 cann6）

### aclTensor 描述与步长　`acode-tensor`

```cpp
auto t=aclCreateTensor(shape,2,ACL_FLOAT,strides,0,ACL_FORMAT_ND,shape,2,dev);
```

示例为已分配的二维紧密 float 存储。shape=[R,C]，strides=[C,1]，偏移为 0，步长按元素。

**复核**　aclDestroyTensor(t) 销毁描述符。底层调用方分配的 dev 仍由其负责释放。　（片段，关联 cann7）

### aclnn 第一阶段　`acode-phase1`

```cpp
uint64_t bytes=0; aclOpExecutor* exec=nullptr;
aclnnAddGetWorkspaceSize(x,y,alpha,out,&bytes,&exec);
```

此处 x、y、out 是张量描述符，alpha 是标量描述符。首段返回所需 workspace 字节和执行器，先检查返回状态。

**复核**　aclnnAdd 的数学语义为 x+alpha×y。第一段成功仍需下发第二段。　（片段，关联 cann7）

### aclnn 第二阶段　`acode-phase2`

```cpp
void* ws=nullptr;
if(bytes>0) aclrtMalloc(&ws,bytes,ACL_MEM_MALLOC_HUGE_FIRST);
aclnnAdd(ws,bytes,exec,stream);
aclrtSynchronizeStream(stream);
```

只在首段成功后继续，需要空间则先申请并确认成功。即使 bytes=0，也要提交执行器。等待完成才可回收相关缓冲。

**复核**　workspace 属于设备侧临时空间，不计入核函数显式 UB 预算。　（片段，关联 cann7）

### 框架端设备与搬运　`acode-torch`

```python
import torch, torch_npu
x=torch.ones((2,8),device="npu:0")
y=torch.ones_like(x)
z=(x+y).cpu()
```

先跟踪设备、shape 和 dtype，再判断逐项操作及何时复制回主机。导入 torch_npu 注册 NPU 后端。

**复核**　可用 torch.npu.is_available() 检查可用性。当前设备与显式指定的设备号要一致。　（Python，关联 cann7）

## 08　补全、审题与调试

### 代码阅读通用检查表　`acode-read`

```cpp
// N,P,b -> [start,end) -> i,count -> global_j -> out[j]
```

先圈定当前小题要的是每块还是全局、元素还是字节。再读实际循环、地址绑定、出队后的变量与写回位置。仅代入当前题数字。

**复核**　没有指定块号时不要默认 b=0。核函数执行完的数组通常由全部逻辑块共同生成。　（片段，关联 cann3）

### 多选逐条检查　`acode-scope`

```cpp
// claim -> code statement -> condition -> verdict
```

把每个选项拆为对象、动作、次数和限定词。对照实际语句逐项验证。改动题只替换该项指定的行，每项从原程序出发。

**复核**　若解释中出现“无需、只会、相反”，回看选项是不是说“还要、必然、两次”。一句有假就不能判整项真。　（片段，关联 cann3）

### 按上下文补接口　`acode-fill`

```cpp
// CopyIn: AllocTensor -> DataCopy -> EnQue
// Compute: DeQue -> AllocTensor -> op -> EnQue -> FreeTensor
// CopyOut: DeQue -> DataCopy -> FreeTensor
```

看空格左边的对象与右边的实参。返回局部张量且已有生产者选 DeQue，返回空闲缓冲选 AllocTensor，TBuf 取暂存选 Get。

**复核**　严格沿用原变量名、类型、大小写。只填题目要求部分。未知业务算式不能擅自设成 Add。　（片段，关联 cann3）

### 变式与反事实　`acode-modify`

```cpp
// old -> changed statement -> first affected reader
```

先保存原始量，再只修改指定参数，重算依赖它的长度、循环、最后访问和缓冲容量。删同步则找首个可能提前读取的位置。

**复核**　某次运行偶然得到相同值，不能证明改动对所有输入安全。　（片段，关联 cann3）

### 重复偏移错误诊断　`acode-doubleoffset`

```cpp
gx.SetGlobalBuffer(ptr+start,len);
DataCopy(a,gx[i],n);
```

gx[0] 已指到原数组 start。块内 i 从 0 起时直接用 gx[i]。再加 start 会变成 ptr+2×start+i。

**复核**　首块 start=0 时错误可能被掩盖。用任一非零块检查重加后的上界。　（片段，关联 cann3）

### 分配不足与尾段错误　`acode-bufferbug`

```cpp
pipe.InitBuffer(q,2,T*sizeof(float));
DataCopy(a,gx[i],valid);
```

按每次最大读取 n×sizeof(T) 检查单个槽是否够大，独立验证 GM 地址和有效长度。

**复核**　两块小缓冲不能拼成一个足够大的单槽。尾段不能依赖缓冲中残留值。　（片段，关联 cann3）

### 数值题选项绑定　`acode-review`

```cpp
// result = (quantity, value, unit)
```

对齐目标含义和单位，再找唯一相等的候选。只有题目明确允许时才近似。无精确匹配时复核起点、计数、单位和向上取整。

**复核**　把决定答案的等式放在结论前，等式右端的数值必须等于选中的选项。　（片段，关联 cann3）

## 09　组合示例与变式

### 完整连续分块核函数骨架　`acode-full`

```cpp
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void scale(GM_ADDR x,GM_ADDR z,uint32_t n){
  constexpr uint32_t T=64;
  uint32_t L=n/GetBlockNum(), s=GetBlockIdx()*L;
  GlobalTensor<float> a,c;
  a.SetGlobalBuffer((__gm__ float*)x+s,L);
  c.SetGlobalBuffer((__gm__ float*)z+s,L);
  TPipe pipe;
  TQue<TPosition::VECIN,1> qi;
  TQue<TPosition::VECOUT,1> qo;
  pipe.InitBuffer(qi,2,T*4);
  pipe.InitBuffer(qo,2,T*4);
  for(uint32_t i=0;i<L;i+=T){
    auto t=qi.AllocTensor<float>();
    DataCopy(t,a[i],T); qi.EnQue(t);
    auto u=qi.DeQue<float>();
    auto v=qo.AllocTensor<float>();
    Muls(v,u,2.0f,T); qo.EnQue(v); qi.FreeTensor(u);
    auto w=qo.DeQue<float>();
    DataCopy(c[i],w,T); qo.FreeTensor(w);
  }
}
```

示例仅适用 n 可被 P×64 整除、地址对齐。按题意替换算式、输入数量、切分和尾片。

**复核**　Host 直调 scale<<<P,nullptr,stream>>>(dx,dz,n)，随后同步。　（片段，关联 cann3）

### 按整片切分并处理不足一片　`acode-bound`

```cpp
uint32_t K=N/T+(N%T!=0);
uint32_t q=K/P, r=K%P;
uint32_t first=b*q+(b<r?b:r);
uint32_t count=q+(b<r);
for(uint32_t j=0;j<count;++j){
    uint32_t off=(first+j)*T;
    uint32_t valid=N-off<T?N-off:T;
    // CopyIn, Compute, CopyOut using valid
}
```

先求总片数，再将片数按商余分到各块。这里 off 已是全局元素偏移，GM 视图须从全数组首址开始。

**复核**　末片不足 32 字节对齐时按接口要求用 DataCopyPad。　（片段，关联 cann3）

### 两路输出共享一个输入　`acode-reuse`

```cpp
auto x=qi.DeQue<float>();
auto u=qu.AllocTensor<float>();
auto v=qv.AllocTensor<float>();
Abs(u,x,n);
Mul(v,x,x,n);
qu.EnQue(u); qv.EnQue(v);
qi.FreeTensor(x);
```

输入 x 同时供绝对值和平方使用，应在两个消费者都用完后归还。两个输出各有自己的出队、写回和归还。

**复核**　UB 计算分开数三个队列的实际块数。　（片段，关联 cann3）

### 一次数值走查示例　`acode-bench`

```cpp
// 示例 N=960, P=3, T=80, b=1, k=2
// L=320, start=320, i=2*80=160
// out[480:560]
```

示例中第 1 块第 2 片起点为 320＋160＝480，最后一个元素为 559。FP32 相对原首址为 1920 B。

**复核**　若题干直接给 i=160，则用 start+i。示例数字不能代入别的题。　（片段，关联 cann3）

### 行切分和分段搬运　`acode-tilerow`

```cpp
for(uint32_t r=first;r<end;++r){
  for(uint32_t c=0;c<cols;c+=T){
    uint32_t n=cols-c<T?cols-c:T;
    // in: r*sx+c, out: r*sz+c
  }
}
```

先以逻辑行区间决定工作量，再逐行切分有效列。若题干声明 pitch 按字节，先换算元素步长。

**复核**　每行循环 ceil(cols/T) 次，读取与写回跨度各算各的。　（片段，关联 cann3）
