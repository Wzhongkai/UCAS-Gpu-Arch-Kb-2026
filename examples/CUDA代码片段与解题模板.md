# CUDA 编程与代码阅读模板

按课程章节组织。片段中的外部变量由题面提供，代码按正尺寸、索引与算术未溢出、设备支持相应功能的条件阅读。反例、示意和公式仅用于分析。各完整核函数末尾附启动配置，Host 示例与 vadd 核函数配套。

可回查 [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)、[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) 与 [cuBLAS 文档](https://docs.nvidia.com/cuda/cublas/index.html)。按实际工具链核对 API 版本和硬件要求。

## 目录

- 01　编译、函数和运行时

- 02　线程组织、循环与分工

- 03　存储、同步与 warp 协作

- 04　矩阵布局、访存和转置

- 05　矩阵乘、Tensor Core 与分块

- 06　卷积、Stencil 与边界

- 07　归约、扫描、直方图与原子

- 08　流、事件、内存迁移和并发

- 09　数值精度与性能模型

- 10　CUDA 库、跨设备与存储系统

- 11　常用完整核函数

- 12　Host 组合、程序阅读与架构对照

- 13　基础运算对照与扩展

## 01　编译、函数和运行时

### 从 .cu 到可执行文件　`cuplan-nvcc`

```sh
nvcc -O2 -lineinfo -arch=sm_80 demo.cu -o demo
```

nvcc 协调设备编译与主机编译。示例目标为 sm_80，按实际设备和工具链选择。

**复核**　核函数启动语法需要 CUDA 编译前端。生成可执行程序还需 Host 入口。　（命令，关联 c1-11）

### 虚拟指令与机器码　`cuplan-ptx`

```sh
nvcc -ptx kernel.cu -o kernel.ptx
ptxas -arch=sm_80 kernel.ptx -o kernel.cubin
```

PTX 为中间指令，ptxas 面向指定架构生成机器码。驱动也可对兼容 PTX 做 JIT。

**复核**　统计源码运算次数时不能直接等同于 SASS 指令数。　（命令，关联 c1-10）

### 资源和反汇编检查　`cuplan-inspect`

```sh
nvcc -arch=sm_80 -Xptxas=-v -cubin k.cu -o k.cubin
nvdisasm k.cubin
cuobjdump --dump-sass k.cubin
```

先确认生成的是主机程序还是设备对象，再选查看工具。报告中的寄存器数通常按线程给出。

**复核**　静态代码行数不包含循环和各路径的动态执行次数。　（命令，关联 c4-18）

### 函数修饰符与调用端　`cuplan-fun`

```cpp
__host__ __device__ inline float sq(float x){ return x*x; }
__global__ void kernel(float* y){ y[threadIdx.x]=sq(2.f); }
```

__host__ 在主机执行，__device__ 在设备执行，二者并用生成两套版本。__global__ 入口返回 void，用启动配置调用。

**复核**　此例只启动一个块。__shared__ 与 __constant__ 限定存储空间。　（片段，关联 c1-25）

### 启动参数的四个槽位　`cuplan-launch`

```cpp
kernel<<<grid,block,bytes,stream>>>(args);
```

依次为网格块数、每块线程形状、每块动态共享内存字节、流。后两个可省略。参数列表按入口声明顺序传值。

**复核**　第三项不含静态共享数组，第二项也不是全网格线程数。　（片段，关联 c1-27）

### 分配与释放设备数组　`cuplan-alloc`

```cpp
float* d=nullptr;
size_t bytes=size_t(n)*sizeof(*d);
cudaMalloc((void**)&d,bytes);
// 等待最后一次使用完成
cudaFree(d);
```

第一项提供写回设备地址的位置，大小按字节。先把乘法提升到能容纳结果的类型。

**复核**　sizeof(d) 是指针大小。分配不会自动清零。　（片段，关联 c1-22）

### 主机与设备同步拷贝　`cuplan-memcpy`

```cpp
cudaMemcpy(d,h,n*sizeof(float),cudaMemcpyHostToDevice);
cudaMemcpy(h,d,n*sizeof(float),cudaMemcpyDeviceToHost);
```

顺序为目的、源、字节数、方向。先写出数据从哪到哪，再对照实参。

**复核**　DeviceToDevice 是设备到设备。同步和阻塞语义还取决于内存类型和方向。　（片段，关联 c1-23）

### 切片复制与指针单位　`cuplan-slice`

```cpp
cudaMemcpy(h,d+first,(end-first)*sizeof(*d),cudaMemcpyDeviceToHost);
```

复制 [first,end)。类型化指针先按元素偏移，第三项才换算字节。

**复核**　最后复制 end−1。先确认 first≤end 且两端空间足够。　（片段，关联 c1-23）

### 按字节初始化　`cuplan-memset`

```cpp
cudaMemset(hist,0,bins*sizeof(unsigned));
```

第二参数按字节重复填写。对普通整数数组可用零初始化计数器。

**复核**　值填 1 时，一个四字节 int 的位模式为 0x01010101。　（片段，关联 c1-22）

### 区分启动和执行错误　`cuplan-error`

```cpp
k<<<g,b>>>(p);
cudaError_t launch=cudaGetLastError();
cudaError_t done=cudaDeviceSynchronize();
```

检查每次 API 返回值。在无此前残留错误的前提下，先查启动，再观察同步时报告的执行错误。可用 cudaGetErrorString 打印。

**复核**　GetLastError 读取并清除最后的错误状态，Peek 不清除。成功提交不保证执行成功。　（片段，关联 c1-24）

### 设备特性与资源限制　`cuplan-props`

```cpp
cudaDeviceProp p{};
cudaGetDeviceProperties(&p,device);
int sms=p.multiProcessorCount;
```

分别看每块线程上限、每 SM 线程上限、每维限制、共享容量和 warpSize。

**复核**　满足总线程数限制仍需逐维、按资源检查。SM 数不是线程块总数。　（片段，关联 c1-21）

### 只读指针与别名　`cuplan-qual`

```cpp
__global__ void copy1(const float* __restrict__ a,float* __restrict__ b,int n);
```

const 限制通过该指针写入。restrict 承诺适当的不别名条件，可帮助优化。

**复核**　const 指针指向的数据未必位于 __constant__ 空间。调用者仍须满足别名约束。　（片段，关联 c1-35）

## 02　线程组织、循环与分工

### 一维全局线程号　`cuplan-id`

```cpp
int t=threadIdx.x;
int i=blockIdx.x*blockDim.x+t;
```

块 b 的起点是 b×B，全局编号 i=bB+t。反向由 i/B 整除得块号，i%B 得线程号。

**复核**　块号和线程号都从 0 算。线程编号只有在相应映射下才等于元素下标。　（片段，关联 c1-26）

### 整除上取整和最小网格　`cuplan-ceil`

```cpp
int grid=n/B+(n%B!=0);
// 也可用 (n+B-1)/B，需保证加法不溢出
```

非负整数除法丢弃余数。(n+B−1)/B 已经实现向上取整，最后一步只做整数除法，不能再 ceil 一次。

**复核**　核对 (grid−1)B<n≤grid×B。n=0 时 Host 应跳过零网格启动。　（片段，关联 c1-27）

### 网格步长循环　`cuplan-stride`

```cpp
int t=blockIdx.x*blockDim.x+threadIdx.x;
int step=blockDim.x*gridDim.x;
for(int i=t;i<n;i+=step) y[i]=x[i];
```

线程 t 访问 t+k×step<n 的项。n=q×step+r 时前 r 个线程各做 q+1 项，其余各 q 项。

**复核**　若 t≥n 则没有写入。末下标是 t+(次数−1)×step，不要越过 n−1。　（片段，关联 c1-26）

### 数循环体实际执行次数　`cuplan-count`

```cpp
for(int j=lo;j<hi;j+=s){ dst[j]=src[j]; }
```

s>0 且无提前退出时，lo≥hi 则零次。否则执行 1+整数商 (hi−1−lo)/s 次。每次循环一次写才可直接用它当写入次数。

**复核**　若有内层条件先过滤；若问每块还需对线程求和。把 < 换为 ≤ 时上界要改。　（片段，关联 c1-26）

### 每线程处理相邻两项　`cuplan-adjacent`

```cpp
int j=2*(blockIdx.x*blockDim.x+threadIdx.x);
if(j<n) z[j]=x[j]+y[j];
if(j+1<n) z[j+1]=x[j+1]+y[j+1];
```

每块最多覆盖 2B 项。同一条标量读取指令中，相邻线程元素步长为 2。

**复核**　奇数长度单独检查第二项。两个标量读取和一次向量读取的事务可能不同。　（片段，关联 c1-28）

### 分轮读相邻地址　`cuplan-striped`

```cpp
int base=blockIdx.x*(K*blockDim.x)+threadIdx.x;
for(int r=0;r<K;r++){ int j=base+r*blockDim.x; if(j<n) out[j]=a[j]; }
```

块号 b、线程 t、第 r 轮访问 bKB+t+rB。固定 r 时相邻线程读相邻元素。

**复核**　K 是每线程最大工作量。轮间跨度是块宽，块间跨度是 K 倍块宽。　（片段，关联 c1-28）

### 二维图像网格　`cuplan-xy`

```cpp
dim3 block(BX,BY);
dim3 grid((W+BX-1)/BX,(H+BY-1)/BY);
```

x 对应列，y 对应行。分别向上取整得 nx 和 ny，块数 nx×ny，启动线程数 nx×ny×BX×BY。

**复核**　分子加了块宽减一，除法直接取整数商。宽高各自补齐后再相乘。　（片段，关联 c1-29）

### 三维线性化　`cuplan-xyz`

```cpp
int t=threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z);
int b=blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z);
```

x 最快，接着 y、z。反查 x=t%Bx，y=(t/Bx)%By，z=t/(BxBy)。块号和线程号各用各自维度。

**复核**　按块优先拼接与把整张三维数据按行展平是两种编号。　（片段，关联 c2-1）

### 角块与有效写回线程数　`cuplan-corner`

```cpp
int x=blockIdx.x*blockDim.x+threadIdx.x;
int y=blockIdx.y*blockDim.y+threadIdx.y;
if(x<W && y<H) out[y*W+x]=v;
```

块 (bx,by) 有效列 clamp(W−bxBx,0,Bx)，有效行 clamp(H−byBy,0,By)。两者相乘为一次一像素时的有效线程数。

**复核**　末块原点是块号乘块大小。下标为 0 到剩余量减一，个数是剩余量。　（片段，关联 c2-5）

### 尾块与总闲置线程　`cuplan-tail`

```cpp
if(i>=n) return;
out[i]=in[i];
```

一维单元素映射，最后一块有效数为 n−(grid−1)B，网格多启动 grid×B−n 个线程。仅最小非空网格可直接套最后一块公式。

**复核**　n 整除 B 时末块是满块。后面存在协作装入或屏障时，先检查提前退出是否合法。　（片段，关联 c1-27）

### warp 数与尾部槽位　`cuplan-warp`

```cpp
int warp=t/warpSize;
int lane=t%warpSize;
```

t 用块内线性号。每块 ceil(B/warpSize) 个 warp，总数乘块数，多个块的尾部不拼接。

**复核**　某一时刻的驻留 warp 数与全部启动的 warp 数分开统计。　（片段，关联 c1-32）

### 按 warp 统计分歧　`cuplan-diverge`

```cpp
bool keep=(x<W && y<H);
if(keep) out[y*W+x]=v;
```

将块内编号按每 32 项分组，对每个实际线程算布尔值。仅真假混合的组计为分歧。统计右边和底边时角块只算一次。

**复核**　全假 warp 无分歧。空 lane 不产生反向分支。谓词化后机器行为另看实际指令。　（片段，关联 c2-2）

### 一个 warp 覆盖的局部行　`cuplan-rows`

```cpp
int tid=threadIdx.y*blockDim.x+threadIdx.x;
int lane=tid%32;
```

第 w 个 warp 覆盖线性区间 [32w,min(32w+32,B))。两端实际编号分别整除块宽，末行减首行再加一。

**复核**　块宽不是 32 的倍数时，同一 warp 可能横跨多行。　（片段，关联 c2-1）

### 嵌套分支与活跃掩码　`cuplan-nested`

```cpp
if(t<limit){ if(t%k==r) out[t]=v; }
```

先求外层有效集，再与内层条件交集。else 是相对于进入该层的线程集合取补集。

**复核**　数写回线程时按最终条件计数，不能把两条嵌套路径的数量相加。　（片段，关联 c3-19）

### 统计范围与调用层次　`cuplan-scope`

```cpp
if(threadIdx.x==0) partial[blockIdx.x]=sum;
```

先限定一次指令、每线程、每块还是全网格。总次数为各块各线程在所有迭代中实际满足条件的次数之和。

**复核**　一维块中 t==0 每块一次。二维块中仅检查 x==0 会留下每行一个线程。　（片段，关联 c1-33）

## 03　存储、同步与 warp 协作

### 地址空间和生命周期　`cuplan-spaces`

```cpp
float acc=0;
__shared__ float tile[256];
tile[threadIdx.x]=src[i];
```

acc 逻辑上线程私有，可在寄存器中或溢出到 local。tile 由同一块线程共享。设备全局分配可在核函数间保留。

**复核**　local 名称不保证片上存储。不同块的同名共享数组互相独立。　（片段，关联 c1-35）

### 静态共享数组占用　`cuplan-static`

```cpp
__shared__ float a[R][C];
__shared__ int hist[K];
```

单块显式字节按数组各维相乘，再乘元素大小并求和。逻辑实例数等于执行的块数。

**复核**　未填充时按实际声明维数。驻留容量只乘同时驻留块，不乘每块线程数。　（片段，关联 c1-36）

### 动态共享空间切分　`cuplan-dynamic`

```cpp
extern __shared__ float storage[];
float* a=storage;
float* b=storage+n;
```

Host 第三个启动配置需为每块预留足量字节。两个长度 n 的 float 区至少 2n×4 B。

**复核**　多个 extern shared 名称不会让运行时自动分配互相独立的动态区，异种类型还要考虑对齐。　（片段，关联 c1-39）

### 常量存储与滤波模板　`cuplan-const`

```cpp
__constant__ float coeff[25];
// Host 初始化
cudaMemcpyToSymbol(coeff,h,25*sizeof(float));
```

适合同一 warp 在一轮中读取同一系数。不同地址数量增加会使同一指令的常量读取拆分。

**复核**　设备核函数读常量符号，Host 按字节复制。常量内存和 const 指针区别开。　（片段，关联 c2-18）

### 块级屏障与条件路径　`cuplan-barrier`

```cpp
s[t]=i<n?x[i]:0;
__syncthreads();
if(i<n) y[i]=s[t];
```

让协作线程先写有效值或单位元，再在公共路径执行块级屏障。屏障保证所需先前写入对块内参与者可见。

**复核**　不要让部分仍在执行的线程跳过同一屏障。无输出线程也可能肩负输入装入。　（片段，关联 c1-42）

### 复用同一共享区的两次同步　`cuplan-reuse`

```cpp
for(int k=0;k<K;k++){ load(k); __syncthreads(); use(k); __syncthreads(); }
```

第一道屏障避免读未装完的数据，第二道防止下一轮写入覆盖慢线程仍在读的当前片。

**复核**　删屏障要找是否存在跨线程依赖和共享区复用，不能只看语句先后。　（片段，关联 c1-38）

### 内存栅栏和执行屏障　`cuplan-fence`

```cpp
out[i]=v;
__threadfence();
```

栅栏约束调用线程的内存操作顺序。块间交接还需正确的原子同步协议、作用域和可见性条件。

**复核**　不能把它当成等待全网格到达的屏障。普通多阶段算法可拆为同流两个核函数。　（片段，关联 c1-33）

### warp 内显式同步　`cuplan-warp_sync`

```cpp
unsigned mask=__activemask();
s[t]=x[i];
__syncwarp(mask);
```

相互依赖的参与 lane 要用一致有效掩码并都到达相应同步。示例在共同路径取掩码，后续只依赖掩码中的写者。

**复核**　不能靠历史锁步假设保证数据交换。掩码不得遗漏依赖线程。　（片段，关联 c3-22）

### 投票、掩码和活跃数　`cuplan-ballot`

```cpp
unsigned bits=__ballot_sync(mask,cond);
int n=__popc(bits);
```

mask 标明参与投票的线程，结果中置位的 lane 满足 cond。popc 数置位数。

**复核**　所有被命名且尚未退出的参与线程必须按协议调用。输入掩码与投票结果不同。　（片段，关联 c1-14）

### warp shuffle 归约　`cuplan-shuffle`

```cpp
for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
```

示例要求完整 32 lane 共同调用，最终由 lane 0 取和。逐级合并距离为 16、8、4、2、1 的伙伴。

**复核**　部分 warp 不能直接照抄全掩码。跨 warp 汇总还需共享区和同步等机制。　（片段，关联 c4-17）

### 协作组与分组屏障　`cuplan-group`

```cpp
auto block=cooperative_groups::this_thread_block();
auto tile=cooperative_groups::tiled_partition<32>(block);
tile.sync();
```

按组的 thread_rank 和 size 判断职责。示例块大小为 32 的倍数，由整个父组一起构造分组。

**复核**　tile.sync 只覆盖该子组。网格级同步需要额外的协作启动能力和配置。　（片段，关联 c3-21）

### 自旋等待和调度进度　`cuplan-spin`

```text
while(atomicCAS(lock,0,1)!=0){}
// 仅作风险分析，省略发布和解锁
```

考虑同一 warp 中成功线程能否离开循环、其他块能否得到调度、数据发布是否有正确的内存顺序。

**复核**　传统 SIMT 下等待路径可能阻塞持锁者。原子抢锁本身不能提供完整临界区协议。　（反例，关联 c3-20）

## 04　矩阵布局、访存和转置

### 行主序与列主序寻址　`cuplan-layout`

```cpp
int rowMajor=r*ldRow+c;
int colMajor=c*ldCol+r;
```

按元素计，行主序跨行乘实际行跨度，列主序跨列乘实际列跨度。紧密布局分别取列数和行数。

**复核**　字节偏移最后才乘 sizeof(T)。有填充时不能将有效宽度直接当跨度。　（片段，关联 c1-30）

### 带字节行距的矩阵　`cuplan-pitch`

```cpp
size_t pitch; float* d;
cudaMallocPitch((void**)&d,&pitch,W*sizeof(float),H);
float* row=(float*)((char*)d+r*pitch);
```

cudaMallocPitch 返回字节行距。若核函数是 src[row*srcPitch+col]，要看实参是否已换成元素数。

**复核**　cudaMemcpy2D 的宽度与两个 pitch 以字节计，高度是行数。不要把字节数直接加到 float* 上。　（片段，关联 c1-30）

### 矩形裁剪和水平翻转　`cuplan-roi`

```cpp
int sx=left+width-1-col,sy=top+row;
dst[row*dp+col]=src[sy*sp+sx];
```

先代输出坐标求源坐标，再按各自的真实行距计算下标。相邻有效列向右一步，源列减一、目标列加一，行号不变。

**复核**　只写有效矩形，行末填充保持原初值。width−1−col 中别漏减一。　（片段，关联 c1-31）

### 固定其他变量看相邻地址差　`cuplan-diff`

```cpp
int s0=r*ld+(W-1-c);
int s1=r*ld+(W-1-(c+1));
```

固定同一行，只把 c 改成 c+1，分别计算两个地址的差。若差为 ±1，两次访问在元素地址上相邻。

**复核**　别同时改变 row 和 col。地址递减同样可能覆盖连续段。　（片段，关联 c4-19）

### 矩阵转置与行列交换　`cuplan-transpose`

```cpp
if(r<H && c<W) out[c*H+r]=in[r*W+c];
```

输入下标 i 先解 r=i/W、c=i%W，输出形状为 W 行 H 列。紧密输出线性下标为 c×H+r。

**复核**　非方阵的输出行宽等于输入高度。不能沿用输入宽度。　（片段，关联 c4-19）

### 转置核的分轮装载　`cuplan-transwarp`

```cpp
for(int j=0;j<TILE;j+=ROWS) tile[ty+j][tx]=a[(y+j)*W+x];
__syncthreads();
for(int j=0;j<TILE;j+=ROWS) b[(by+j)*H+bx]=tile[tx][ty+j];
```

假设完整方块且 ROWS 整除 TILE。每线程两段循环各跑 TILE/ROWS 次，写回次数只看第二段。写回前交换块坐标。

**复核**　若存在边界谓词，要分别数通过谓词的迭代。两次循环不能合并成一次写。　（片段，关联 c4-3）

### 按访存指令看地址集合　`cuplan-coalesce`

```cpp
float a0=A[row*ld+k];
float b0=B[k*N+col];
```

若 warp 内仅 col 连续变化，A 同址，B 连续。先固定单条动态指令与活跃线程，再列各 lane 地址集合。

**复核**　相邻线程读同一地址可能广播或合并，但不同有效字节只有一份。缓存命中另算。　（片段，关联 c2-9）

### 未对齐读取跨段数　`cuplan-segments`

```cpp
int first=byteStart/S;
int last=(byteStart+len-1)/S;
```

连续非空字节区间跨对齐 S 字节段数=last−first+1。先把 float 下标换成字节。

**复核**　若地址不连续，用实际访问的段号去重，不能总数包围区间。　（片段，关联 c2-8）

### 步长和 bank 冲突度　`cuplan-stridebank`

```cpp
float v=s[base+step*lane];
```

按 32 个 bank、4 B 字、一个完整 warp、每线程一个不同字的模型，bank=字下标%32，正整数步长时冲突度 gcd(step,32)。

**复核**　有同址、部分活跃、宽访问或拆分时，分子请求按 bank 统计不同字的最大数。　（片段，关联 c4-2）

### 填充一列消除转置冲突　`cuplan-pad`

```cpp
__shared__ float buf[32][33];
float v=buf[threadIdx.x][j];
```

固定 j，行号按 lane 增加，字步长 33 模 32 为 1。若跨度是 32，则同 bank 的 32 个不同字发生冲突。

**复核**　显式容量按 32×33×4 算。列填充改变物理行距，逻辑 tile 仍为 32×32。　（片段，关联 c4-3）

### 同址广播和不同字　`cuplan-broadcast`

```cpp
float v=s[4*(lane%16)];
```

按 bank 分组，每组把相同的读地址去重，再取最大组大小。全体读同一个字时可广播。

**复核**　同址非原子写入的竞争不能用读广播解释。　（片段，关联 c4-4）

### 宽向量访问拆分　`cuplan-wide`

```cpp
float4 v=reinterpret_cast<const float4*>(p)[i];
```

每个 float4 有 16 B，要求自然对齐且空间足够。按题设的每次请求上限分组，逐组核算 bank 或扇区。

**复核**　跨不同子请求的相同 bank 编号不能直接累加成一路冲突。　（片段，关联 c4-5）

### DRAM 突发与有效利用率　`cuplan-burst`

```text
// requested = distinct useful bytes
// moved = number_of_bursts * burst_size
```

按题设对齐与突发长度，统计被访问的突发集合。有效字节利用率为不同有效字节除以实际传输字节。

**复核**　缓存层事务和 DRAM 事务分开。重复读取同一元素的请求数不等于独立数据量。　（公式，关联 c2-7）

## 05　矩阵乘、Tensor Core 与分块

### 单线程单输出点积　`cuplan-naive`

```cpp
float sum=0;
for(int k=0;k<K;k++) sum+=a[r*K+k]*b[k*N+c];
out[r*N+c]=sum;
```

A[M,K] 和 B[K,N] 生成 C[M,N]。固定 r,c，公共维 k 同时走 A 的列和 B 的行。

**复核**　每输出 K 次乘法。若从 0 做 K 次 FMA，常按 2K FLOP 计。　（片段，关联 c1-34）

### 分别核对 A 装入、B 装入与 C 写回　`cuplan-loadA`

```cpp
sa[y][x]=(r<M && p+x<K)?a[r*K+p+x]:0;
sb[y][x]=(p+y<K && c<N)?b[(p+y)*N+c]:0;
```

设本块有效行 R、有效列 C、该轮 K 有效数 D。标准方块一次装一个元素，A 有效装入 R×D，B 为 D×C，最终写回 R×C。

**复核**　输出列越界的线程仍可能加载 A，输出行越界的线程仍可能加载 B。　（片段，关联 c2-6）

### K 方向补齐与实际乘法次数　`cuplan-gemmloop`

```cpp
for(int p=0;p<K;p+=T){ /* fixed T products after zero fill */ }
```

轮数为 ceil(K/T)。内层固定 T 次时实际每线程乘法数为轮数×T。数学有效乘积数只有 K。

**复核**　若内层用 min(T,K−p) 则按实际循环数。注意外层是否让越界线程也计算。　（片段，关联 c1-41）

### 矩形输入块容量与复用　`cuplan-reuseAB`

```cpp
__shared__ float aTile[BM][BK];
__shared__ float bTile[BK][BN];
```

一轮读 BM×BK+BK×BN 个元素，做 2×BM×BN×BK FLOP。每个 A 元素供 BN 个输出使用，每个 B 元素供 BM 个输出。

**复核**　若计算整次核函数流量还要考虑输出写回、βC 的读取、缓存和尾部。　（片段，关联 c1-37）

### 寄存器分块与多输出　`cuplan-outreg`

```cpp
float v[2]={};
for(int k=0;k<K;k++){ float a0=A[r*K+k]; v[0]+=a0*B[k*N+c]; v[1]+=a0*B[k*N+c+1]; }
```

示例一行两列，要求 c+1<N。读取一次 A，更新两个独立累加器。按每线程实际负责的输出数重新计算网格。

**复核**　局部数组可能增加寄存器压力，最后一列需掩码或单独处理。　（片段，关联 c1-37）

### WMMA fragment 与协作加载　`cuplan-wmma`

```cpp
using namespace nvcuda;
wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
wmma::load_matrix_sync(a,A,lda);
```

fragment 由一个 warp 的线程共同持有，lda 按元素计。形状、类型、布局、地址和步长须符合支持条件。

**复核**　不能假设每个 lane 固定持有数学矩阵的一整行。　（片段，关联 c1-18）

### 矩阵乘加与累加片　`cuplan-mma`

```cpp
wmma::fill_fragment(acc,0.0f);
wmma::mma_sync(acc,a,b,acc);
wmma::store_matrix_sync(C,acc,ldc,wmma::mem_row_major);
```

一次调用按指定 fragment 形状执行协作乘加。先初始化累加器，再沿 K 分块重复乘加，最后写回。

**复核**　按逻辑 tile 计算调用数。真实硬件指令数量受目标架构和编译器降低方式影响。　（片段，关联 c1-17）

### WMMA 边界与条件一致性　`cuplan-wmask`

```cpp
if(warpTileValid){ wmma::mma_sync(acc,a,b,acc); }
```

只有当整个 warp 的调用路径一致且参数满足集体调用要求时才可这样保护。尾部可先载入合法的补零矩阵片。

**复核**　不要给部分 lane 提前 return 后再让其余 lane 调 WMMA。　（片段，关联 c1-19）

### 输入精度和累加精度　`cuplan-tf32`

```cpp
float input=__half2float(h);
acc=fmaf(input,y,acc);
```

区分原始存储类型、乘法输入有效精度、累加类型和最终写回类型。示例是 half 转 float 再乘加。

**复核**　提升累加精度不能还原输入已经丢失的精度。示例本身不保证生成 Tensor Core 指令。　（片段，关联 c1-20）

## 06　卷积、Stencil 与边界

### 一维卷积与互相关　`cuplan-conv1`

```cpp
for(int j=0;j<K;++j) acc+=x[i+j-R]*w[j];
```

假定窗口在界内，代码按原顺序点乘是互相关。数学卷积将权重改为 w[K−1−j]。

**复核**　左右对称的核翻转前后等价。若试题明确给公式，按公式判定。　（片段，关联 c2-11）

### 单位脉冲与平移方向　`cuplan-shift`

```cpp
y[i]=x[i+delta];
```

若输出 i 读输入 i+delta，则原输入位置 j 上的峰出现在 j−delta。delta 为正时向左移。

**复核**　索引读取方向和图形移动方向相反。边界另按填充值处理。　（片段，关联 c2-12）

### 中心差分与平滑　`cuplan-diff1`

```cpp
y[i]=(x[i+1]-x[i-1])/(2.0f*h);
```

先取右减左，再除两点物理间距 2h。滤波常量输入的内部响应等于输入乘权重和。

**复核**　权重和为零会消去常量项。滤波加权和不一定有除法。　（片段，关联 c2-13）

### 一维光环与越界补零　`cuplan-halo`

```cpp
for(int s=t;s<B+2*R;s+=B){ int p=base+s-R; tile[s]=(p>=0 && p<n)?x[p]:0; }
```

共享区长 B+2R，范围 [base−R,base+B+R)。与 [0,n) 求交得有效输入个数，其余赋零。

**复核**　输出无效的线程也能帮助装入。每个槽恰有一个负责线程 s%B。　（片段，关联 c2-14）

### 协作装入与二次装入　`cuplan-haloload`

```cpp
for(int s=t;s<L;s+=B) load(s);
```

设 L=qB+r，t<r 的线程各多装一次。第二次局部槽为 t+B，再按代码将槽映射回原输入。相邻步长一的完整输出块共享 2R 个输入位置。

**复核**　区分装入次数、实际访问原数组次数和写共享区次数。　（片段，关联 c2-16）

### 二维窗口与边缘均值　`cuplan-win`

```cpp
int y0=max(0,r-R), y1=min(H,r+R+1);
int x0=max(0,c-R), x1=min(W,c+R+1);
```

有效样本为 (y1−y0)(x1−x0)。若只按图内样本归一化则除以此数，固定补零均值仍除整窗面积。

**复核**　要看分母取自计数器还是常量。跳过越界乘法会改变执行次数。　（片段，关联 c2-15）

### 输出块反推输入包围尺寸　`cuplan-conv2`

```cpp
int extent=(out-1)*stride+(kernel-1)*dilation+1;
```

每一维独立计算。单位步长且无空洞时输入长度为 out+kernel−1。二维面积是高宽相乘。

**复核**　间隔和空洞可能留下未访问位置，包围矩形面积与不同采样点数量分开。　（片段，关联 c2-16）

### 按输入块启动与输出条件　`cuplan-inout`

```cpp
int ox=tx-R,oy=ty-R;
if(ox>=0 && ox<OW && oy>=0 && oy<OH) write(ox,oy);
```

若每线程负责一处输入，先数装入线程。只有中心输出区域写回。分歧要按实际线性 warp 逐组看。

**复核**　最外围线程参与装入并不意味着它也生成一个输出。　（片段，关联 c2-17）

### 卷积输入平均复用次数　`cuplan-convreuse`

```text
// useCount = OH*OW*KH*KW
// mean = useCount / distinctInputs
```

内部区域每个输出用 KH×KW 项，平均复用等于总乘法数除以加载的不同输入位置数。

**复核**　平均数可为小数。若跳零、分通道或重复装入，先重算分子和分母。　（公式，关联 c2-19）

### 三维 stencil 与面邻居　`cuplan-stencil`

```cpp
int i=(z*H+y)*W+x;
float s=a[i-1]+a[i+1]+a[i-W]+a[i+W]+a[i-H*W]+a[i+H*W];
```

在内部点，x、y、z 的元素跨度分别为 1、W、H×W。加中心为七点模板。完整立方卷积还包括棱角。

**复核**　七点模板的不同输入位置与完整包围盒体积不相等。　（片段，关联 c2-20）

### 可分离滤波　`cuplan-separable`

```cpp
rowFilter<<<g,b,0,s>>>(x,tmp);
colFilter<<<g,b,0,s>>>(tmp,y);
```

仅当核可由两个一维向量外积表示时，内部每输出从 K² 个乘积降到两遍合计约 2K 个乘积。

**复核**　要计临时图的读写，核间顺序由同流保证，边界定义需对应。　（片段，关联 c2-19）

## 07　归约、扫描、直方图与原子

### 每线程先加载两项　`cuplan-pair`

```cpp
int i=2*B*blockIdx.x+t;
int v=(i<n?x[i]:0)+(i+B<n?x[i+B]:0);
```

块覆盖最多 2B 项。令 R=clamp(n−2Bb,0,2B)，双读线程数为 max(0,R−B)，单读线程数为 R−2×双读数。

**复核**　树形归约前手动合并两项的加法与共享归约循环内的加法分开。　（片段，关联 c4-17）

### 折半归约的轮数和块内加法数　`cuplan-reduce`

```cpp
for(int d=B/2;d>0;d>>=1){ if(t<d) s[t]+=s[t+d]; __syncthreads(); }
```

B 是 2 的幂。第 k 轮有 B/2^k 个线程各加一次。整个块执行 B/2+B/4+…+1=B−1 次加法。循环轮数为 log2(B)。

**复核**　线程 0 每轮都参加，其次数恰等于轮数。尾块先补零再执行固定树时，循环次数不变。　（片段，关联 c4-17）

### 归约每轮的活跃 warp　`cuplan-reducediv`

```cpp
if(t<d) s[t]+=s[t+d];
```

当前轮有 d 个活跃线程，完整 warp 数为 d/32 的整数商。若 d%32 非零且该 warp 还有实际不满足条件的线程，则有一个混合 warp。

**复核**　d 为 32 时恰一个完整 warp，d 为 16 时完整块中的首 warp 仅一半活跃。　（片段，关联 c4-17）

### 交错归约与顺序归约　`cuplan-interleave`

```cpp
if(t%(2*s)==0 && t+s<B) a[t]+=a[t+s];
```

列出相隔 2s 的活跃编号，按 warp 分组看真假。顺序折半归约将活跃线程集中到前缀，减少早期的混合 warp。

**复核**　总加法相同不代表分歧、共享冲突或吞吐相同。　（片段，关联 c4-17）

### 分块部分和与最终合并　`cuplan-partial`

```cpp
if(t==0) part[blockIdx.x]=s[0];
```

本次网格只写每块一个部分和。若每块覆盖 L 个全为 1 的输入，第 b 个部分和为 clamp(n−bL,0,L)。全部部分和再相加得到总和。

**复核**　全局部分和数组长度至少是该维的块数。块级屏障不合并不同块的值。　（片段，关联 c1-33）

### 原子加的返回值和最终值　`cuplan-atomic`

```cpp
int slot=atomicAdd(counter,1);
out[slot]=value;
```

在容量充足且无溢出时，原子加返回更新前的值，各参与者得到不同位置。最终计数为初值加成功更新数。

**复核**　不能由 threadIdx 顺序确定谁先取得某个槽。原子更新不自动同步其他地址。　（片段，关联 c4-13）

### 按余数统计直方图　`cuplan-hist`

```cpp
int bin=x[i]%K;
atomicAdd(&hist[bin],1u);
```

若 x[i]=i 且完整处理 [0,n)，每个桶先有 n/K 的整数商项，编号小于 n%K 的桶再加 1。

**复核**　核函数结束的 hist 是所有块贡献之和，不能只取一个线程或一个块的贡献。检查是否先清零。　（片段，关联 c4-13）

### 两级直方图的全局原子次数　`cuplan-histglobal`

```cpp
if(t<K && local[t]!=0) atomicAdd(&hist[t],local[t]);
```

一维块至少 K 线程，且每桶由一个线程汇总。全局调用次数等于逐块非空桶数相加。若每块所有桶均非空，结果为 G×K。

**复核**　局部每元素一次与全局每非空桶一次分开统计。若去掉非零条件，空桶也调用一次。　（片段，关联 c4-13）

### 两道屏障与局部桶竞争　`cuplan-histshared`

```cpp
if(t<K) local[t]=0;
__syncthreads();
if(i<n) atomicAdd(&local[x[i]%K],1u);
__syncthreads();
```

第一道保证清零已完成，第二道保证局部累加结束再汇总。同一桶有多个写者时，普通读改写会丢更新。

**复核**　块内共享数组各有一份。不同块同时更新全局桶仍需保护。　（片段，关联 c4-13）

### 前缀扫描　`cuplan-scan`

```cpp
for(int d=1;d<B;d*=2){ int a=t>=d?s[t-d]:0; __syncthreads(); s[t]+=a; __syncthreads(); }
```

以单块共享数组已初始化并同步为前提。每轮先保存旧值再更新，得到包含自己的前缀。排他前缀可右移一位并补零。

**复核**　求和归约只要一个总和，扫描保留各位置的累积结果。多个块还要补上块前缀。　（片段，关联 c4-17）

## 08　流、事件、内存迁移和并发

### 流内顺序与流间并发　`cuplan-stream`

```cpp
cudaStream_t s;
cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking);
f<<<g,b,0,s>>>(x);
h<<<g,b,0,s>>>(x,y);
```

同流按提交顺序排队。不同独立流可并发，是否重叠取决于依赖、硬件和资源。最后按需等待和销毁。

**复核**　NonBlocking 涉及与传统默认流的隐式同步，不能推导所有操作都对 Host 非阻塞。　（片段，关联 c2-27）

### 事件产生与等待方向　`cuplan-events`

```cpp
produce<<<g,b,0,a>>>(x);
cudaEventRecord(ready,a);
cudaStreamWaitEvent(b,ready,0);
consume<<<g,b,0,b>>>(x);
```

先记录事件于写数据的流，再让读数据的流在读之前等待该事件。只约束记录前和等待后的相应任务。

**复核**　事件记录过早无法覆盖后面的写。把等待放到读取之后也无法修复已发生的竞争。　（片段，关联 c2-29）

### 跨流最早开始与结束时间　`cuplan-timeline`

```text
// finish(v) = duration(v) + max(finish(parent))
```

按每条流串起相邻任务，再加事件从记录到等待的边。资源充足时每个节点最早开始取所有前驱结束时间的最大值。

**复核**　把等待移到更早位置会约束更多任务。问题若问 Host 返回，只沿 Host 真正等待的路径算。　（公式，关联 c2-28）

### Host 等待范围　`cuplan-sync`

```cpp
cudaEventRecord(e,s);
cudaEventSynchronize(e);
cudaStreamSynchronize(s);
cudaDeviceSynchronize();
```

分别等待事件记录点、指定流先前工作、当前设备对应上下文先前工作。Query 只查询状态。

**复核**　等待消费者流可能传递等待其依赖的生产者任务，但不自动覆盖另一流记录点之后的所有任务。　（片段，关联 c2-29）

### CUDA 事件计时　`cuplan-timer`

```cpp
cudaEventRecord(begin,s);
k<<<g,b,0,s>>>(d);
cudaEventRecord(end,s);
cudaEventSynchronize(end);
cudaEventElapsedTime(&ms,begin,end);
```

用允许计时且已创建的事件，在同一流中包住待测任务。结果单位为 ms。完成后销毁事件。

**复核**　只量 Host 提交函数的前后时间通常不含全部 GPU 执行时间。多流计时要显式收束依赖。　（片段，关联 c2-29）

### 页锁定主机缓冲　`cuplan-pinned`

```cpp
float* h=nullptr;
cudaMallocHost((void**)&h,bytes);
// use after checking return status
cudaFreeHost(h);
```

页锁定主机内存有利于主机与设备间异步传输。释放前等待所有使用它的任务。

**复核**　已有数组可考虑 cudaHostRegister 与 cudaHostUnregister。锁页空间仍是主机资源。　（片段，关联 c2-26）

### 分批异步传输与双缓冲　`cuplan-async`

```cpp
cudaMemcpyAsync(d,hIn,nB,cudaMemcpyHostToDevice,s);
k<<<g,b,0,s>>>(d);
cudaMemcpyAsync(hOut,d,nB,cudaMemcpyDeviceToHost,s);
```

同一批保留传入、计算、传出的先后，独立批次可分流。按批次号模缓冲数量选择槽，复用前等上次使用完成。

**复核**　如果不同流写同一设备槽或 Host 过早改写源，正确性不再有保证。　（片段，关联 c2-28）

### 理想流水与串行时间　`cuplan-overlap`

```text
// K batches: H2D=a, kernel=b, D2H=c
// ideal time = a+b+c+(K-1)*max(a,b,c)
```

适用于三个阶段资源独立、缓冲足够、批次同长、K 为正。串行用时 K(a+b+c)。

**复核**　若输入与输出共用一个复制引擎，需另画资源占用图，公式不能直接套。　（公式，关联 c2-28）

### 传输时间与端到端性能　`cuplan-pcie`

```text
// ms = MB / (GB/s)  for decimal units
```

十进制 MB 除以 GB/s 得毫秒。同一数据多次核函数复用时，尽量把中间结果留在设备。

**复核**　GiB 和 MiB 另行换算。比较加速比时前后计时范围要一致。　（公式，关联 c2-25）

### 托管内存与访问时机　`cuplan-managed`

```cpp
float* p=nullptr;
cudaMallocManaged((void**)&p,bytes);
k<<<g,b>>>(p);
cudaDeviceSynchronize();
float v=p[0];
```

托管指针可在受支持的 Host 与 Device 代码中使用，物理驻留由平台和运行时管理。读取前等待写完成。

**复核**　统一地址不保证零迁移开销。不要从指针相同推导并发冲突自动消失。　（片段，关联 c2-30）

### 预取和访问提示　`cuplan-prefetch`

```cpp
cudaMemPrefetchAsync(p,bytes,deviceId,s);
k<<<g,b,0,s>>>(p);
```

课程常见的 CUDA 12.x 写法。预取传递后续位置需求，Advise 表示访问倾向。按设备能力和安装版本检查签名。

**复核**　建议是性能提示，不能替代同步。部分平台不支持指定预取目标或并发托管访问。　（片段，关联 c2-31）

### 映射主机内存与零拷贝　`cuplan-zero`

```cpp
cudaHostAlloc(&h,nB,cudaHostAllocMapped);
cudaHostGetDevicePointer(&d,h,0);
```

设备与配置须支持映射，示例 h,d 为 void*。区分能直接访问和访问代价。评估时看重用、缓存、可见性及同步成本。

**复核**　共享物理 DRAM 仍需同步交接。设备私有中间结果可单独分配设备缓冲。　（片段，关联 c6-24）

### CUDA Graph 捕获与重放　`cuplan-graph`

```cpp
cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal);
k<<<g,b,0,s>>>(p);
cudaStreamEndCapture(s,&graph);
cudaGraphInstantiate(&exec,graph,0ULL);
cudaGraphLaunch(exec,s);
```

示例用支持三参数实例化的版本和可捕获的流。先捕获固定操作，再实例化并多次发射，摊薄重复提交成本。

**复核**　保证缓冲区在重放期间仍有效。用完按依赖释放图执行对象和图。　（片段，关联 c6-13）

### 设备端子网格启动次数　`cuplan-dyn`

```cpp
if(threadIdx.x==0) child<<<G,B>>>(p);
```

在支持动态并行的设备端使用，父网格启动次数等于实际抵达启动语句的线程次数。子块总数再乘 G，子线程数再乘 B。

**复核**　父块是二维时仅检查 x==0 会每行触发。设备代码需要对应编译和链接支持。　（片段，关联 c2-32）

## 09　数值精度与性能模型

### binary32 字段拆解　`cuplan-ieee`

```cpp
unsigned u=__float_as_uint(x);
unsigned s=u>>31,e=(u>>23)&255u,f=u&0x7fffffu;
```

1≤e≤254 时值为 (−1)^s×(1+f/2^23)×2^(e−127)。e=255 时按 f 区分无穷和 NaN。

**复核**　__float_as_uint 按位解释。数值转换为整数不会保留浮点位模式。　（片段，关联 c2-21）

### 非正规数与 FTZ　`cuplan-denorm`

```text
// binary32 when e=0: value=(-1)^s * f * 2^(-149)
```

e=0 时没有隐含首位 1，f=0 表示带符号零。允许渐进下溢时最小正次正规数是 2 的负 149 次方。

**复核**　在相应 FTZ 模式与操作下，次正规结果可被冲刷为零，需根据题设判断。　（公式，关联 c2-22）

### ULP 与相邻浮点数　`cuplan-ulp`

```cpp
float next=nextafterf(x,INFINITY);
float gap=next-x;
```

正规正数位于 [2^e,2^(e+1)) 且未到上溢端点时，含首位 p 位的向上间距为 2^(e−p+1)。

**复核**　二次幂边界上下两侧间距可能不同。正好居中按题设舍入模式处理。　（片段，关联 c2-23）

### 融合乘加与累加顺序　`cuplan-fma`

```cpp
float fused=fmaf(a,b,c);
float separate=__fadd_rn(__fmul_rn(a,b),c);
```

融合乘加对乘积与加数的精确和舍入一次。示例第二式显式分开舍入。树形与串行累加的中间结果也可能不同。

**复核**　源码 a*b+c 可能被编译器融合。数乘和加法共计两次浮点运算。　（片段，关联 c2-24）

### 每 SM 可驻留的块数　`cuplan-resident`

```text
// blocks=min(blockCap,threadsSM/B,warpsSM/W,regsSM/R,smemSM/S)
```

先分开算线程、warp、寄存器、共享内存给出的整数上限，取最小。W 为每块 warp 数，R、S 为每块分配量。零用量项忽略。

**复核**　若题给分配粒度，先向上对齐每个分配单位再取整数商。核对单块硬件上限。　（公式，关联 c1-40）

### 占用率与实际并行度　`cuplan-occupancy`

```cpp
int active=0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,B,dynamicBytes);
```

理论占用率为 active×ceil(B/warpSize) 除以 SM 最大驻留 warp 数。调用最后一项只传动态共享字节。

**复核**　实际吞吐还受数据依赖、访存、发散和可发射 warp 数影响。　（片段，关联 c1-40）

### 调度批次和末波利用率　`cuplan-waves`

```text
// capacity = sms * blocksPerSM
// waves = ceil(totalBlocks/capacity)
```

假定各块等时，所有 SM 同时按轮填满，最后一轮块数为 totalBlocks−(waves−1)×capacity。

**复核**　整除时末轮满载。真实调度可连续补入新块，按题设建模。　（公式，关联 c1-21）

### Roofline 与算术强度　`cuplan-roof`

```text
// I = FLOPs/(bytesRead+bytesWritten)
// P = min(peak, BW*I)
```

统一带宽与计算峰值的量纲。强度低于 peak/BW 时带宽受限。优化后两边重新取最小值再求比。

**复核**　算术强度翻倍不一定让性能上界翻倍。区分实际 DRAM 流量与源码逻辑读取。　（公式，关联 c4-16）

### SAXPY 的计算与流量　`cuplan-saxpy`

```cpp
if(i<n) y[i]=a*x[i]+y[i];
```

标量 a 已在寄存器，按逻辑数组流量每项读两个元素写一个。乘加计两次运算，FP32 强度为 2/12 FLOP/B。

**复核**　若另有读取、临时数组或写回缓存，按题给统计口径修正。　（片段，关联 c1-12）

### 独立 warp 隐藏延迟　`cuplan-latency`

```text
// rate <= min(issueWidth, independentWarps / interval)
```

简化模型每个 warp 每 L 周期最多发射一次，W 个独立 warp 贡献的长期上界为 W/L 条每周期。

**复核**　不能用总共启动 warp 数替代同调度器下可切换的独立驻留数。　（公式，关联 c3-23）

### 读写集与寄存器相关　`cuplan-deps`

```text
// I1 writes r1, reads r2,r3
// I2 writes r2, reads r1,r4
```

按程序顺序列读集和写集。先写后读 RAW，先读后写 WAR，先写后写 WAW。例中 r1 和 r2 分别产生 RAW 和 WAR。

**复核**　RAR 本身不形成写依赖。操作数收集、写回时机和记分牌作用需分开。　（示意，关联 c3-25）

### 寄存器端口与供数周期　`cuplan-regbank`

```text
// bank = register_id % number_of_banks
```

在题设朴素分 bank 模型下按余数分组，各 bank 请求量除读端口数向上取整，取最慢一组。

**复核**　若有广播、重放、重映射或收集器，按题设处理，不能照搬共享内存硬件细节。　（公式，关联 c3-28）

### 统一量与仿射地址　`cuplan-affine`

```cpp
int delta=blockIdx.x*B;
int index=delta+3*threadIdx.x;
```

同一块内 delta 统一。若 warp 没有跨行，在 x 上 index 以步长 3 变化。字节步长还要乘元素宽度。

**复核**　两个随 lane 变化的仿射量相乘一般会出现二次项。常量乘法保持仿射。　（片段，关联 c3-43）

## 10　CUDA 库、跨设备与存储系统

### 按运算形状选择 BLAS　`cuplan-blas`

```cpp
cublasSaxpy(handle,n,&alpha,x,1,y,1);
cublasSdot(handle,n,x,1,y,1,&result);
```

假定默认主机标量指针模式。向量点积、AXPY 属一级，矩阵乘向量 GEMV 二级，矩阵乘矩阵 GEMM 三级。

**复核**　S 为单精度，D 为双精度。incx 和 incy 是元素增量。　（片段，关联 c2-33）

### cuBLAS 列主序与子矩阵　`cuplan-lda`

```cpp
cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,M,N,K,&a,A,lda,B,ldb,&b,C,ldc);
```

经典 cuBLAS 列主序。无转置时 A、B、C 的实际列跨度至少分别为 max(1,M)、max(1,K)、max(1,M)。子矩阵可继承原跨度。

**复核**　lda 按存储数组的元素数取值，不按字节。转置标志改变数学解释，不改变物理布局。　（片段，关联 c2-34）

### 行主序数据调用列主序 GEMM　`cuplan-rowblas`

```cpp
cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&a,B,N,A,K,&b,C,N);
```

行主序紧密 A[M,K]、B[K,N] 的存储可看成列主序转置。用 Cᵀ=BᵀAᵀ，交换操作数与输出维。

**复核**　带填充改用原物理跨度。显式布局接口另按描述符设置。　（片段，关联 c2-34）

### 稠密求解器调用链　`cuplan-solver`

```cpp
cusolverDnHandle_t handle;
cusolverDnCreate(&handle);
// query work size, factorize, solve, check info
cusolverDnDestroy(handle);
```

选择和矩阵性质匹配的分解。正定矩阵可用 Cholesky，通用方阵常用带主元 LU。检查函数返回值及算法 info。

**复核**　工作空间单位依例程而异。求解 Ax=b 通常不必先求逆。　（片段，关联 c2-35）

### 实数变换频谱与计划复用　`cuplan-fft`

```cpp
cufftHandle plan;
cufftPlan1d(&plan,n,CUFFT_R2C,batch);
cufftExecR2C(plan,in,out);
cufftDestroy(plan);
```

一维每条实序列保留 floor(n/2)+1 个复数。多批相乘。相同长度、布局和类型可以复用计划。

**复核**　原地变换要按复数输出所需空间做物理填充。两个输入长度有相同频谱长度也未必能共用计划。　（片段，关联 c2-36）

### 并行算法与执行位置　`cuplan-thrust`

```cpp
thrust::device_vector<int> a(n,1);
int total=thrust::reduce(a.begin(),a.end(),0,thrust::plus<int>());
```

迭代器类型或显式执行策略帮助选择执行位置。reduce 得单一聚合量，inclusive_scan 得含自身的前缀。

**复核**　直接传原生指针时明确设备迭代器或相应执行策略，核对地址可访问性。　（片段，关联 c2-38）

### 切换当前设备　`cuplan-devices`

```cpp
cudaSetDevice(dev);
cudaMalloc((void**)&d,bytes);
cudaStreamCreate(&s);
k<<<g,b,0,s>>>(d);
```

主机线程先选设备，再在该设备上分配并创建流。管理不同设备的资源时记录归属。

**复核**　切换当前设备不会迁移已分配的数据，也不会自动把一个网格分到多张卡。　（片段，关联 c2-43）

### 对等访问方向　`cuplan-peer`

```cpp
int ok=0;
cudaDeviceCanAccessPeer(&ok,a,b);
cudaSetDevice(a);
if(ok) cudaDeviceEnablePeerAccess(b,0);
```

按设备 a 访问设备 b 判断，先检查方向支持，再在 a 上以 b 为目标启用。

**复核**　反向访问需另查。建立直接寻址能力不会自动建立两个流之间的生产消费依赖。　（片段，关联 c2-44）

### 异构卡负载分配　`cuplan-split`

```text
// t0=n0/r0, t1=(N-n0)/r1
```

独立工作且速度稳定时令两卡用时相等，n0=N×r0/(r0+r1)，整数候选比较两卡较晚结束时间。

**复核**　若含通信、固定开销或容量限制，先写每卡完整耗时。　（公式，关联 c2-45）

### 多卡边界交换　`cuplan-mpi`

```cpp
MPI_Irecv(top,n,MPI_FLOAT,prev,tag,comm,&req[0]);
MPI_Isend(bottom,n,MPI_FLOAT,next,tag,comm,&req[1]);
MPI_Waitall(2,req,MPI_STATUSES_IGNORE);
```

这是一个方向的简化交换。非周期链 P 个分区双向各发送一次共 2(P−1) 条消息。可先算不依赖邻居的内部点。

**复核**　设备指针需支持 CUDA-aware MPI，否则先经 Host 缓冲。通信前后要保证生产、发送与消费的顺序。　（片段，关联 c2-48）

### 缓存和显式共享区　`cuplan-scratch`

```cpp
tile[t]=src[base+t];
__syncthreads();
```

共享内存的装入和复用由程序明确安排，L1 缓存由硬件根据访问和策略管理。

**复核**　即使平台在物理资源上有统一设计，逻辑访问规则仍不同。　（片段，关联 c4-1）

### 扇区缓存的覆盖掩码　`cuplan-sector`

```cpp
int sector=(byteAddress%lineBytes)/sectorBytes;
```

按地址先分缓存行，再对行内各扇区置位。跨行请求分开统计。

**复核**　整个行有标签不代表所有目标扇区都已就绪。计数单位要看题目问行还是扇区。　（片段，关联 c4-12）

### 未决缺失合并　`cuplan-mshr`

```text
// line=address/lineBytes
// pending[line].append(requester)
```

按题设跟踪粒度，已有未决项时可合并请求者，首次缺失才分配并向下级发请求。数据返回后再唤醒等待者。

**复核**　合并不意味着当时已经命中可用数据。容量不足时还可能阻塞。　（示意，关联 c4-7）

### 虚拟页与偏移　`cuplan-vm`

```cpp
size_t page=addr/pageBytes,off=addr%pageBytes;
```

连续非空区间占页数取末地址页号减首页号再加一。页号映射到物理页框，页内偏移保持。

**复核**　虚拟地址连续不保证物理页框连续。TLB 未命中不必然产生缺页。　（片段，关联 c4-8）

### 按 bank 维护打开行　`cuplan-dram`

```text
// hit = openRow[bank] == row
// openRow[bank] = row
```

开放页简化模型中每个 bank 单独保存打开的行号。逐条处理访问后更新，统计命中次数。

**复核**　列号相同不保证行命中。重排必须满足依赖和时序，硬件地址映射需由题设给出。　（示意，关联 c4-14）

## 11　常用完整核函数

### 一维向量加法　`cuplan-kernel_add`

```cpp
extern "C" __global__ void vadd(const float* a,const float* b,float* c,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) c[i]=a[i]+b[i];
}
```

vadd<<<(n+255)/256,256>>>(a,b,c,n);

**复核**　n 为正且加法不溢出。多余线程只做边界判断。　（完整核函数，关联 c1-27）

### 网格步长 SAXPY　`cuplan-kernel_stride`

```cpp
extern "C" __global__ void axpy(const float* x,float* y,float alpha,int n){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int step=blockDim.x*gridDim.x;
    for(int i=t;i<n;i+=step) y[i]=alpha*x[i]+y[i];
}
```

axpy<<<G,256>>>(x,y,alpha,n);

**复核**　G>0。改变正的块数会改变任务分工，不改变逐元素数学映射。　（完整核函数，关联 c1-26）

### 带实际跨度的矩阵相加　`cuplan-kernel_matrix`

```cpp
extern "C" __global__ void madd(const float* a,const float* b,float* c,
                                 int h,int w,int ld){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if(col<w && row<h){
        int k=row*ld+col;
        c[k]=a[k]+b[k];
    }
}
```

madd<<<dim3((w+15)/16,(h+15)/16),dim3(16,16)>>>(a,b,c,h,w,ld);

**复核**　三个矩阵的行跨度 ld 相同且按元素计，ld≥w。　（完整核函数，关联 c1-29）

### 图像区域水平镜像　`cuplan-kernel_mirror`

```cpp
extern "C" __global__ void mirror(const float* in,float* out,int sp,int dp,
                                   int x0,int y0,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    int from=(y+y0)*sp+x0+(w-1-x);
    out[y*dp+x]=in[from];
}
```

mirror<<<dim3((w+15)/16,(h+7)/8),dim3(16,8)>>>(in,out,sp,dp,x0,y0,w,h);

**复核**　区域完全在源图内，两个跨度均按元素计，源和目标不重叠。　（完整核函数，关联 c1-31）

### 共享内存分块转置　`cuplan-kernel_transpose`

```cpp
extern "C" __global__ void tr(const float* a,float* b,int w,int h){
    __shared__ float s[32][33];
    int x=threadIdx.x,y=threadIdx.y;
    int col=blockIdx.x*32+x,row=blockIdx.y*32+y;
    for(int j=0;j<32;j+=8)
        if(col<w && row+j<h) s[y+j][x]=a[(row+j)*w+col];
    __syncthreads();
    int ox=blockIdx.y*32+x,oy=blockIdx.x*32+y;
    for(int j=0;j<32;j+=8)
        if(ox<h && oy+j<w) b[(oy+j)*h+ox]=s[x][y+j];
}
```

tr<<<dim3((w+31)/32,(h+31)/32),dim3(32,8)>>>(a,b,w,h);

**复核**　行主序非原地转置，输出行宽为 h。对应有效输出的输入一定已由本块装入。　（完整核函数，关联 c4-19）

### 矩形分块矩阵乘法　`cuplan-kernel_gemm`

```cpp
extern "C" __global__ void matmul(const float* a,const float* b,float* c,
                                  int m,int n,int k){
    __shared__ float sa[16][16],sb[16][16];
    int x=threadIdx.x,y=threadIdx.y;
    int r=blockIdx.y*16+y,col=blockIdx.x*16+x;
    float acc=0;
    for(int p=0;p<k;p+=16){
        sa[y][x]=(r<m && p+x<k)?a[r*k+p+x]:0.f;
        sb[y][x]=(p+y<k && col<n)?b[(p+y)*n+col]:0.f;
        __syncthreads();
        for(int j=0;j<16;++j) acc+=sa[y][j]*sb[j][x];
        __syncthreads();
    }
    if(r<m && col<n) c[r*n+col]=acc;
}
```

matmul<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k);

**复核**　A[m,k]、B[k,n]、C[m,n] 紧密行主序。每轮补零，两处块级同步都在无条件路径上。　（完整核函数，关联 c1-38）

### 一维共享窗口滤波　`cuplan-kernel_conv`

```cpp
extern "C" __global__ void filter1(const float* x,const float* w,float* y,int n){
    __shared__ float s[132];
    int t=threadIdx.x,base=blockIdx.x*128;
    for(int j=t;j<132;j+=128){
        int k=base+j-2;
        s[j]=(k>=0 && k<n)?x[k]:0.f;
    }
    __syncthreads();
    if(base+t<n){
        float acc=0;
        for(int j=0;j<5;j++) acc+=s[t+j]*w[j];
        y[base+t]=acc;
    }
}
```

filter1<<<(n+127)/128,128>>>(x,w,y,n);

**复核**　半径 2，图外补零，权重按原顺序读取。若要求数学卷积，改读 w[4−j]。　（完整核函数，关联 c2-14）

### 二维邻域均值　`cuplan-kernel_blur`

```cpp
extern "C" __global__ void blur(const float* a,float* b,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    float total=0; int cnt=0;
    for(int r=y-1;r<=y+1;r++)
        for(int c=x-1;c<=x+1;c++)
            if(r>=0 && r<h && c>=0 && c<w){
                total+=a[r*w+c]; cnt++;
            }
    b[y*w+x]=total/cnt;
}
```

blur<<<dim3((w+15)/16,(h+15)/16),dim3(16,16)>>>(a,b,w,h);

**复核**　有效位置参与平均，边界处分母变小。图像宽和高均为正，禁止与输入原地重叠。　（完整核函数，关联 c2-15）

### 双读分块求和　`cuplan-kernel_sum`

```cpp
extern "C" __global__ void sumBlocks(const float* x,float* part,int n){
    __shared__ float s[256];
    int t=threadIdx.x,i=blockIdx.x*512+t;
    s[t]=(i<n?x[i]:0.f)+(i+256<n?x[i+256]:0.f);
    __syncthreads();
    for(int d=128;d>0;d>>=1){
        if(t<d) s[t]+=s[t+d];
        __syncthreads();
    }
    if(t==0) part[blockIdx.x]=s[0];
}
```

sumBlocks<<<(n+511)/512,256>>>(x,part,n);

**复核**　part 每块一项。对部分和继续归约时使用不同输入输出缓冲，直到仅剩一项。　（完整核函数，关联 c4-17）

### 动态共享内存直方图　`cuplan-kernel_hist`

```cpp
extern "C" __global__ void histogram(const unsigned* x,unsigned* hist,int n,int K){
    extern __shared__ unsigned bins[];
    int t=threadIdx.x,B=blockDim.x;
    for(int j=t;j<K;j+=B) bins[j]=0;
    __syncthreads();
    for(int i=blockIdx.x*B+t;i<n;i+=gridDim.x*B)
        atomicAdd(&bins[x[i]%K],1u);
    __syncthreads();
    for(int j=t;j<K;j+=B)
        if(bins[j]) atomicAdd(&hist[j],bins[j]);
}
```

histogram<<<G,256,K*sizeof(unsigned)>>>(x,hist,n,K);

**复核**　先将全局 hist 清零。K>0，输入为非负整数。按共享容量限制 K。分轮清零和汇总支持桶多于线程。　（完整核函数，关联 c4-13）

### 单块包含式前缀扫描　`cuplan-kernel_scan`

```cpp
extern "C" __global__ void scanOne(const int* x,int* y,int n){
    __shared__ int s[256];
    int t=threadIdx.x;
    s[t]=t<n?x[t]:0;
    __syncthreads();
    for(int d=1;d<256;d*=2){
        int a=t>=d?s[t-d]:0;
        __syncthreads();
        s[t]+=a;
        __syncthreads();
    }
    if(t<n) y[t]=s[t];
}
```

scanOne<<<1,256>>>(x,y,n);

**复核**　要求 1≤n≤256，整型和不溢出。先读旧值后写新值，两处同步各有用途。　（完整核函数，关联 c4-17）

### warp 内求和再块内合并　`cuplan-kernel_warp`

```cpp
extern "C" __global__ void warpSum(const float* x,float* part,int n){
    __shared__ float sub[8];
    int t=threadIdx.x,i=blockIdx.x*256+t;
    float v=i<n?x[i]:0.f;
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
    if(t%32==0) sub[t/32]=v;
    __syncthreads();
    if(t<32){
        v=t<8?sub[t]:0.f;
        for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
        if(t==0) part[blockIdx.x]=v;
    }
}
```

warpSum<<<(n+255)/256,256>>>(x,part,n);

**复核**　固定 8 个完整 warp。第一个 warp 在块同步后合并 8 个值，其他 lane 补零，最后只有线程 0 写块结果。　（完整核函数，关联 c4-17）

### 三维七点邻域和　`cuplan-kernel_stencil`

```cpp
extern "C" __global__ void star(const float* a,float* b,int w,int h,int d){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    int z=blockIdx.z*blockDim.z+threadIdx.z;
    if(x<=0 || x>=w-1 || y<=0 || y>=h-1 || z<=0 || z>=d-1) return;
    int i=(z*h+y)*w+x;
    b[i]=a[i]+a[i-1]+a[i+1]+a[i-w]+a[i+w]+a[i-w*h]+a[i+w*h];
}
```

star<<<dim3((w+7)/8,(h+7)/8,(d+3)/4),dim3(8,8,4)>>>(a,b,w,h,d);

**复核**　只更新内部点，边界需另行初始化。数组按 z、y、x 紧密存储。　（完整核函数，关联 c2-20）

### 原子计数筛选　`cuplan-kernel_compact`

```cpp
extern "C" __global__ void positive(const float* x,float* y,int* count,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && x[i]>0.f){
        int j=atomicAdd(count,1);
        y[j]=x[i];
    }
}
```

positive<<<(n+255)/256,256>>>(x,y,count,n);

**复核**　count 初始为零，y 至少可装 n 项。原子返回值用于取得唯一槽位，输出相对顺序不保证稳定。　（完整核函数，关联 c4-13）

### 向量内积与每块一次原子汇总　`cuplan-kernel_dot`

```cpp
extern "C" __global__ void dotBlocks(const float* a,const float* b,float* out,int n){
    __shared__ float s[128];
    int t=threadIdx.x;
    float v=0;
    for(int i=blockIdx.x*128+t;i<n;i+=128*gridDim.x) v+=a[i]*b[i];
    s[t]=v;
    __syncthreads();
    for(int d=64;d;d>>=1){
        if(t<d) s[t]+=s[t+d];
        __syncthreads();
    }
    if(t==0) atomicAdd(out,s[0]);
}
```

dotBlocks<<<G,128>>>(a,b,out,n);

**复核**　先将 out[0] 置零。每线程在寄存器中累计乘积，每块归约后一次全局原子加。FP32 累加顺序可能影响最低位。　（完整核函数，关联 c2-33）

## 12　Host 组合、程序阅读与架构对照

### 完整 Host 调用与错误检查　`cuplan-host`

```cpp
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void check(cudaError_t e){
    if(e!=cudaSuccess){
        std::fprintf(stderr,"%s\n",cudaGetErrorString(e));
        std::exit(1);
    }
}
extern "C" __global__ void vadd(const float*,const float*,float*,int);
int main(){
    const int n=1003;
    const size_t bytes=size_t(n)*sizeof(float);
    std::vector<float> x(n,1.f),y(n,2.f),z(n);
    float *a=nullptr,*b=nullptr,*c=nullptr;
    check(cudaMalloc((void**)&a,bytes));
    check(cudaMalloc((void**)&b,bytes));
    check(cudaMalloc((void**)&c,bytes));
    check(cudaMemcpy(a,x.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(b,y.data(),bytes,cudaMemcpyHostToDevice));
    vadd<<<(n+255)/256,256>>>(a,b,c,n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(z.data(),c,bytes,cudaMemcpyDeviceToHost));
    check(cudaFree(c)); check(cudaFree(b)); check(cudaFree(a));
    for(float v:z) if(v!=3.f) return 2;
    return 0;
}
```

与 vadd 核函数的定义放在同一 .cu 文件。按顺序检查分配、输入复制、启动与同步、结果复制、释放。

**复核**　此示例发生错误即退出。实际长驻服务应用资源管理对象处理失败路径。　（Host 示例，关联 c1-24）

### 布尔条件和数组计数　`cuplan-counter`

```cpp
int hits=0;
for(int i=t;i<n;i+=step){ if(x[i]>cap) ++hits; }
count[t]=hits;
```

先列线程实际访问的全局下标，再代入输入公式，逐个判断谓词。最后把仅该线程的命中数写到 count[t]。

**复核**　循环次数只给上界。严格大于不能把刚好等于阈值的项算进去。　（片段，关联 c1-15）

### 取指、发射与执行　`cuplan-fetch`

```text
// fetch -> decode -> instruction buffer -> issue
```

同一 warp 的指令可先进入缓冲，等待源操作数和执行资源具备条件后再发射。

**复核**　把取指命中、指令可发射、计算完成三件事分开判断。　（示意，关联 c1-13）

### 记分牌与操作数收集器　`cuplan-scoreboard`

```text
// load r1; add r2,r1,r3
```

前一条读取的数据尚未返回时，记分牌可阻止消费者提前发射。收集器协调源寄存器的读取和暂存。

**复核**　即使无数据相关，bank 或执行单元冲突仍可导致停顿。　（示意，关联 c1-16）

### 宽高互换对边界的影响　`cuplan-swapwh`

```cpp
int x=bx*BX+tx,y=by*BY+ty;
bool valid=(x<W && y<H);
```

交换 W 和 H 后重算两个方向的块数及余数。块内始终按 x 优先分 warp。

**复核**　有效像素总数相等，不代表混合 warp 总数相等。　（片段，关联 c2-3）

### 一行一个 warp 的右侧分歧　`cuplan-right`

```text
// blockDim.x=32; row=by*BY+ty
```

若图像宽度除以 32 有余数，每个有效行在最右块有一个真假混合 warp。无效整行全假。

**复核**　仅适用于每行一个 warp、每线程一个像素的整体判断。宽度整除 32 时无这种列分歧。　（公式，关联 c2-4）

### 矩阵乘分块装入地址　`cuplan-loadpattern`

```cpp
aTile[ty][tx]=a[r*K+p+tx];
bTile[ty][tx]=b[(p+ty)*N+c];
```

若 c=块列起点+tx，固定 ty 时两个源的下标都随 tx 连续。先看协作装入，再看共享区点积。

**复核**　块宽小于 warp 宽时分别列出跨行的地址段。　（片段，关联 c2-10）

### 复用 cuFFT 执行计划　`cuplan-plan`

```cpp
cufftPlan1d(&plan,n,CUFFT_C2C,1);
for(int k=0;k<reps;k++) cufftExecC2C(plan,in,out,CUFFT_FORWARD);
cufftDestroy(plan);
```

固定设备、布局与变换参数，尽可能在循环外建计划，循环内执行。确保输入输出和计划使用期间有效。

**复核**　一段输出复用时要先消费或另存各次结果。不要假定改变长度后原计划仍适用。　（片段，关联 c2-37）

### 根据字节地址求 bank　`cuplan-linebank`

```cpp
int bank=(byteAddress/bankWidth)%bankCount;
```

仅用题设线性交错模型。先整除 bank 宽度，再取模。连续字地址要先乘元素字节数。

**复核**　不要把共享 bank 的按字映射移用到题设不同的缓存或 DRAM 映射。　（片段，关联 c4-6）

### 写策略与脏行　`cuplan-policy`

```text
// store -> dirty line -> possible later writeback
```

写回缓存可延迟下传修改，替换脏行时需考虑额外写回。写穿透模型将写操作传播到下层。

**复核**　缓存写策略不等价于线程之间的同步或内存一致性协议。　（示意，关联 c4-9）

### 纹理对象访问　`cuplan-texture`

```cpp
float v=tex2D<float>(tex,x+0.5f,y+0.5f);
```

假定二维纹理已配置为非归一化坐标，半像素偏移指向像素中心。读取结果还取决于过滤、边界和资源格式。

**复核**　不要将任意越界纹理访问都视为零，需看 addressMode。　（片段，关联 c4-10）

### 访存分区与跨步访问　`cuplan-partition`

```text
// partition=(byteAddr/interleave)%P
```

按给定交错与分区数，算出每个请求的分区再统计最忙分区。步长恰等于完整映射周期可能集中在同一分区。

**复核**　真实硬件可能有哈希。没有给映射时不臆造固定分区公式。　（示意，关联 c4-11）

### 请求重排与行命中　`cuplan-schedule`

```text
// pending = [(bank,row,column), ...]
```

按题设选就绪请求，例如优先已打开行、再按到达时间。每服务一项后更新对应 bank 的行状态。

**复核**　依赖和公平性可能限制重排。比较不同策略时使用相同初始状态。　（示意，关联 c4-15）

### 改动题按依赖边复核　`cuplan-graphread`

```text
// producer -> event -> wait -> consumer
```

每项从原始程序独立出发，只替换指定操作。检查每个数组的最后写到第一次读之间是否有同流顺序或明确事件路径。

**复核**　最后同时等两条流不能修复此前已发生的读写竞争。　（示意，关联 c2-27）

### 代码多选逐项判定　`cuplan-review`

```text
// subject -> predicate -> count or counterexample
```

先锁定当前选项主语、范围、前提、否定词。按原程序找数值或反例，核对理由与结论方向。改动项独立从原代码分析。

**复核**　若主张要求全体满足，一个反例即可否定。多选不可仅凭匹配到 API 名称判真。　（示意，关联 c1-33）

## 13　基础运算对照与扩展

### 二维加权滤波与零填充　`cuplan-kernel_conv2`

```cpp
extern "C" __global__ void corr2(const float* x,const float* mask,float* y,
                                 int w,int h,int R){
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    int r=blockIdx.y*blockDim.y+threadIdx.y;
    if(c>=w || r>=h) return;
    float acc=0;
    for(int j=-R;j<=R;++j)
        for(int i=-R;i<=R;++i){
            int a=r+j,b=c+i;
            if(a>=0 && a<h && b>=0 && b<w)
                acc+=x[a*w+b]*mask[(j+R)*(2*R+1)+i+R];
        }
    y[r*w+c]=acc;
}
```

corr2<<<dim3((w+15)/16,(h+15)/16),dim3(16,16)>>>(x,mask,y,w,h,R);

**复核**　mask 为 (2R+1)² 个权重，高斯滤波需预先生成归一化高斯权重。原序为互相关，非对称数学卷积需翻转两个权重坐标。　（完整核函数，关联 c2-16）

### 朴素矩阵乘法　`cuplan-kernel_plain`

```cpp
extern "C" __global__ void plain(const float* a,const float* b,float* c,
                                 int m,int n,int k){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if(row>=m || col>=n) return;
    float sum=0;
    for(int j=0;j<k;j++) sum+=a[row*k+j]*b[j*n+col];
    c[row*n+col]=sum;
}
```

plain<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k);

**复核**　紧密行主序。每个线程只依赖自己的输入，不需要块级屏障。与共享内存实现对照，注意装入次数。　（完整核函数，关联 c1-34）

### 块内最大值归约　`cuplan-kernel_max`

```cpp
extern "C" __global__ void blockMax(const float* x,float* partial,int n){
    __shared__ float buf[128];
    int t=threadIdx.x,i=blockIdx.x*128+t;
    buf[t]=i<n?x[i]:-__int_as_float(0x7f800000);
    __syncthreads();
    for(int d=64;d;d>>=1){
        if(t<d) buf[t]=fmaxf(buf[t],buf[t+d]);
        __syncthreads();
    }
    if(t==0) partial[blockIdx.x]=buf[0];
}
```

blockMax<<<(n+127)/128,128>>>(x,partial,n);

**复核**　输入为有限 FP32，n>0。无效槽补负无穷。每块一项，后续仍需对 partial 归约到一个结果。　（完整核函数，关联 c4-17）

### 双流事件交接完整片段　`cuplan-event_pair`

```cpp
cudaStream_t a,b;
cudaEvent_t ready;
cudaStreamCreateWithFlags(&a,cudaStreamNonBlocking);
cudaStreamCreateWithFlags(&b,cudaStreamNonBlocking);
cudaEventCreateWithFlags(&ready,cudaEventDisableTiming);
vadd<<<G,256,0,a>>>(x,y,tmp,n);
cudaEventRecord(ready,a);
cudaStreamWaitEvent(b,ready,0);
vadd<<<G,256,0,b>>>(tmp,y,z,n);
cudaStreamSynchronize(b);
cudaEventDestroy(ready);
cudaStreamDestroy(b);
cudaStreamDestroy(a);
```

配合 vadd 核函数。G=ceil(n/256)，所有指针均为设备地址。输入准备完毕且数组不重叠。

**复核**　前段得到 tmp=x+y，后段得到 z=x+2y。等待记录的是生产者写完的时点。示例省略逐行返回码检查。　（Host 示例，关联 c2-29）

### 二维 grid-stride 遍历　`cuplan-launch_scan`

```cpp
for(int r=blockIdx.y*blockDim.y+threadIdx.y;r<H;r+=blockDim.y*gridDim.y)
    for(int c=blockIdx.x*blockDim.x+threadIdx.x;c<W;c+=blockDim.x*gridDim.x)
        out[r*W+c]=in[r*W+c];
```

两个方向分别算首值和步长。线程工作量等于两个维度的有效迭代次数相乘。

**复核**　若任何一维首值越界，线程的实际输出数为零。　（片段，关联 c2-1）

### 读代码先建立参数表　`cuplan-cuda_review`

```text
// launch(G,B,args) -> formal parameters
// (block,thread) -> loop positions -> predicate -> address
// one thread -> one block -> whole grid
```

先用启动实参替换形参，记录数组尺寸、元素大小和端点。分清题目统计的是逻辑元素、有效线程、启动线程还是实际指令。

**复核**　优先读当前小题是否指定了修改条件。不能把题中出现的全部数字混在同一个公式里。　（示意，关联 c1-26）
