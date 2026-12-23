# Ascend C（昇腾 CANN）基础语法、三段流水线与常用 API 参考模板

> 本参考手册汇总昇腾 CANN Ascend C 核函数开发、矢量编程三段流水线（CopyIn / Compute / CopyOut）、队列与缓冲生命周期、常用矢量/归约 API 及 Host 侧 AscendCL / aclnn 调用的标准语法模板（区分大小写）。

---

## 1. Ascend C 核函数结构与三段流水线标准模板（Vector Add / Sub / Mul）

Ascend C 矢量算子遵循严格的 **CopyIn → Compute → CopyOut** 三段流水线范式，核心命名空间为 `using namespace AscendC;`。

### 1.1 标准向量加法核函数完整模板（`z = x + y`）

```cpp
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 双缓冲深度通常为 2

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum) {
        // 逻辑块切分：GetBlockIdx() 获取当前核/逻辑块编号，GetBlockNum() 获取总逻辑块数
        this->blockLength = totalLength / GetBlockNum();
        this->tileNum = tileNum;
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;

        // 1. 绑定 GlobalTensor 到 GM 视图（偏移按元素数，长度按元素数）
        xGm.SetGlobalBuffer((__gm__ float*)x + this->blockLength * GetBlockIdx(), this->blockLength);
        yGm.SetGlobalBuffer((__gm__ float*)y + this->blockLength * GetBlockIdx(), this->blockLength);
        zGm.SetGlobalBuffer((__gm__ float*)z + this->blockLength * GetBlockIdx(), this->blockLength);

        // 2. 通过 TPipe 初始化输入/输出队列（InitBuffer 第三个参数为单块字节数）
        pipe.InitBuffer(qx, BUFFER_NUM, this->tileLength * sizeof(float));
        pipe.InitBuffer(qy, BUFFER_NUM, this->tileLength * sizeof(float));
        pipe.InitBuffer(qz, BUFFER_NUM, this->tileLength * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress) {
        // 生产者：申请输入本地张量 -> DataCopy 从 GM 搬入 UB -> EnQue 入队
        LocalTensor<float> xLocal = qx.AllocTensor<float>();
        LocalTensor<float> yLocal = qy.AllocTensor<float>();
        DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
        DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
        qx.EnQue(xLocal);
        qy.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress) {
        // 消费者取出输入队列张量：DeQue<T>()
        LocalTensor<float> x = qx.DeQue<float>();
        LocalTensor<float> y = qy.DeQue<float>();
        // 为输出队列申请本地张量：AllocTensor<T>()
        LocalTensor<float> z = qz.AllocTensor<float>();
        // 矢量逐元素运算：Add(dst, src0, src1, count)
        Add(z, x, y, this->tileLength);
        // 输出张量入队交给 CopyOut：EnQue(z)
        qz.EnQue(z);
        // 归还已消费的输入张量：FreeTensor(x) / FreeTensor(y)
        qx.FreeTensor(x);
        qy.FreeTensor(y);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        // 消费者取出输出队列张量 -> DataCopy 写回 GM -> FreeTensor 释放
        LocalTensor<float> zLocal = qz.DeQue<float>();
        DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
        qz.FreeTensor(zLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> qx, qy;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qz;
    GlobalTensor<float> xGm, yGm, zGm;
    uint32_t blockLength, tileNum, tileLength;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t n) {
    KernelAdd op;
    op.Init(x, y, z, n, 8);
    op.Process();
}
```

### 1.2 Compute 阶段五个最核心方法/函数名速查（严格区分大小写）

在 Ascend C `Compute` 阶段（`using namespace AscendC;`），标准调用顺序与方法名如下：
1. **从输入队列取出已搬入的局部张量**：`qx.DeQue<float>()`（方法名：**`DeQue`**，注意大小写为 `D`、`Q` 大写，不是 `Get` 也不是 `Deque`）
2. **从输出队列申请局部张量缓冲**：`qz.AllocTensor<float>()`（方法名：**`AllocTensor`**，不是 `GetOutput` 也不是 `Alloc`）
3. **执行逐元素矢量运算**：
   - 加法：**`Add(z, x, y, n)`**
   - 减法：**`Sub(z, x, y, n)`**
   - 乘法：**`Mul(z, x, y, n)`**
   - 除法：**`Div(z, x, y, n)`**
   - 标量乘/加：**`Muls(dst, src, scalar, n)`**、**`Adds(dst, src, scalar, n)`**
   - 指数/绝对值/平方根：**`Exp(dst, src, n)`**、**`Abs(dst, src, n)`**、**`Sqrt(dst, src, n)`**
   - 归约：**`ReduceMax(dst, src, workLocal, n)`**、**`ReduceSum(dst, src, workLocal, n)`**
4. **将计算完成的输出张量放入输出队列**：`qz.EnQue(z)`（方法名：**`EnQue`**，注意大小写为 `E`、`Q` 大写，不是 `Put`）
5. **归还已消费完毕的输入张量**：`qx.FreeTensor(x)`、`qy.FreeTensor(y)`（方法名：**`FreeTensor`**）

---

## 2. TQue 队列生产者-消费者生命周期与 TBuf 临时空间

### 2.1 TQue 队列严格生命周期规则（防踩坑铁律）
- **输入队列（`TQue<QuePosition::VECIN, BUFFER_NUM>`）**：
  - **生产者（CopyIn）**：先调用 `AllocTensor<T>()` 申请本地张量 → `DataCopy` 从 GM 搬入 UB → 调用 **`EnQue(tensor)`** 入队。**生产者入队后绝对不能调用 `FreeTensor`！** 因为该缓冲正移交给消费者读取，提前释放会破坏数据。
  - **消费者（Compute）**：调用 **`DeQue<T>()`** 取出张量 → 完成所有依赖该张量的计算 → 在**最后一次使用完毕后**调用 **`FreeTensor(tensor)`** 归还缓冲。
- **输出队列（`TQue<QuePosition::VECOUT, BUFFER_NUM>`）**：
  - **生产者（Compute）**：`AllocTensor<T>()` 申请 → 写入计算结果 → **`EnQue(tensor)`** 入队。
  - **消费者（CopyOut）**：**`DeQue<T>()`** 取出 → `DataCopy` 写回 GM → **`FreeTensor(tensor)`** 释放。

### 2.2 TBuf 临时缓冲模板（用于多步计算中间结果，如 `z = (x - y) * x`）
```cpp
// 声明与初始化（InitBuffer 按字节数传入）
TBuf<QuePosition::VECCALC> tmpBuf;
pipe.InitBuffer(tmpBuf, tileLength * sizeof(float));

// 在 Compute 中获取临时张量（TBuf 使用 Get<T>()，不需 EnQue/DeQue/FreeTensor）
LocalTensor<float> tmp = tmpBuf.Get<float>();
Sub(tmp, x, y, n);
Mul(z, tmp, x, n);
```
> **关键区分**：`TQue` 队列用 **`AllocTensor` / `EnQue` / `DeQue` / `FreeTensor`**；`TBuf` 临时空间才用 **`Get<T>()`**！

### 2.3 参数单位与对齐铁律
- `DataCopy(dst, src, count)` 的第三个参数 `count` 是**元素个数**（要求拷贝字节数为 32 B 对齐）。
- `pipe.InitBuffer(que, bufferNum, len)` 和 `pipe.InitBuffer(buf, len)` 中的 `len` 是**单块字节数**（`tileLength * sizeof(T)`）。
- 显式 UB 数据空间核算：`总字节 = (双缓冲队列数 × 2 + TBuf 块数) × 每片元素数 × 单元素字节`。

---

## 3. Host 侧 AscendCL 资源管理、核函数直调与 aclnn 两段式调用

### 3.1 核函数直调与异步流同步
```cpp
// 核函数直调语法：<<<逻辑块数 blockDim, l2ctrl(通常为nullptr), stream>>>
add_custom<<<8, nullptr, stream>>>(dx, dy, dz, n);
// 必须显式等待流完成，再同步拷回 Host 或释放 Device 内存！
aclError ret = aclrtSynchronizeStream(stream);
aclrtMemcpy(hostOut, bytes, dz, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
aclrtFree(dx); aclrtFree(dy); aclrtFree(dz);
```

### 3.2 aclnn 单算子两段式调用范式
1. **第一段（获取工作空间与执行器）**：`aclnnAddGetWorkspaceSize(x, y, alpha, out, &workspaceSize, &executor)` — 计算所需 Device 临时工作空间字节数 `workspaceSize` 并生成 `executor`。
2. **分配工作空间**（若 `workspaceSize > 0`）：`aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST)`。
3. **第二段（异步下发执行）**：`aclnnAdd(workspaceAddr, workspaceSize, executor, stream)` — 传入工作空间地址、大小、执行器和流。
4. **同步等待**：`aclrtSynchronizeStream(stream)` 完成后方可释放 `workspaceAddr` 或读取输出。

### 3.3 跨 Tile 在线归约（Online Softmax）合并公式
将一行按 tile 切分后，各片维护片内最大值 $m_i$ 与相对该最大值的指数和 $s_i = \sum e^{x - m_i}$。合并两片时：
1. 取新全局最大值：$M = \max(m_1, m_2)$；
2. 将两片指数和换算到同一基准 $M$：$s_{\text{new}} = s_1 \cdot e^{m_1 - M} + s_2 \cdot e^{m_2 - M}$；
3. 最终每个元素按整行统计量归一化：$\text{softmax}(x) = e^{x - M} / s_{\text{total}}$（不可直接拼接各片内 Softmax）。
