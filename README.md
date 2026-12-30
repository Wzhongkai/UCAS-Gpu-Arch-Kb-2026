# GPU 架构与编程 · 离线混合 RAG 知识库

面向 **GPU 架构与编程（CUDA / Triton / OpenCL / 昇腾 CANN & Ascend C）** 课程的跨平台离线混合 RAG 知识库。  
仅用 **纯本地 `Qwen3-4B-Instruct-2507-Q4_K_M`（8K 上下文）** + 混合向量检索 + 规则/流程精确验算层 + 两阶段多选定向复核，零外置 API 即可实现高精度概念问答、公式/计算题验算、多选题核对与 Ascend C 编程辅助；同时兼容外置在线模型（Antigravity / Codex / DeepSeek 三级路由）。

[**UCAS GPU Study Flow**](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow) 是基于本知识库的交互式解题工作台。粘贴题目、截图或 Kernel 代码后，工作台会分八步展示解题过程。你可以随时暂停，修改参数后重新验算。

> **仓库说明**：为遵守 GitHub 文件大小限制与版权规范，本仓库**不包含任何大模型 `.gguf` 权重、编译运行时、教学视频或扫描版原书 PDF/EPUB**，请运行仓库自带的一键配置脚本自动下载所需开源模型与 `llama.cpp` 运行时。

---

## 核心特性

1. **离线混合 RAG（Lexical + Qwen3-Embedding-0.6B RRF）**
   - 7,554 条向量化切片（课程课件 + 考点 + 教材索引 + 自编 Ascend C 语法模板 + 23 张预推理原子事实与中间推论卡片、272 张代码阅读模板），支持 PPT 邻页 `P±1` 扩展、动态参考书配额与按选项前置检索。
2. **解题流程检索与约束验算层（Procedure RAG + `llama.cpp` Native `json_schema`）**
   - 覆盖 12 类 GPU 架构高频计算流程（SM 驻留块/占用率、全局内存扇区合并、Shared Memory Bank 冲突、Tiled GEMM 算术强度与共享内存、二维卷积内部/角点零填充、Roofline、流水线重叠、IEEE-754 等），纯 Python 精确验算并确定性绑定选项，杜绝 4B 心算翻车。
3. **两阶段多选题定向复核（Two-Pass Targeted Reject Audit）**
   - 第一阶段全局主张锚定四选核对（精准率 ~98.8%），第二阶段对疑似误杀或仅选 1 项的未选选项启动**专属单选项深度 RAG + 中立 `json_schema` 独立核对**，兼顾召回率与极低误选率。
4. **全平台支持（Windows / macOS / Linux）**
   - Windows 自动识别 Vulkan 独显加速（≥6 GiB VRAM）或平滑回退纯 CPU；macOS Apple Silicon 自动启用 Metal 加速；支持 KaTeX 数学公式渲染。
5. **代码阅读与数值核对**
   - [CUDA 160 张模板](examples/CUDA代码片段与解题模板.md) · [18 个 CUDA 核函数和主机端示例](examples/CUDA常用核函数.cu) · [Ascend C 112 张模板](examples/CANN代码片段与解题模板.md)
   - 一段代码对应多道题时，将源码、启动参数和初始条件放进公共材料，每次只在提问区放一道小题及其选项。也可以把代码和单题一起粘贴。
   - 普通选择题在原有课程资料中检索，多选复核沿用相同范围。只有明确的代码题或代码编写请求才会优先调用模板。
   - 离线自动模式下，程序只解析支持的表达式，不运行用户提交的代码。对可验证且唯一匹配数字选项的单选题，直接返回计算过程。其他题目由模型结合检索资料作答，仍需核对题中假设、单位及边界条件。
   - 文档和示例保存在 `examples/`，模板已写入随库分发的数据库和向量索引，更新后重新启动服务即可使用。

---

## 快速开始（Clone 后一键配置）

### 1. 克隆仓库
```bash
git clone https://github.com/Wzhongkai/UCAS-Gpu-Arch-Kb-2026.git
cd UCAS-Gpu-Arch-Kb-2026
```

### 2. 一键自动识别启动（推荐，全平台通用）
仓库根目录提供单一自动识别脚本 **`run.py`**，自动判断 Windows / macOS / Linux 及硬件加速（Vulkan / Metal / CPU）；**首次运行若缺少依赖或模型会自动拉起配置向导**（若终端里没有 `python` 命令，可换用 `python3 run.py` 或 Windows 下的 `py -3 run.py`）：
```bash
python run.py              # 自动识别平台：首次自动配置，随后直接启动知识库
python run.py setup        # 显式运行环境与模型配置（Windows 独显加 --gpu，只用在线 AI 加 --skip-4b）
python run.py --cpu        # 强制纯 CPU 启动
python run.py --no-audit   # 关闭多选二阶段复核（纯 CPU 机器提速）
python run.py ai           # 可选：配置在线 AI（Antigravity / Codex / DeepSeek）
```

### 3. 或按操作系统双击平台专用脚本（位于 `scripts/`）
- **Windows**：`scripts/windows/setup.bat` → `scripts/windows/start.bat`（纯 CPU 用 `start_cpu.bat`）
- **macOS**：`scripts/macos/setup.command` → `scripts/macos/start.command`（Apple Silicon 自动启用 Metal 加速）
- **Linux**：`./scripts/linux/setup.sh` → `./scripts/linux/start.sh`

> 默认优先走国内 `hf-mirror.com` 镜像并支持断点续传与 SHA256 校验；使用官方源可加 `--mirror hf`。  
> 浏览器会自动打开本地 Web 界面（默认 `http://127.0.0.1:17640/`）。

---

## 实测表现与局限性说明

以下数据均在**纯本地离线 `Qwen3-4B-Instruct-2507-Q4_K_M`（8K 上下文）** + RX 6700 XT（Vulkan）环境下实测（未调用任何外置闭源 API）。  
测试试卷采用 **126 题期末模拟试卷（由 6.3 Astra 基于课程课件及 2023、2025 两年往年题命制，测试前零接触盲测）**：

| 模拟试卷板块（纯本地 4B 8K 盲测） | 题量 | 实测成绩 | 说明 |
|---|---:|---:|---|
| GPU 单项选择（1–60） | 60 题 | **95.00%** (57/60) | 覆盖架构、CUDA、内存层次、数值计算等 |
| GPU 多项选择（61–100） | 40 题 | **85.00%** (34/40) | 严格全对计分（漏选/多选均不计分） |
| CANN 基础单选（101–125） | 25 题 | **100.00%** (25/25) | 达芬奇架构、Ascend C 接口与切分计算 |
| **全部选择题合计（1–125）** | **125 题** | **92.80%** (116/125) | 平均耗时约 10.4 秒/题 |
| Ascend C 编程大题（第 126 题） | 1 题（20 分） | **约 12–13 / 20 分** | 推导与核心算子正确，复杂长代码完整度受 4B 上限约束 |

> ### ⚠️ 成绩的局限性与客观声明（使用前请务必知悉）
> 1. **试卷来源与同源性偏差**：本测试所用模拟试卷由 **6.3 Astra 基于课程课件及 2023、2025 两年往年题**命制，而本项目的检索索引与 23 张预推理原子事实卡片同样源自对应课程课件与配套教材。因此该成绩**仅反映国科大《GPU 架构与编程》课程复习语境下的模拟盲测表现**，不等同于真实期末考试得分，也不代表开放域通用评测能力。
> 2. **4B 量化模型推理上限**：受限于 4B Q4_K_M 参数容量，面对极端复杂的跨章节反问、多步状态推演或长篇手写 Ascend C 核函数（如第 126 题）时，仍可能出现漏选、细节疏漏或概念幻觉。
> 3. **确定性流程验算的适用边界**：解题流程验算层仅覆盖常见标准前提下的计算题，遇到非常规约束或未明示假设时会主动弃权并交回语言模型作答。
> 4. **硬件与耗时差异**：多选题两阶段定向复核（`GPU_KB_MULTI_AUDIT=1`）在独显下平均约 10–17 秒/题，在**纯 CPU 笔记本上单题耗时可能显著更长**；追求更快响应时可用 `python run.py --no-audit` 关闭第二阶段复核，或接入在线模型。
> 5. **仅供学习复习参考**：本工具的所有回答均仅供参考与自我核对，遇到存疑结论或关键概念请务必点击引用溯源、以原课程课件和官方手册为准。

---

## 仓库目录结构

```text
├── run.py                        # 全平台自动识别入口（自动判断 OS 与硬件，首次自动配置并启动）
├── requirements.txt              # Python 依赖（仅需 numpy）
├── scripts/                      # 按平台分类的双击/终端脚本
│   ├── setup_env.py              # 跨平台核心环境配置脚本
│   ├── windows/                  # Windows (.bat): setup / start / start_cpu / setup_ai / download_models / rebuild_rag
│   ├── macos/                    # macOS (.command): setup / start / setup_ai / download_models
│   └── linux/                    # Linux (.sh): setup / start / setup_ai / download_models
├── src/                          # 核心源码（混合 RAG、流程验算器、两阶段多选复核、Web 服务）
├── app/                          # 前端 Web UI 与本地 KaTeX 静态资源
├── books/                        # 自编开源 Markdown 笔记（Ascend C 模板 + 核心原子事实推论手册）
└── data/                         # 离线知识库与向量/流程索引（knowledge.sqlite3 / procedures.* / rag_index.*）
```

---

## 常用环境变量（进阶调优）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `GPU_KB_USE_GPU` | `auto` | `auto`（自动检测独显/Metal）/ `1`（强制 GPU）/ `0`（纯 CPU） |
| `GPU_KB_PROC_MODE` | `auto` | `auto`（启用确定性流程验算）/ `shadow`（仅记录日志）/ `off`（关闭） |
| `GPU_KB_MULTI_AUDIT` | `1` | `1`（启用多选题两阶段定向复核，准确率最高）/ `0`（关闭以提速） |
| `LLAMA_ARG_CACHE_RAM` | `0` | 限制 llama.cpp RAM 缓存占用，低内存机器友好 |

---

## 免责声明

本仓库仅包含课程学习工具代码、自编知识卡片与检索索引，不含任何模型权重及第三方出版物原文件。所下载的 `Qwen3` 开源模型权重及 `llama.cpp` 运行时均遵循其各自官方开源协议。
