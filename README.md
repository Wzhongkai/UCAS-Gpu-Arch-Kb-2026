# GPU 架构与编程 · 离线混合 RAG 知识库与刷题助教

面向 **GPU 架构与编程（CUDA / Triton / OpenCL / 昇腾 CANN & Ascend C）** 课程的跨平台离线混合 RAG 知识库与刷题助教。  
仅用 **纯本地 `Qwen3-4B-Instruct-2507-Q4_K_M`（8K 上下文）** + 混合向量检索 + 规则/流程精确验算层 + 两阶段多选定向复核，零外置 API 即可实现高精度概念问答、公式/计算题验算、多选题核对与 Ascend C 编程辅助；同时兼容外置在线模型（Antigravity / Codex / DeepSeek 三级路由）。

> **仓库说明**：为遵守 GitHub 文件大小限制与版权规范，本仓库**不包含任何大模型 `.gguf` 权重、编译运行时、教学视频或扫描版原书 PDF/EPUB**，请运行仓库自带的一键配置脚本自动下载所需开源模型与 `llama.cpp` 运行时。

---

## 核心特性

1. **离线混合 RAG（Lexical + Qwen3-Embedding-0.6B RRF）**
   - 7,278 条向量化切片（课程课件 + 考点 + 教材索引 + 自编 Ascend C 语法模板 + 19 张预推理原子事实与中间推论卡片），支持 PPT 邻页 `P±1` 扩展、动态参考书配额与按选项前置检索。
2. **解题流程检索与约束验算层（Procedure RAG + `llama.cpp` Native `json_schema`）**
   - 覆盖 12 类 GPU 架构高频计算流程（SM 驻留块/占用率、全局内存扇区合并、Shared Memory Bank 冲突、Tiled GEMM 算术强度与共享内存、二维卷积内部/角点零填充、Roofline、流水线重叠、IEEE-754 等），纯 Python 精确验算并确定性绑定选项，杜绝 4B 心算翻车。
3. **两阶段多选题定向复核（Two-Pass Targeted Reject Audit）**
   - 第一阶段全局主张锚定四选核对（精准率 ~98.8%），第二阶段对疑似误杀或仅选 1 项的未选选项启动**专属单选项深度 RAG + 中立 `json_schema` 独立核对**，兼顾召回率与极低误选率。
4. **全平台支持（Windows / macOS / Linux）**
   - Windows 自动识别 Vulkan 独显加速（≥6 GiB VRAM）或平滑回退纯 CPU；macOS Apple Silicon 自动启用 Metal 加速；支持 KaTeX 数学公式渲染。

---

## 快速开始（Clone 后一键配置）

### 1. 克隆仓库
```bash
git clone https://github.com/Wzhongkai/UCAS-Arch-Kb-2026.git
cd UCAS-Arch-Kb-2026
```

### 2. 运行一键环境配置脚本（自动装 `numpy`、下载 `llama-server` 与开源 GGUF 模型）
- **Windows**：双击运行 `一键配置环境_Windows.bat`（或在终端执行 `python setup_env.py`；有独显想开启 Vulkan 加速可加 `--gpu`）
- **macOS / Linux**：
  ```bash
  chmod +x setup_env_mac_linux.sh start_rag_mac_linux.sh download_models.sh setup_ai.sh
  ./setup_env_mac_linux.sh
  ```

> 默认优先走国内 `hf-mirror.com` 镜像并支持断点续传与 SHA256 校验；如使用官方源可加 `--mirror hf`。  
> 若只使用在线 AI（DeepSeek / Codex / Antigravity），可加 `--skip-4b` 跳过 2.33 GB 离线模型下载。

### 3. 启动知识库
- **Windows**：双击 `启动RAG增强版.bat`（或纯 CPU 模式 `启动RAG增强版(纯CPU).bat`）
- **macOS / Linux**：`./start_rag_mac_linux.sh`

浏览器会自动打开本地 Web 界面（默认 `http://127.0.0.1:17640/`）。

---

## 仓库目录结构

```text
├── setup_env.py                  # 跨平台一键环境配置脚本（依赖 + llama-server + 模型下载）
├── 一键配置环境_Windows.bat        # Windows 一键配置入口
├── setup_env_mac_linux.sh        # macOS / Linux 一键配置入口
├── requirements.txt              # Python 依赖（仅需 numpy）
├── src/                          # 核心源码（混合 RAG、流程验算器、两阶段多选复核、Web 服务）
├── app/                          # 前端 Web UI 与本地 KaTeX 静态资源
├── books/                        # 自编开源 Markdown 笔记（Ascend C 模板 + 核心原子事实推论手册）
├── knowledge.sqlite3             # 课程课件与考点数据库
├── procedures.sqlite3            # 31 个通用解题流程卡片库
├── procedure_index.npz           # 解题流程向量索引
├── rag_index.npz / meta / json   # 7,278 块离线混合 RAG 向量索引与元数据
└── 启动RAG增强版*.bat / *.sh      # 各平台一键启动脚本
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
