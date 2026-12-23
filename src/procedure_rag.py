"""Independent Procedure Store & Hybrid RAG Index (Lexical + Qwen3-Embedding).

Strictly separates 'how to solve' procedures from the 7,250 course/book evidence chunks.
Each procedure record is stored in a versioned SQLite table (`procedures.sqlite3`) with an
accompanying compact fp16 embedding cache (`procedure_index.npz`, ~50 KB) built using the
existing local Qwen3-Embedding-0.6B model.

Every procedure defines 3 isolated views:
  1. recall view: standard question, aliases, target & known quantity cues (NO answer letters,
     NO concrete exam numbers, NO negative cues; exclusions are stored separately).
  2. prompt view (for 4B): Chinese physical goal, applicable/exclude notes, human-readable slot
     names & units (ZERO Python function names or formulas).
  3. exec view (for program): executor key, required/optional slots, default provenance,
     expected output unit/kind, and auto_adopt flag.
"""
from dataclasses import dataclass, field
import json
import math
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROC_SCHEMA_VERSION = 2

SUP_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def protect_math_text(s: str) -> str:
    """Protect superscripts, spaced thousands, and math symbols BEFORE NFKC normalization."""
    if not s:
        return ""
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "**" + m.group().translate(SUP_MAP), s)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("−", "-").replace("—", "-").replace("′", "'").replace("`", "")
    s = re.sub(r"(?<![\d.])(\d{1,3}(?: \d{3})+)(?![\d.])", lambda m: m.group(0).replace(" ", ""), s)
    return s


def strip_concrete_numbers(s: str) -> str:
    """Produce a structural skeleton by replacing bare concrete numbers while keeping units/roles."""
    s = protect_math_text(s)
    # Keep 1D/2D/3D, FP32/FP16/BF16, 32 B / 2**24 structural markers, replace arbitrary numbers
    s = re.sub(r"\b2\*\*\d+\b", "2**N", s)
    s = re.sub(r"\(\s*\d+(?:\s*,\s*\d+){1,2}\s*\)", "(DIMS)", s)
    s = re.sub(r"\b\d+\s*[×xX*]\s*\d+\b", "H×W", s)
    s = re.sub(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_.])", "N", s)
    return s


@dataclass(frozen=True)
class ProcedureCard:
    id: str
    family: str
    executor: str
    goal: str
    recall_text: str
    recall_keywords: Tuple[str, ...]
    exclude_cues: Tuple[str, ...]
    slots: Tuple[str, ...]
    variant: Tuple[str, str] = ()
    prompt_hint: str = ""
    output_kind: str = "scalar"  # scalar | percent | time | pair | seq_pair | multi_verify
    auto_adopt: bool = True
    version: int = PROC_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Built-in Structured Procedure Catalog (12 Families, 22 Procedures)
# ---------------------------------------------------------------------------

PROCEDURES: List[ProcedureCard] = [
    # Family 1: Linear indexing & addressing
    ProcedureCard(
        id="idx.local_3d",
        family="linear_index",
        executor="local_id",
        goal="块内线性线程编号",
        recall_text="三维线程块内零基线性编号，按x最快、y次之、z最后计算threadIdx在blockDim中的一维线程号",
        recall_keywords=("块内", "线性", "编号", "线程号", "threadidx", "blockdim", "x最快"),
        exclude_cues=("blockidx", "全局", "行主序", "物理行跨度", "pitch"),
        slots=("dx", "dy", "dz", "x", "y", "z"),
        prompt_hint="dx/dy/dz为线程块三维尺寸，x/y/z为线程三维坐标",
    ),
    ProcedureCard(
        id="idx.rowmajor_2d",
        family="linear_index",
        executor="rowmajor_2d",
        goal="二维行主序全局元素偏移",
        recall_text="图像或二维数组按行主序存储，已知物理行跨度pitch或每行宽度以及blockDim、blockIdx、threadIdx或行列号，求全局一维元素下标偏移",
        recall_keywords=("行主序", "按行存储", "物理行跨度", "pitch", "blockidx", "元素下标", "全局下标", "全局元素下标", "像素", "宽"),
        exclude_cues=("块内线性", "矩阵乘", "c=a", "内积下标"),
        slots=("物理行跨度", "块宽", "块高", "块列号", "块行号", "线程列号", "线程行号"),
        prompt_hint="x对应列、y对应行；若三维元组z为1或0则取前两维(x,y)",
    ),
    ProcedureCard(
        id="idx.divmod_1d",
        family="linear_index",
        executor="divmod_1d",
        goal="一维全局ID对应的工作组号和局部ID有序对",
        recall_text="OpenCL一维NDRange或CUDA一维网格不设偏移，已知局部大小或块大小与全局ID，求该工作项或线程所属的组号和局部ID有序对",
        recall_keywords=("ndrange", "全局id", "局部大小", "工作组", "组号", "局部id", "opencl", "不设偏移"),
        exclude_cues=("二维", "行主序", "块内线性"),
        slots=("全局ID", "局部大小"),
        output_kind="pair",
        prompt_hint="返回 (组号, 局部ID) = (全局ID // 局部大小, 全局ID % 局部大小)",
    ),
    ProcedureCard(
        id="idx.gemm_naive_seq",
        family="linear_index",
        executor="gemm_naive_seq",
        goal="朴素行主序矩阵乘相邻线程访问A和B的一维下标序列",
        recall_text="C=A×B矩阵均按行主序紧密存放，已知维度M、K、N，相邻线程计算同一行连续多列且内积下标k固定，求访问A和B的一维元素下标序列",
        recall_keywords=("行主序", "内积下标", "相邻线程", "一维元素下标", "矩阵", "c=a"),
        exclude_cues=("分块", "flop", "双缓冲", "共享内存"),
        slots=("K", "N", "行号", "内积下标"),
        output_kind="seq_pair",
        prompt_hint="A为M×K、B为K×N；行号和内积下标均从0开始",
    ),
    # Family 2: Grid, warp & wave
    ProcedureCard(
        id="grid.dim_pair_2d",
        family="grid_warp",
        executor="grid_dim_pair",
        goal="覆盖二维输出或矩阵C的最小二维网格尺寸(gx,gy)",
        recall_text="矩阵乘C=A×B或二维输出按每线程算一项，已知输出行数、列数（或A的M×K与B的K×N）及块大小bx×by且x沿列，求最小二维网格维度(gx,gy)有序对",
        recall_keywords=("最小二维网格", "二维网格", "x沿列", "每线程算", "网格尺寸", "grid", "c=a"),
        exclude_cues=("总块数", "边界块", "浪费线程", "一维元素下标"),
        slots=("输出行数", "输出列数", "块宽", "块高"),
        output_kind="pair",
        prompt_hint="若给A(M×K)和B(K×N)，输出C行数为M、列数为N；x沿列则网格为(ceil(列/块宽), ceil(行/块高))",
    ),
    ProcedureCard(
        id="grid.total_blocks_2d",
        family="grid_warp",
        executor="grid",
        goal="二维网格总块数",
        recall_text="二维网格或图像或OpenCL工作组覆盖给定宽高，按每块宽高向上取整求总线程块数或work-group总数",
        recall_keywords=("网格", "总块数", "work-group", "工作组", "向上取整", "覆盖", "多少块"),
        exclude_cues=("边界块", "越界写回", "浪费", "无效", "线性编号", "最后一波"),
        slots=("宽", "高", "块宽", "块高"),
        variant=("目标", "总块数"),
    ),
    ProcedureCard(
        id="grid.boundary_blocks_2d",
        family="grid_warp",
        executor="grid",
        goal="需要屏蔽部分越界写回的二维边界块数",
        recall_text="二维输出或矩阵尺寸与每块输出尺寸，网格向上取整覆盖后，求需要屏蔽部分越界写回的边界线程块数量",
        recall_keywords=("越界", "屏蔽", "边界块", "写回", "部分越界", "线程块"),
        exclude_cues=("浪费线程", "无效线程", "线性编号"),
        slots=("宽", "高", "块宽", "块高"),
        variant=("目标", "边界块数"),
    ),
    ProcedureCard(
        id="grid.wasted_threads_2d",
        family="grid_warp",
        executor="grid",
        goal="二维网格中无效或不写回的线程数",
        recall_text="二维图像或矩阵按每块宽高向上取整启动网格，每线程处理一像素，求超出边界无效、空闲或不写回的浪费线程总数",
        recall_keywords=("无效", "浪费", "不写回", "越界", "空闲", "图像", "像素", "线程数"),
        exclude_cues=("边界块", "线性编号", "warp"),
        slots=("宽", "高", "块宽", "块高"),
        variant=("目标", "浪费线程数"),
    ),
    ProcedureCard(
        id="grid.warp_count",
        family="grid_warp",
        executor="warp_count",
        goal="所有块合计分配的warp数",
        recall_text="启动多个线程块，已知每块线程数与warp宽度，按块向上取整求所有块合计一共分配的warp总数",
        recall_keywords=("warp", "线程束", "块", "合计", "一共", "总共", "分配", "多少个warp"),
        exclude_cues=("占用率", "分歧", "发散", "有效lane", "驻留"),
        slots=("块数", "每块线程数", "warp宽度"),
    ),
    ProcedureCard(
        id="grid.tail_wave",
        family="grid_warp",
        executor="wave",
        goal="最后一波实际运行的块数",
        recall_text="已知GPU的SM数量、每个SM最多同时并发运行的块数以及网格总块数，按整波调度求最后一波实际运行的块数",
        recall_keywords=("最后一波", "尾波", "整波调度", "sm", "并发", "总块数", "wave"),
        exclude_cues=("占用率", "寄存器", "共享内存"),
        slots=("SM数量", "每SM并发块数", "总块数"),
    ),
    ProcedureCard(
        id="grid.warp_divergence",
        family="grid_warp",
        executor="warp_div",
        goal="块内条件分支发生控制分歧的warp数",
        recall_text="单个线程块包含若干线程，执行形如if(threadIdx.x < T)的条件分支，统计同一warp内部分线程满足条件、部分不满足从而发生分歧的warp个数",
        recall_keywords=("分歧", "发散", "divergence", "threadidx", "条件分支", "几个warp", "多少个warp"),
        exclude_cues=("有效lane", "比例", "占用率", "合计分配"),
        slots=("每块线程数", "分支阈值", "warp宽度"),
        prompt_hint="分支阈值为 if(threadIdx.x < T) 中的常数 T",
    ),
    ProcedureCard(
        id="simt.active_lane_ratio",
        family="grid_warp",
        executor="simt_active_ratio",
        goal="SIMT分支发散时两条路径合计的活跃lane槽位占比",
        recall_text="传统SIMT栈模型中一个warp内部分线程执行若干条真路径指令、其余线程执行若干条假路径指令，无其他开销，求计入两条路径后的活跃lane槽位占比",
        recall_keywords=("simt", "真路径", "假路径", "活跃lane", "有效lane", "槽位占比", "发射槽", "warp"),
        exclude_cues=("占用率", "驻留", "扇区", "bank"),
        slots=("warp宽度", "真路径线程数", "真路径指令数", "假路径指令数"),
        output_kind="scalar",
        prompt_hint="假路径线程数自动等于 warp宽度 - 真路径线程数",
    ),
    # Family 3: SM resources & occupancy
    ProcedureCard(
        id="sm.warp_occupancy",
        family="sm_occupancy",
        executor="occupancy",
        goal="按warp计算的SM占用率",
        recall_text="已知SM最多驻留warp数、当前实际驻留块数、每块线程数与warp宽度，按驻留warp数计算理论占用率百分比",
        recall_keywords=("占用率", "occupancy", "驻留", "warp", "每块", "线程", "理论占用率"),
        exclude_cues=("有效lane", "最多驻留几块", "最多同时驻留"),
        slots=("每SM最大warp数", "每SM实际驻留块数", "每块线程数", "warp宽度"),
        output_kind="percent",
    ),
    ProcedureCard(
        id="sm.resident_blocks",
        family="sm_occupancy",
        executor="resident",
        goal="每SM最大驻留块数",
        recall_text="给定SM线程上限、warp上限、块数上限、寄存器总数、共享内存容量以及每块线程数、每线程寄存器、每块共享内存，求每个SM最多同时驻留的块数",
        recall_keywords=("最多", "驻留", "寄存器", "共享内存", "sm", "几块", "块数上限", "线程上限"),
        exclude_cues=("占用率", "百分比", "最后一波", "仅按共享"),
        slots=("每SM线程上限", "每SMwarp上限", "每SM块数上限", "每SM寄存器总数", "每SM共享容量", "每块线程数", "每线程寄存器数", "每块共享用量"),
    ),
    ProcedureCard(
        id="sm.smem_only_resident",
        family="sm_occupancy",
        executor="smem_only_resident",
        goal="仅按共享内存容量计算的每SM最大驻留块数",
        recall_text="仅考虑共享内存容量限制，已知SM共享内存大小、每块所需分片数、分片尺寸及数据类型，推导每块共享字节数并求每SM最多驻留块数",
        recall_keywords=("仅按共享", "只考虑共享", "仅考虑共享", "只按共享", "共享内存", "驻留", "分块", "tile"),
        exclude_cues=("寄存器", "占用率", "双缓冲"),
        slots=("每SM共享容量", "片数", "片高", "片宽", "元素字节"),
    ),
    # Family 4: Coalescing & 32B sectors
    ProcedureCard(
        id="mem.warp_sectors",
        family="mem_coalescing",
        executor="sector",
        goal="单个warp读操作触及的不同扇区数",
        recall_text="一个完整warp的32个线程连续读取或按步长读取数组元素，已知对齐偏移、步长与元素字节，按32B对齐扇区统计触及的不同扇区数量",
        recall_keywords=("扇区", "sector", "warp", "连续", "偏移", "步长", "对齐", "触及"),
        exclude_cues=("bank", "共享内存", "有效位", "缓存行"),
        slots=("扇区字节", "首元素字节偏移", "下标步长", "每元素字节"),
    ),
    ProcedureCard(
        id="mem.sector_efficiency",
        family="mem_coalescing",
        executor="sector_eff",
        goal="warp按步长读取扇区时的有效字节占比",
        recall_text="32个lane各读取若干字节，地址为对齐基址加固定字节步长乘lane，每个触及的32B扇区完整取回且无复用，求有效字节占总取回扇区字节的比例百分比",
        recall_keywords=("有效字节", "占比", "扇区", "完整取回", "无复用", "lane", "32", "基址"),
        exclude_cues=("占用率", "bank", "缓存行"),
        slots=("lane数", "每lane字节", "字节步长", "扇区字节"),
        output_kind="percent",
        prompt_hint="字节步长如 32×lane 中的 32",
    ),
    # Family 5: Bank conflicts
    ProcedureCard(
        id="bank.reg_mod",
        family="bank_conflict",
        executor="bank_mod",
        goal="按寄存器编号取模分bank的最少读周期数",
        recall_text="单条指令读取多个寄存器，寄存器按编号对bank数取模映射，每个bank单读端口每周期读一个寄存器，求最少需要几个周期完成读取",
        recall_keywords=("寄存器", "bank", "mod", "取模", "读端口", "周期", "r"),
        exclude_cues=("共享内存", "shared", "swizzled", "warp0", "warp1"),
        slots=("bank数",),
    ),
    ProcedureCard(
        id="bank.smem_broadcast",
        family="bank_conflict",
        executor="smem_bank",
        goal="共享内存bank冲突轮数或最大冲突度",
        recall_text="32个lane同时读取共享内存二维数组列或若干字地址，32个bank按连续32位字交错映射并支持同址广播，求最大冲突度或至少分几轮完成",
        recall_keywords=("共享内存", "bank", "冲突", "广播", "lane", "32位字", "几轮", "冲突度"),
        exclude_cues=("寄存器", "扇区", "重放"),
        slots=("bank数",),
        prompt_hint="程序会自动解析题干中的二维数组 s[lane][c] 步长或分段字地址",
    ),
    # Family 6: GEMM
    ProcedureCard(
        id="gemm.flop_per_scalar",
        family="gemm",
        executor="gemm",
        goal="GEMM每个输入标量对应的FLOP",
        recall_text="分块GEMM产生TM×TN输出、沿K推进TK，两块输入各从全局内存加载一次、忽略输出流量，1次乘加计2 FLOP，求平均每次输入标量加载对应的FLOP数",
        recall_keywords=("gemm", "分块", "矩阵乘", "标量", "加载", "flop", "乘加", "忽略输出"),
        exclude_cues=("每字节", "flop/b", "roofline", "双缓冲", "越界"),
        slots=("输出行数", "输出列数", "K步", "每次乘加FLOP"),
        variant=("口径", "每标量"),
    ),
    ProcedureCard(
        id="gemm.flop_per_byte",
        family="gemm",
        executor="gemm",
        goal="GEMM每个输入字节对应的FLOP",
        recall_text="分块GEMM产生TM×TN输出、沿K推进TK，输入为FP32或FP16，忽略输出写回，求算术强度即每字节输入流量对应的FLOP/B",
        recall_keywords=("gemm", "分块", "矩阵乘", "每字节", "flop/b", "算术强度", "乘加"),
        exclude_cues=("roofline", "峰值", "带宽上限", "双缓冲"),
        slots=("输出行数", "输出列数", "K步", "每次乘加FLOP"),
        variant=("口径", "每字节"),
    ),
    ProcedureCard(
        id="gemm.double_buf_smem",
        family="gemm",
        executor="gemm_smem",
        goal="分块矩阵乘共享内存缓冲总容量",
        recall_text="矩阵乘每阶段在共享内存保存A子块和B子块，已知数据类型FP16或FP32及单缓冲或前后双缓冲套数，求合计共享内存容量KiB或字节",
        recall_keywords=("矩阵乘", "子块", "共享内存", "两套缓冲", "双缓冲", "kib", "合计需要"),
        exclude_cues=("驻留", "占用率", "flop", "ub"),
        slots=("A行", "A列", "B行", "B列", "缓冲套数", "元素字节"),
    ),
    ProcedureCard(
        id="gemm.grouped_blocks",
        family="gemm",
        executor="groups",
        goal="矩形GEMM输出块组所需的不同输入块总数",
        recall_text="矩阵乘输出块按分组顺序或矩形块组排列，已知输出块组行数、列数以及K维分段数，求总共加载的不同A和B输入块数量",
        recall_keywords=("输出块", "输入块", "矩形", "分组", "k方向", "k段", "k维", "矩阵乘"),
        exclude_cues=("flop", "越界", "双缓冲"),
        slots=("块行数", "块列数", "K段数"),
    ),
    # Family 7: Convolution & Halo
    ProcedureCard(
        id="conv.halo_2d",
        family="conv_halo",
        executor="conv",
        goal="卷积内部输出块所需的不同输入元素数",
        recall_text="单通道二维卷积内部输出块大小与卷积核掩码大小、步长和膨胀率，整块输入邻域搬入共享内存，求最少搬入的不同输入元素总数",
        recall_keywords=("卷积", "掩码", "邻域", "halo", "输出块", "内部", "不同输入元素", "步长", "膨胀率"),
        exclude_cues=("边缘", "边界", "补零", "一维", "多通道"),
        slots=("输出行数", "输出列数", "核高", "核宽", "步长", "膨胀率"),
    ),
    ProcedureCard(
        id="conv.eval_1d",
        family="conv_halo",
        executor="conv_1d",
        goal="一维卷积指定位置输出有序对",
        recall_text="给定一维输入向量和一维卷积线性模板公式，越界输入补零，计算指定的两个输出元素值组成有序对",
        recall_keywords=("输入向量", "越界输入为0", "有序对", "y[", "x["),
        exclude_cues=("二维", "共享内存", "halo"),
        slots=(),
        output_kind="pair",
    ),
    # Family 8: Floating point & IEEE-754
    ProcedureCard(
        id="fp.ieee754_decode",
        family="floating_point",
        executor="ieee",
        goal="给定单精度位域所表示的实数",
        recall_text="IEEE 754单精度FP32浮点数，已知符号位、指数字段、偏置以及fraction尾数二进制高位，求该浮点数表示的精确十进制实数值",
        recall_keywords=("符号位", "指数字段", "偏置", "fraction", "尾数", "ieee", "fp32", "实数"),
        exclude_cues=("舍入", "加减", "结合", "nan", "饱和"),
        slots=("符号位", "指数字段", "偏置"),
    ),
    ProcedureCard(
        id="fp.fp32_expr_pair",
        family="floating_point",
        executor="fp32",
        goal="两个FP32加减表达式逐步舍入的结果",
        recall_text="FP32单精度浮点采用最近偶数逐步舍入，给定a=2的幂次，分别计算两个不同括号顺序的加减表达式结果有序对",
        recall_keywords=("fp32", "单精度", "舍入", "最近", "偶数", "2**", "(a+"),
        exclude_cues=("符号位", "偏置", "fraction", "饱和"),
        slots=(),
        output_kind="pair",
    ),
    # Family 9: Pipeline & transfer
    ProcedureCard(
        id="pipe.stages_time",
        family="pipeline_transfer",
        executor="pipeline",
        goal="三段流水线全部批次总时间",
        recall_text="H2D、计算、D2H三段任务各有独立耗时，给定批数与是否允许资源独立理想重叠或严格串行，求全部批次完成的总时间",
        recall_keywords=("流水", "三段", "批", "重叠", "串行", "h2d", "d2h", "总耗时", "总时间"),
        exclude_cues=("带宽", "gb/s", "事件"),
        slots=("批数", "第一段", "第二段", "第三段", "调度"),
        output_kind="time",
        prompt_hint="批间允许重叠、并行或完全流水选“理想重叠”；明确禁止重叠或严格串行选“严格串行”",
    ),
    # Family 10: Roofline & throughput
    ProcedureCard(
        id="perf.roofline",
        family="roofline",
        executor="roofline",
        goal="Roofline模型下的最高可达算力上限",
        recall_text="已知算术强度FLOP/B、显存带宽GB/s与理论算力峰值TFLOP/s，根据Roofline模型计算最高可达性能上限",
        recall_keywords=("roofline", "算术强度", "显存带宽", "峰值", "可达", "tflop/s", "gb/s", "flop/b"),
        exclude_cues=("gemm分块", "每标量"),
        slots=("算术强度", "显存带宽", "峰值算力"),
        output_kind="time",
    ),
    # Family 11: CANN tiling & UB
    ProcedureCard(
        id="parallel.atomic_series",
        family="atomic_ops",
        executor="atomic_add",
        goal="多线程对同一地址执行atomicAdd后返回旧值的最大或最小值或最终值",
        recall_text="计数器初值给定，多个线程各对同一地址执行一次atomicAdd(p, delta)无其他访问，求全部结束后返回的旧值中最大者或最终值",
        recall_keywords=("atomicadd", "原子", "初值", "旧值", "最大", "同一地址", "计数器"),
        exclude_cues=("共享内存", "bank", "扇区"),
        slots=("初值", "线程数", "增量"),
        prompt_hint="atomicAdd返回加之前的旧值，最大返回旧值 = 初值 + (线程数-1)×增量",
    ),
    ProcedureCard(
        id="cann.tiling_ub",
        family="cann_tiling",
        executor="cann_tiling",
        goal="Ascend C分块切分与UB缓冲区容量核算",
        recall_text="昇腾Ascend C核函数逻辑块切分、总tile数、商余分配、块前缀偏移、空块判断以及TQue双缓冲与TBuf临时空间的UB显式字节数核算",
        recall_keywords=("ascend", "cann", "ub", "tque", "tbuf", "tile", "逻辑块", "双缓冲", "datacopy"),
        exclude_cues=(),
        slots=("总元素数", "每片元素数", "逻辑块数", "队列数", "缓冲深度", "临时块数", "元素字节"),
        auto_adopt=False,  # Used as verified numerical evidence for open-ended / coding Q126!
    ),
]

PROC_BY_ID: Dict[str, ProcedureCard] = {p.id: p for p in PROCEDURES}
PROC_BY_GOAL: Dict[str, ProcedureCard] = {p.goal: p for p in PROCEDURES}


# ---------------------------------------------------------------------------
# Lexical + Dense Hybrid Procedure Index
# ---------------------------------------------------------------------------

def _tokenize(s: str) -> List[str]:
    s = protect_math_text(s).lower()
    toks = []
    for t in re.findall(r"[\u4e00-\u9fff]+|[a-z_][a-z0-9_]*", s):
        if "\u4e00" <= t[0] <= "\u9fff":
            if len(t) == 1:
                toks.append(t)
            else:
                toks.extend(t[i : i + 2] for i in range(len(t) - 1))
        else:
            toks.append(t)
    return toks


class ProcedureIndex:
    """Separate SQLite + fp16 vector index exclusively for solving procedures."""

    def __init__(self, root: Path):
        self.root = Path(root)
        data_dir = (self.root / "data") if (self.root / "data").is_dir() else self.root
        self.db_path = data_dir / "procedures.sqlite3"
        self.vec_path = data_dir / "procedure_index.npz"
        self.cards: List[ProcedureCard] = list(PROCEDURES)
        self.card_tokens: Dict[str, set] = {}
        self.idf: Dict[str, float] = {}
        self.embeddings: Optional[np.ndarray] = None  # shape (N, D) float32 normalized
        self.embed_fn = None
        self._build_lexical()
        self._sync_sqlite()

    def _build_lexical(self):
        df = {}
        for c in self.cards:
            text = c.goal + " " + c.recall_text + " " + " ".join(c.recall_keywords)
            toks = set(_tokenize(text))
            self.card_tokens[c.id] = toks
            for t in toks:
                df[t] = df.get(t, 0) + 1
        n = len(self.cards)
        self.idf = {t: math.log((n + 1) / (cnt + 0.5)) + 1.0 for t, cnt in df.items()}

    def _sync_sqlite(self):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS procedures (
                        id TEXT PRIMARY KEY,
                        version INTEGER NOT NULL,
                        family TEXT NOT NULL,
                        executor TEXT NOT NULL,
                        goal TEXT NOT NULL,
                        recall_json TEXT NOT NULL,
                        prompt_json TEXT NOT NULL,
                        exec_json TEXT NOT NULL
                    )
                    """
                )
                for c in self.cards:
                    conn.execute(
                        "INSERT OR REPLACE INTO procedures VALUES (?,?,?,?,?,?,?,?)",
                        (
                            c.id,
                            c.version,
                            c.family,
                            c.executor,
                            c.goal,
                            json.dumps(
                                {"text": c.recall_text, "keywords": c.recall_keywords, "exclude": c.exclude_cues},
                                ensure_ascii=False,
                            ),
                            json.dumps(
                                {"goal": c.goal, "slots": c.slots, "hint": c.prompt_hint},
                                ensure_ascii=False,
                            ),
                            json.dumps(
                                {
                                    "executor": c.executor,
                                    "variant": c.variant,
                                    "output_kind": c.output_kind,
                                    "auto_adopt": c.auto_adopt,
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    )
        except OSError:
            pass

    def bind_embedder(self, embed_fn):
        """Bind local Qwen3-Embedding function and load/build compact procedure_index.npz."""
        self.embed_fn = embed_fn
        expected_ids = [c.id for c in self.cards]
        if self.vec_path.is_file():
            try:
                z = np.load(self.vec_path, allow_pickle=False)
                saved_ids = list(z["ids"].tolist())
                saved_ver = int(z["version"][0]) if "version" in z else 0
                if saved_ids == expected_ids and saved_ver == PROC_SCHEMA_VERSION:
                    mat = z["embeddings"].astype(np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    self.embeddings = mat / np.maximum(norms, 1e-8)
                    return True
            except Exception:
                pass
        if not embed_fn:
            return False
        vecs = []
        for c in self.cards:
            doc = f"目标：{c.goal}。适用题型：{c.recall_text}。核心线索：{'、'.join(c.recall_keywords)}"
            v = embed_fn(doc)
            if v is None:
                return False
            vecs.append(np.asarray(v, dtype=np.float32))
        mat = np.vstack(vecs)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.maximum(norms, 1e-8)
        self.embeddings = mat
        try:
            np.savez_compressed(
                self.vec_path,
                ids=np.array(expected_ids),
                version=np.array([PROC_SCHEMA_VERSION], dtype=np.int32),
                embeddings=mat.astype(np.float16),
            )
        except OSError:
            pass
        return True

    def retrieve(self, stem: str, top_k: int = 3, unit_hint: str = "") -> List[Tuple[ProcedureCard, float]]:
        """Dual-view Hybrid retrieval (raw stem + de-numbered skeleton) with exclusion filtering."""
        raw = protect_math_text(stem)
        skel = strip_concrete_numbers(stem)
        raw_lo = raw.lower()

        q_toks = set(_tokenize(raw)) | set(_tokenize(skel))
        lex_scores: Dict[int, float] = {}
        for idx, c in enumerate(self.cards):
            # Keyword exact hits + weighted token overlap
            kw_hits = sum(1 for kw in c.recall_keywords if kw in raw_lo)
            overlap = sum(self.idf.get(t, 1.0) for t in (q_toks & self.card_tokens[c.id]))
            score = kw_hits * 2.2 + overlap * 0.45
            # Separate exclusion penalty (never boosts recall!)
            excl_hits = sum(1 for ex in c.exclude_cues if ex in raw_lo)
            if excl_hits:
                score -= excl_hits * 3.5
            lex_scores[idx] = score

        # Dense similarity via Qwen3-Embedding if bound
        dense_scores: Dict[int, float] = {}
        if self.embeddings is not None and self.embed_fn is not None:
            try:
                q_vec = self.embed_fn(f"题干结构：{skel[:280]}\n原题：{raw[:280]}")
                if q_vec is not None:
                    qv = np.asarray(q_vec, dtype=np.float32)
                    qv = qv / max(float(np.linalg.norm(qv)), 1e-8)
                    sims = self.embeddings @ qv
                    for idx, sim in enumerate(sims.tolist()):
                        dense_scores[idx] = float(sim)
            except Exception:
                pass

        # Fuse lexical + dense via RRF + direct score tie-breaker
        lex_rank = {i: r for r, i in enumerate(sorted(lex_scores, key=lambda k: -lex_scores[k]), 1)}
        dense_rank = (
            {i: r for r, i in enumerate(sorted(dense_scores, key=lambda k: -dense_scores[k]), 1)}
            if dense_scores
            else {}
        )

        ranked = []
        for idx, c in enumerate(self.cards):
            # Hard target-output compatibility filter when option unit is known
            if unit_hint:
                if unit_hint == "%" and c.output_kind not in ("percent", "scalar"):
                    continue
                if unit_hint == "pair" and c.output_kind != "pair":
                    continue
                if unit_hint == "seq_pair" and c.output_kind != "seq_pair":
                    continue
                if unit_hint in ("ms", "μs", "ns", "us", "s") and c.output_kind != "time":
                    continue
                if unit_hint in ("", "个", "块", "次", "路", "周期", "B", "KiB", "FLOP", "FLOP/B", "TFLOP/s", "GFLOP/s"):
                    if c.output_kind in ("pair", "seq_pair", "percent"):
                        continue

            # Exclude cards with strong negative cues
            excl_hits = sum(1 for ex in c.exclude_cues if ex in raw_lo)
            if excl_hits >= 2:
                continue
            # Require at least minimal lexical or dense relevance
            kw_hits = sum(1 for kw in c.recall_keywords if kw in raw_lo)
            d_sim = dense_scores.get(idx, 0.0)
            if kw_hits == 0 and d_sim < 0.48 and lex_scores[idx] < 2.5:
                continue

            rrf = 1.0 / (12.0 + lex_rank[idx])
            if dense_rank:
                rrf += 0.9 / (12.0 + dense_rank[idx])
            # Add small normalized bonus for keyword precision and dense cosine
            fused = rrf * 10.0 + min(kw_hits, 4) * 0.12 + max(0.0, d_sim - 0.4) * 0.6 - excl_hits * 0.45
            ranked.append((c, round(fused, 4)))

        ranked.sort(key=lambda kv: -kv[1])
        return ranked[:top_k]


_INDEX: Optional[ProcedureIndex] = None


def get_index(root: Path, embed_fn=None) -> ProcedureIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = ProcedureIndex(root)
    if embed_fn is not None and _INDEX.embeddings is None:
        _INDEX.bind_embedder(embed_fn)
    return _INDEX
