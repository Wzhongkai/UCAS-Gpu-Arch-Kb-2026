"""Independent checks of parameter binding, abstention and transfer to new inputs."""

from pathlib import Path
import itertools
import random
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import exercise_templates as methods
import exercise_tools as tools
import search


def check(stem, options, shared=""):
    raw = "（单选）" + stem + "".join(f"\n{k}. {v}" for k, v in zip("ABCDEF", options))
    parsed = search.parse(raw)
    return methods.lookup(parsed["stem"], shared, parsed)


class TemplateTests(unittest.TestCase):
    def test_catalog(self):
        cards = methods.records()
        self.assertEqual(
            set(cards), {"kernel-" + k for k in methods.KERNEL} | {"calc-" + k for k in methods.CALC}
        )
        for k, v in cards.items():
            self.assertEqual(methods.match(v["title"])["id"], k)
            self.assertNotIn("最终答案", v["body"])
        self.assertIsNone(methods.match("怎样选择 CUDA 版本？"))
        self.assertIsNone(methods.match("什么是 FFT？", "统一约定：same 卷积，掩码不翻转。"))
        self.assertIsNone(methods.match("Ascend C 计算分块卷积输入块的分歧 warp"))

    def test_permutation_and_transfer(self):
        for n, b in [(97, 24), (78, 39), (733, 87)]:
            expected = len(range(0, n, b))
            stem = f"数组长度为 {n}，每个线程块含 {b} 个线程，每线程负责一个元素。至少需要多少个线程块？"
            for options in itertools.permutations((expected, expected + 1, expected + 3, expected - 1)):
                card, _, guide, rule = check(stem, options)
                self.assertEqual(card["id"], "calc-launch")
                self.assertEqual(guide["values"], [n, b, 32])
                self.assertEqual(rule["pick"], "ABCD"[options.index(expected)])

    def test_pairs_with_renamed_variables(self):
        src = """向量长 515，每块 60 个线程，要求最小覆盖。
        __global__ void fn(int* out, int n) {
            int left=2*blockIdx.x*blockDim.x+threadIdx.x;
            int right=left+blockDim.x;
            if(left<n) out[left]=8;
            if(right<n) out[right]=8;
        }"""
        for n in [480, 481, 515, 540, 541, 599]:
            text = src.replace("515", str(n))
            start = list(range(0, n, 120))[-1]
            expected = sum(start + t + 60 < n for t in range(60))
            card, _, _, rule = check("末块有几个线程写两项？", [91, expected, 111], text)
            self.assertEqual(card["id"], "kernel-paired")
            self.assertEqual(rule["pick"], "B")
        self.assertIsNone(
            check("末块有几个线程写两项？", [0, 1, 2], src.replace("left+blockDim.x", "left+1"))[-1]
        )

    def test_grouping_oracle(self):
        rng = random.Random(2801)
        for _ in range(120):
            b = rng.choice([15, 31, 32, 47, 64, 128, 512])
            w = rng.choice([8, 16, 32, 64])
            v = rng.randrange(1, 23)
            masks = [(t % v == 0) for t in range(b)]
            chunks = [masks[i : i + w] for i in range(0, b, w)]
            self.assertEqual(
                tools.warps(b, w, lambda t: t % v == 0),
                (sum(masks), sum(any(c) and not all(c) for c in chunks), sum(not any(c) for c in chunks)),
            )

    def test_grid_vs_bruteforce(self):
        for width, height, bx, by in [(33, 17, 8, 7), (97, 75, 16, 8), (51, 68, 32, 8), (64, 16, 32, 4)]:
            mixed = 0
            for top in range(0, height, by):
                for left in range(0, width, bx):
                    cond = [x + left < width and y + top < height for y in range(by) for x in range(bx)]
                    for t in range(0, len(cond), 32):
                        mixed += len(set(cond[t : t + 32])) > 1
            stem = f"图像 {width}×{height}，块 {bx}×{by}，最小覆盖。判断 x<宽 且 y<高，分歧 warp 数？"
            card, _, guide, result = check(stem, [mixed + 1, mixed, mixed + 2])
            self.assertEqual(guide["values"], [width, height, bx, by, 32])
            self.assertEqual(result["pick"], "B")

    def test_distinct_reductions(self):
        for form, mixed in [("交错", 4), ("连续折半", 0)]:
            _, _, guide, result = check(
                f"128 线程做{form}归约。第 2 轮多少个 warp 在加法条件处分歧？", [0, 1, 4]
            )
            self.assertEqual(result["pick"], "C" if mixed else "A")
            if mixed:
                self.assertIsNone(guide)
            else:
                self.assertEqual(guide["values"], [128, 32, 32])

    def test_ambiguous_and_missing(self):
        stem = "向量长 409，每块 50 线程，一线程一项，最少需要多少个线程块？"
        for options in ([9, 9.0, 10], [9, "10 KiB", 11], [11, 12, 13]):
            self.assertIsNone(check(stem, options)[-1])
        for change in [
            stem.replace("409", "未指定"),
            stem.replace("一线程一项", "每线程三项"),
            stem.replace("50", "0"),
            stem + "每块 70 线程。",
            stem.replace("最少", "假设改为"),
        ]:
            self.assertIsNone(check(change, [9, 10, 11])[-1])
        self.assertNotIsInstance(
            tools.target("多少个元素", "条件不足", ("元素", 2), ("多少", 6)), tools.Evidence
        )

    def test_rounding_requires_explicit_precision(self):
        parsed = search.parse("（单选）占比（%）？\nA. 3.12\nB. 3.13\nC. 0.03125")
        evidence = tools.Evidence("1/32", Fraction(25, 8), "%")
        self.assertIsNone(tools.bind(parsed, evidence, "unit"))
        self.assertEqual(tools.bind(parsed, evidence, "unit", "四舍五入至小数点后两位")["pick"], "B")
        parsed["multiple"] = True
        self.assertIsNone(tools.bind(parsed, evidence, "unit", "保留两位"))

    def test_bottleneck_and_intensity_are_joint(self):
        stem = "每项做 96 FLOP，全局读写合计 8 个 FP32。峰值 800 GFLOP/s，带宽 400 GB/s。Roofline 算术强度与瓶颈是？"
        options = ["3 FLOP/B，带宽受限", "2 FLOP/B，算力受限", "3 FLOP/B，算力受限"]
        _, _, guide, result = check(stem, options)
        self.assertEqual(guide["values"], [96, 8, 4, 0.8, 400])
        self.assertEqual(result["pick"], "C")
        self.assertIsNone(check(stem, options + ["3.0 FLOP/B，算力受限"])[-1])

    def test_child_ordinals_and_explicit_indices(self):
        for block, item, thread in [(48, 2, 3), (87, 3, 21), (128, 1, 0)]:
            kernel = f"""父网格启动一个 16 线程块。jobs=3，length=517。
            __global__ void store(int* dst,int length) {{
                int pos=blockIdx.x*blockDim.x+threadIdx.x;
                if(pos<length) dst[pos]=pos;
            }}
            __global__ void launch(int* dst,int jobs,int length) {{
                int job=threadIdx.x;
                if(job<jobs) {{
                    int blocks=(length+{block - 1})/{block};
                    store<<<blocks,{block}>>>(dst+job*length,length);
                }}
            }}"""
            expected = 2 * 517 + (item - 1) * block + thread
            opts = [expected + block, expected, expected - 1]
            for desc in [f"第 {item} 个块的线程 {thread}", f"blockIdx.x={item - 1}，threadIdx.x={thread}"]:
                ask = f"最后一个有效父线程启动的网格中，{desc} 写入哪个下标？"
                self.assertEqual(check(ask, opts, kernel)[-1]["pick"], "B")
            ask = f"最后一个有效父线程启动的网格中，块号 {item} 的线程 {thread} 写入哪个下标？"
            self.assertEqual(check(ask, opts, kernel)[-1]["pick"], "A")

    def test_rounding_does_not_change_bottleneck(self):
        stem = "每项做 25 FLOP，全局读写合计 2 个 FP32。峰值 3127 GFLOP/s，带宽 1000 GB/s。Roofline 算术强度与瓶颈是？"
        options = ["3.13 FLOP/B，算力受限", "3.13 FLOP/B，带宽受限", "3.12 FLOP/B，带宽受限"]
        self.assertIsNone(check(stem, options)[-1])
        self.assertEqual(check(stem, options, "通用约定：小数保留两位。")[-1]["pick"], "B")

    def test_fft_unseen_lengths(self):
        for n in [11, 16, 117, 128, 301]:
            count = sum(i <= n - i for i in range(n))
            _, _, _, rule = check(
                f"一维实数 FFT 点数为 {n}，只保存半谱。需要多少个复数？", [n, count - 1, count]
            )
            self.assertEqual(rule["pick"], "C")

    def test_competing_targets_or_order(self):
        self.assertIsNone(
            check("图像 72×83，块 8×8，最小覆盖。判断 x<宽 或 y<高，分歧 warp 数？", [0, 9, 18])[-1]
        )
        self.assertIsNone(
            check(
                "19 行 11 列矩阵按行主序紧密存储。元素 (1,2) 的一维元素下标是？",
                [13, 39, 14],
                "统一约定：从 1 开始。",
            )[-1]
        )
