"""Metamorphic checks and independent small oracles for the exercise solvers."""
import itertools
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import course_checks
import search


def solve(question, choices, context="", multi=False):
    kind = "多选" if multi else "单选"
    text = f"（{kind}）{question}" + "".join(
        f"\n{key}. {choice}" for key, choice in zip("ABCDEF", choices))
    return course_checks.solve(search.parse(text), context)


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(9125)

    def numeric(self, query, answer, context):
        choices = [answer, answer + 1, answer + 7, answer + 9]
        self.rng.shuffle(choices)
        result = solve(query, choices, context)
        self.assertIsNotNone(result, (query, context))
        self.assertEqual(result["pick"], "ABCD"[choices.index(answer)], result)

    def test_boundaries(self):
        for _ in range(36):
            w, h = self.rng.randint(12, 220), self.rng.randint(17, 153)
            bx, by, warp = self.rng.choice([(8, 8, 16), (16, 8, 32), (13, 7, 16)])
            ctx = f"""m={h}; n={w}; {bx}×{by} 的二维线程块，每个 warp 有 {warp} 个线程。
            int row=blockIdx.y*blockDim.y+threadIdx.y;
            int col=blockIdx.x*blockDim.x+threadIdx.x;
            if ((row<m)&&(col<n)) {{ dst[row*n+col]=src[row*n+col]; }}"""
            nx, ny = math.ceil(w/bx), math.ceil(h/by)
            masks = []
            for y in range(ny):
                for x in range(nx):
                    active = [x*bx+i < w and y*by+j < h for j in range(by) for i in range(bx)]
                    masks.extend(active[t:t+warp] for t in range(0, len(active), warp))
            self.numeric("一共启动多少 warp？", len(masks), ctx)
            self.numeric("有多少 warp 出现分歧？", sum(any(a) and not all(a) for a in masks), ctx)
            self.numeric(f"blockIdx.x={nx-1}，blockIdx.y={ny-1} 的无效线程数？",
                         active.count(False), ctx)

    def test_nested_lanes(self):
        for size, limit, residue in itertools.product([4, 8, 16], [2, 3, 5], [0, 1]):
            ctx = f"""warp size = {size}. int n={limit};
            int tid=threadIdx.x; // A
            if(tid<n) {{ // B
                if(tid%2=={residue}) {{ // C
                }} else {{ // D
                }} // M
            }} else {{ // P
            }}
            __syncthreads(); // R
            }}"""
            bits = "".join(str(int(i < limit and i%2 != residue)) for i in range(size))
            choices = [bits, bits[::-1], "1"*size, "0"*size]
            self.rng.shuffle(choices)
            result = solve("执行 PC=D 时掩码是什么？", choices, ctx)
            self.assertEqual(result["pick"], "ABCD"[choices.index(bits)])
            self.assertEqual(solve("Which instructions are Reconvergence PC?",
                                   ["R", "B", "M", "C"], ctx, True)["pick"], "AC")
            self.assertEqual(solve("PC C 和 D 的收敛点是？",
                                   ["B", "P", "M", "R"], ctx)["pick"], "C")

    def test_dynamic_residency(self):
        for size in (64, 128, 256):
            for per, fixed, kib in [(4, 128, 8), (6, 16, 24), (3, 128, 12)]:
                ctx = (f"每个 SM 有 {kib} KB 共享内存（{kib*256} 个 4 字节单元），"
                       f"8192 个 4 字节寄存器，最多驻留 7 个线程块及 1024 个线程。"
                       f"每个线程需要 {per} 个共享内存基本单元，每块额外需要 {fixed} 个基本单元。"
                       f"每块线程数为 {size}。")
                valid = [b for b in range(8) if b*size <= 1024
                         and b*(per*size+fixed)*4 <= kib*1024]
                self.numeric("每个 SM 可驻留多少个线程块？", max(valid), ctx)

    def test_convolution(self):
        for n, m in itertools.product([8, 10, 15], [1, 3, 7]):
            signal = [self.rng.randrange(9) for _ in range(n)]
            kernel = [self.rng.randrange(9) for _ in range(m)]
            ctx = f"N={{{','.join(map(str,signal))}}}, M={{{','.join(map(str,kernel))}}}，掩码不翻转。"
            self.numeric("同尺寸卷积总共填充多少个 halo 单元？", m-1, ctx)
            self.numeric("有效、同尺寸、完全卷积有多少个连续元素相同？", n-m+1, ctx)
            i = self.rng.randrange(n)
            padded = [0]*(m//2) + signal + [0]*(m//2)
            expected = sum(a*b for a,b in zip(padded[i:i+m],kernel))
            self.numeric(f"同尺寸卷积 P[{i}] 等于多少？", expected, ctx)

    def test_triton(self):
        for n in [64, 255, 257, 777, 1025]:
            self.numeric(f"n_cols = {n}，triton.next_power_of_2(n_cols) 有多大？",
                         2**math.ceil(math.log2(n)), "fused softmax")
        self.numeric("BLOCK_SIZE = 512, num_warps = 8, how many times per thread for output?",
                     2, "Triton on V100, tl.arange(0, BLOCK_SIZE)")
        self.numeric("单个 SM 最多能驻留多少个块？Maxnreg=48, num_warps=4",
                     10, "Triton softmax. 32 threads/warp 64 warps/SM 32 blocks/SM 65536 个 32 位寄存器/SM")

    def test_new_choices(self):
        cases = [
            ("GPU kernel programming methods?", ["SASS", "PTX", "OpenCL", "cuBLAS"], "ABC", ""),
            ("Which components belong to the operand collector?",
             ["DRAM", "Crossbar", "Register file banks", "Arbiter"], "BCD", ""),
            ("Tile 级编程语言有哪些？", ["Java", "TileLang", "Python", "Triton"], "BD", ""),
            ("锁页内存的用途？", ["增加显存容量", "支持异步传输", "设备直接访问主机内存"], "BC", ""),
            ("变量 tmp_buf 存储在哪种内存中？", ["共享内存", "寄存器"], "A",
             "tmp_buf = T.alloc_shared((BM, BK), dtype)"),
        ]
        for query, options, answer, ctx in cases:
            result = solve(query, options, ctx, len(answer)>1)
            self.assertEqual(result["pick"], answer, query)

    def test_abstain(self):
        self.assertIsNone(solve("Tile 级编程语言有哪些？", ["Java", "Triton", "新框架"], multi=True))
        self.assertIsNone(solve("下列不属于 Tile 级编程语言的有？", ["Python", "Triton"]))
        self.assertIsNone(solve("SIMD 利用率是多少？", ["70%", "80%"], "线程数不详"))
        self.assertIsNone(solve("完全卷积 P[0] 结果？", [4, 5], "N={2,3,4}, M={2,1}"))
        self.assertIsNone(solve("同尺寸卷积填充多少个 halo 单元？", [1,2], "二维 N={2,3,4}, M={2,1,2}"))
        self.assertIsNone(solve("Active mask for instruction B?", ["10", "01"],
                                "warp size=2; int tid=threadIdx.x; tid++; if(tid<2) { // B\n }"))
        self.assertIsNone(solve("Triton vector addition BLOCK_SIZE?", [128,256], "n_cols = 150"))

    def test_material_in_same_text_box(self):
        # Labels separate context from the request even when multiple modes are mentioned.
        intro = "N={9,8,7,6,5,4,3,2}, M={2,1,3}。比较有效、同尺寸和完全卷积。"
        question = "（单选）同尺寸卷积一共填充多少个 halo 单元？"
        options = "\nA. 1\nB. 2\nC. 3\nD. 4"
        merged = search.parse(intro + "\n" + question + options)
        split = search.parse(question + options)
        self.assertEqual(course_checks.solve(split, intro)["pick"], "B")
        self.assertEqual(course_checks.solve(merged), course_checks.solve(split, intro))

    def test_do_not_split_two_questions(self):
        s = "（单选）第一个问题的说明材料放在这一行。\n（多选）下一问有哪些选项？"
        self.assertEqual(course_checks.separate_material(s), ("", s))

    def test_opencl_arguments(self):
        options = ["OpenCL kernels are declared with the __kernel keyword.",
                   "OpenCL kernels are compiled with clBuildProgram().",
                   "Kernel arguments must be passed in the clEnqueueNDRangeKernel call."]
        self.assertEqual(solve("Which statement about OpenCL is not true?", options)["pick"], "C")
        options[0] = "OpenCL kernels are never declared with the __kernel keyword."
        self.assertIsNone(solve("Which statement about OpenCL is not true?", options))


class CourseFactTests(unittest.TestCase):
    def test_term_scope(self):
        import course_notes as notes
        from datetime import date
        def term(stem, today=date(2026, 12, 25)):
            i = notes.term_index(course_checks.norm(stem), today)
            return notes.CARDS[i][1] if i is not None else None

        self.assertEqual(term("本学期何时开课？"), "2026 秋季课程时间")
        self.assertEqual(term("2025—2026学年（秋）课程期间"), "2025 秋季课程时间")
        self.assertEqual(term("2026年秋季本课考试时间", date(2027, 4, 4)), "2026 秋季课程时间")
        self.assertIsNone(term("本学期的考试日期", date(2027, 4, 4)))
        for s in ["上学期的开课日期", "2024 秋季学期", "2026 春季学期", "自然年内上市",
                  "2025秋和2026秋的期末考试", "假设课程期间为2025年10月1日至2025年11月1日"]:
            self.assertIsNone(term(s), s)

    def test_separate_calendars(self):
        import course_notes as notes
        old = notes.lookup("2025 秋季本课程期间有哪些企业上市？")
        current = notes.lookup("2026 秋季本课程期间有哪些企业上市？")
        self.assertIn("2026-01-17", old)
        self.assertNotIn("2026-12-30", old)
        self.assertNotIn("2026-08-31", current)
        for d in ("2026-09-09", "2026-12-30", "2026-01-02"):
            self.assertIn(d, current)
        self.assertNotIn("2026-01-17", current)
        self.assertNotIn("课程时间", notes.lookup("壁仞科技何时上市？"))
        self.assertNotIn("课程时间", notes.lookup("2025 自然年内上市的公司有哪些？"))

    def test_hardware_scope(self):
        import course_notes as notes
        self.assertIn("Volta", notes.lookup("V100 是否支持 TF32？"))
        self.assertIn("摩尔线程", notes.lookup("MUSA 是哪家厂商提供的？"))
        self.assertIn("春晓", notes.lookup("MTT S80 采用什么架构？"))
        self.assertNotIn("硬件代际", notes.lookup("在 V100 上如何计算 row 和 col？"))
        self.assertEqual(notes.lookup("上市的水果有哪些？"), "")



    def test_dates_at_boundaries(self):
        import course_notes as notes
        days = ["2026年8月31日", "2026-09-08", "2026年9月9日", "2026/12/30", "2026.12.31"]
        full = "2026年秋季学期截至本课期末考试，哪些日期落在这段时间？"
        course = "2026 秋季 GPU 课程期间，哪些日期落在这段时间？"
        self.assertEqual(solve(full, days, multi=True)["pick"], "ABCD")
        self.assertEqual(solve(course, days, multi=True)["pick"], "CD")
        self.assertIn("2026-08-31", notes.lookup(full))
        self.assertNotIn("2026-09-09", notes.lookup(full))
        self.assertIsNone(solve(course, days + ["2026-11-31"], multi=True))
        self.assertIsNone(solve(course, days + ["以上都不是"], multi=True))
        self.assertIsNone(solve(course.replace("哪些日期", "哪些日期不在"), days, multi=True))
        self.assertIsNone(solve(course.replace("期间", "期间（不含首尾）"), days, multi=True))
        self.assertIsNone(solve("2026年秋季本课期末考试日期是哪一天？", days))
        self.assertIn("2026-01-17", notes.lookup("课程期间有哪些企业上市？", "适用2025年秋季"))
        self.assertNotIn("2026-12-30", notes.lookup("课程期间有哪些企业上市？", "开课时间2026-10-12"))
