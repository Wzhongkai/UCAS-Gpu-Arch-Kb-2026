"""Independent variations and negative controls. No model or answer files required."""
import random
import sys
import unittest
from pathlib import Path
from fractions import Fraction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import course_checks as checks
import course_notes as notes
import search


def check(stem, options, shared="", multi=False):
    q = ("（多选）" if multi else "（单选）") + stem
    q += "".join(f"\n{letter}. {option}" for letter, option in zip("ABCDEFGH", options))
    return checks.solve(search.parse(q), shared)


class CourseChecks(unittest.TestCase):
    def test_warps_against_lane_simulation(self):
        rng = random.Random(41)
        for _ in range(150):
            w, h, bx, by, group = (rng.randint(1, k) for k in (77, 58, 31, 25, 32))
            expected = [0, 0, 0]
            for y in range(0, h, by):
                for x in range(0, w, bx):
                    valid = [y+j < h and x+i < w for j in range(by) for i in range(bx)]
                    expected[2] = sum(valid)
                    for start in range(0, bx*by, group):
                        part = valid[start:start+group]
                        expected[0] += 1
                        expected[1] += any(part) and not all(part)
            self.assertEqual(checks.warp_stats(w, h, bx, by, group), tuple(expected))

    def test_vector_tail(self):
        s = "向量长度为257，每块64个线程，每个线程处理一个元素，边界判断有多少个 warp 出现分歧？"
        self.assertEqual(check(s, [0, 1, 2])["pick"], "B")
        self.assertEqual(check(s.replace("257", "288"), [0, 1, 2])["pick"], "A")
        self.assertIsNone(check(s.replace("一个元素", "两个元素"), [0, 1, 2]))

    def test_arithmetic(self):
        self.assertEqual(checks.number("1,200 + 5 * 9"), 1245)
        self.assertEqual(checks.number("7/4"), Fraction(7,4))
        for s in ("2**2000", "1/0", "38*8*", "max(1,2)", "5,4", "5//3", "3.4", "3+"*70+"2"):
            self.assertIsNone(checks.number(s))
        self.assertEqual(checks.numeric([("A","42"),("B","6*7")], 42, "test")[1], "")

    def test_padding(self):
        stem = "1D convolution on array N = {7, 2, 5} with mask M = {-1,2,3}. Find P[0]?"
        self.assertEqual(check(stem, [20, 12, 14])["pick"], "A")
        self.assertEqual(check(stem.replace("[0]", "[2]"), [20, 8, 14])["pick"], "B")
        self.assertIsNone(check(stem + " Reversed mask.", [20, 12, 14]))
        self.assertIsNone(check(stem.replace("-1,2,3", "1,2"), [20, 12, 14]))
        self.assertIsNone(check(stem.replace("[0]", "[9]"), [20, 12, 14]))

    def test_symbolic_work(self):
        shared = "1D convolution on an array of size n with a mask of size m."
        q = "If halo cells are treated as multiplications (by 0), how many multiplications are performed?"
        opts = ["n*m-r*(r+1)", "n", "m x n"]
        self.assertEqual(check(q, opts, shared)["pick"], "C")
        self.assertEqual(check(q.replace("are treated", "are not treated"), opts, shared)["pick"], "A")
        self.assertEqual(check(q, ["n*m", "m*n"], shared)["pick"], "")
        self.assertIsNone(check(q, opts, "valid convolution without padding"))

    def test_matrix_layout(self):
        stem = "matrixAddKernel(float *out, float *lhs, float *rhs, int rows, int cols) { if(i<rows && j<cols){...} }"
        correct = "out[j+i*cols]=rhs[i*cols+j]+lhs[i*cols+j];"
        wrong = correct.replace("rhs[i*cols", "rhs[i*rows")
        self.assertEqual(check(stem, [wrong, correct])["pick"], "B")
        self.assertEqual(check(stem, [wrong, wrong.replace("j+i*cols","j+i*rows")])["pick"], "")
        self.assertIsNone(check("column-major " + stem, [wrong, correct]))

    def test_comparison(self):
        q = "In comparing OpenCL and CUDA, which is not a valid comparison?"
        opts = ["A work-group in OpenCL is like a thread block in CUDA",
                "A compute unit in OpenCL is like a streaming processor in CUDA"]
        self.assertEqual(check(q, opts)["pick"], "B")
        self.assertEqual(check(q.replace("not a", "a"), opts)["pick"], "A")
        self.assertIsNone(check(q, [opts[0], "A new API I do not recognize"]))

    def test_bank_padding(self):
        shared = "__shared__ float renamed[32][32]; renamed[threadIdx.x][threadIdx.y] = value;"
        q = "Which remedies avoid bank conflicts?"
        options = ["renamed[33][32]", "renamed[32][32+1]"]
        self.assertEqual(check(q, options, shared)["pick"], "B")
        self.assertIsNone(check(q, options, shared.replace("[32][32]", "[32][33]")))
        self.assertIsNone(check(q, options, shared.replace("threadIdx.x","threadIdx.y")))

    def test_api_signatures(self):
        stem = "Which API allocates 4096 bytes of pinned memory for scratch?"
        opts = ["cudaHostAlloc(&scratch,4096)", "cudaMallocHost(&scratch,4096)",
                "cudaMallocHost(&scratch,1024)", "cudaHostAlloc(scratch,4096,0)"]
        self.assertEqual(check(stem, opts)["pick"], "B")
        self.assertEqual(check(stem.replace("4096","1024"), opts)["pick"], "C")

    def test_nested_masks(self):
        code = """
        SIMT stack, warp size of 8.
        int limit=5;
        int lane=threadIdx.x; // PC = T
        if(lane<limit) // PC = R
        {
          if(lane==3) // PC = S
          { } else // PC = Z
          { } // PC = Y
        } else // PC = V
        { }
        __syncthreads(); // PC = X
        """
        opts = ["11101000", "11111000", "00000111", "11111111"]
        for pc, answer in zip("ZSVR", "ABCD"):
            self.assertEqual(check(f"Active mask for instruction {pc}?", opts, code)["pick"], answer)
        self.assertEqual(check("Which instructions are Reconvergence PC?", ["X","R","Y"], code, True)["pick"], "AC")
        self.assertEqual(check("How many instructions lead to divergence?", [1,2], code)["pick"], "B")
        self.assertEqual(check("How many instructions lead to divergence?", [1,2], code.replace("limit=5", "limit=2"))["pick"], "A")
        self.assertIsNone(check("Active mask for instruction Z?", opts, code.replace("lane==3", "lane%2==1")))

    def test_unrelated(self):
        self.assertIsNone(check("What is a stream?", ["warp", "queue"]))
        self.assertEqual(notes.lookup("矩阵指数的特征值"), "")
        self.assertIn("clSetKernelArg", notes.lookup("OpenCL 如何传递参数？"))
        self.assertIn("有效带宽", notes.lookup("coalesced load"))


if __name__ == "__main__":
    unittest.main()
