"""Offline checks for the course's code cards, with no model process required."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cann_reason
import cuda_cards
import rag
import rag_server
import search
import server


class CodeCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = ROOT / "data" / "knowledge.sqlite3"
        search.init(cls.db)
        rag_server.patch_search_rag()

    def test_index(self):
        with sqlite3.connect(self.db.as_uri() + "?mode=ro", uri=True) as db:
            self.assertEqual(db.execute("pragma integrity_check").fetchone(), ("ok",))
        meta = json.loads(rag.INDEX_META.read_text("utf8"))
        self.assertEqual(hashlib.sha256(self.db.read_bytes()).hexdigest(), meta["db_sha256"])
        with np.load(rag.INDEX_NPZ) as f:
            self.assertEqual(f["vectors"].shape, (meta["count"], meta["dim"]))
        ids = set(meta["ids"])
        self.assertEqual(len(ids), meta["count"])
        for field, minimum in [("cuda_card", 160), ("cann_card", 112)]:
            cards = [v for v in search.records.values() if field in v]
            self.assertGreaterEqual(len(cards), minimum)
            for v in cards:
                self.assertIn(v["id"], ids)
                self.assertTrue(v[field]["code"])

    def test_code_context(self):
        for q, tag in [("CUDA 共享内存分块矩阵乘法代码", "cuplan-kernel_gemm"),
                       ("CUDA 用原子操作实现直方图", "cuplan-kernel_hist"),
                       ("Ascend C InitBuffer 缓冲合计占多少字节？", "acode-ub")]:
            ctx = server.question_context(q, 0)
            self.assertIn(tag, [s["id"] for s in ctx["sources"][:3]])

    def test_concept_choice_excludes_code_cards(self):
        q = "（单选）CUDA 编程模型中，哪项代表一个线程块？\nA. Block\nB. Warp\nC. Grid\nD. Host"
        ctx = server.question_context(q, 0)
        self.assertTrue(ctx["sources"])
        def is_card(k):
            return bool({"cuda_card", "cann_card"} & search.records[k].keys())
        self.assertFalse(any(is_card(s["id"]) for s in ctx["sources"]))
        hits = rag.hybrid_find("CUDA threadIdx.x", course_only=True)
        self.assertTrue(hits)
        self.assertFalse(any(is_card(k) for k in hits))
        self.assertTrue(any(is_card(k) for k in rag.hybrid_find("CUDA threadIdx.x")))
        _, refs = rag.context_for_option_audit("Ascend C", "TQue 队列")
        self.assertTrue(refs)
        self.assertFalse(any(is_card(s["id"]) for s in refs))

    def test_numeric_guards(self):
        shared = """CUDA
dim3 tile(8, 4);
dim3 grid(7, 3);
resize<<<grid,tile>>>(in, out);"""
        stem = "（单选）本次启动的线程块数是多少？"
        opts = "\nA. 32\nB. 21\nC. 11\nD. 64"
        q = stem + opts
        self.assertEqual(cuda_cards.analyze(q, shared)[1], "B")
        for other in [q.replace("单选", "多选"), q.replace("32", "21"),
                      q.replace("21", "81"), "若修改网格，" + q]:
            self.assertFalse(cuda_cards.analyze(other, shared)[1])
        self.assertFalse(cuda_cards.enabled(q, "Ascend C TPipe pipe;"))
        self.assertIsNone(cann_reason.number("unknown*2", {}))
        self.assertIsNone(cann_reason.number("1/0", {}))
        self.assertEqual(cann_reason.number("(n+B-1)/B", {"n": 41, "B": 8}), 6)

    def test_stride_boundary(self):
        code = """CUDA bump<<<3,8>>>(x,y,43)
__global__ void bump(int* x,int* y,int n){
 int tid=blockIdx.x*blockDim.x+threadIdx.x;
 int s=blockDim.x*gridDim.x;
 for(int j=tid;j<n;j+=s){y[j]=x[j]+1;}
}"""
        facts, _ = cuda_cards.analyze("如何判断覆盖范围？", code)
        self.assertIn("43=1×24+19", " ".join(facts))
        changed = code.replace("j+=s", "j+=8")
        facts, _ = cuda_cards.analyze("如何判断覆盖范围？", changed)
        self.assertNotIn("覆盖证明", " ".join(facts))


if __name__ == "__main__":
    unittest.main()
