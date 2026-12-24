"""Regression tests for the question copy sent to local choice inference."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import choice_output
import procedure_rag
import search


class PromptCopy(unittest.TestCase):
    def test_each_choice_and_trailing_instruction(self):
        q = "【单选】步长是多少？\nA. 64\nB. 128\nC. 256\nD. 512\n选出唯一正确项。"
        before = search.parse(q)
        prompt = choice_output.punctuate(q, "ABCD")
        self.assertEqual(prompt, "【单选】步长是多少？\nA. 64。\nB. 128。\nC. 256。\nD. 512。\n选出唯一正确项。")
        self.assertEqual(before, search.parse(q))
        self.assertEqual(choice_output.punctuate(prompt, "ABCD"), prompt)

    def test_punctuation_and_whitespace(self):
        q = "请选择\r\n (A) 1.25  \r\n (B) 正确。\r\n (C) 合适吗？\r\n (D) f();\r\n"
        self.assertEqual(choice_output.punctuate(q, "ABCD"), q.replace("1.25", "1.25。"))

    def test_multi_math(self):
        q = procedure_rag.protect_math_text("【多选】下列哪些正确？\nA、2³\nB、0.5\nC、x.y\n请选择所有正确项。")
        self.assertEqual(choice_output.punctuate(q, "ABC"), "【多选】下列哪些正确?\nA、2**3。\nB、0.5。\nC、x.y。\n请选择所有正确项。")

    def test_ambiguous_layouts(self):
        for q in ("A. first\ncontinued\nB. second", "A. first\nB. second\ncontinued",
                  "A. x B. y", "A. x\nC. y", "A. first\nA. again\nB. second",
                  "no options", "A. \nB. second"):
            with self.subTest(q=q):
                self.assertEqual(choice_output.punctuate(q, "AB"), q)
