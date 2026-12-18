"""The `tekken-num3` pre-tokenizer (NemoChonk, Mistral 5 Nano) in tools/strata_tokenizer.py.

    python -m unittest tools.test_nemochonk_tokenizer -v        (from terminal/)

* the splitting rule alone (no vocabulary needed): where Tekken cuts a text, digits in right-aligned groups of three,
  words cut where their capitals end, a letter that is not a lowercase ASCII one on the capitals' side;
* the ids against llama.cpp's own (tests/data/nemochonk/tekken_golden.json: 82 FR/EN/CJK/emoji/code/digit cases,
  with and without special-token parsing, written by llama-tokenize.exe on the NemoChonk GGUF): no difference is
  accepted.  Skipped without the GGUF ($NEMOCHONK_GGUF, else C:\\Users\\hlfng\\IA\\models\\NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf).
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST  # noqa: E402

GOLDEN = ROOT / "tests" / "data" / "nemochonk" / "tekken_golden.json"
GGUF = Path(os.environ.get("NEMOCHONK_GGUF") or r"C:\Users\hlfng\IA\models\NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf")


def pieces(text: str) -> list[str]:
    return regex.compile(ST.TEKKEN_NUM3_PATTERN).findall(text)


class RuleTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(ST.pre_tokenizer_kind("tekken-num3"), "poly")
        self.assertIn("tekken-num3", ST.IGNORE_MERGES)       # llama.cpp: ignore_merges = true
        self.assertEqual(ST.PRE_PATTERNS["tekken-num3"], ST.TEKKEN_NUM3_PATTERN)

    def test_no_capturing_groups(self):
        # findall() returns a capturing pattern's groups instead of its matches
        self.assertEqual(regex.compile(ST.TEKKEN_NUM3_PATTERN).groups, 0)

    def test_digits_in_right_aligned_groups_of_three(self):
        self.assertEqual(pieces("1"), ["1"])
        self.assertEqual(pieces("12"), ["12"])
        self.assertEqual(pieces("123"), ["123"])
        self.assertEqual(pieces("1234"), ["1", "234"])
        self.assertEqual(pieces("12345"), ["12", "345"])
        self.assertEqual(pieces("1234567"), ["1", "234", "567"])
        self.assertEqual(pieces("123456789"), ["123", "456", "789"])
        self.assertEqual(pieces("3.14159"), ["3", ".", "14", "159"])

    def test_words_cut_where_capitals_end(self):
        self.assertEqual(pieces("HelloWorld"), ["Hello", "World"])
        self.assertEqual(pieces("camelCase"), ["camel", "Case"])
        self.assertEqual(pieces("McDonald's"), ["Mc", "Donald", "'s"])
        self.assertEqual(pieces("ÉcoleNationale"), ["École", "Nationale"])
        # Tekken's own quirk (the rule's [^a-z] / [^A-Z] sides, verified against llama.cpp's ids): a capital with an
        # accent is "not a lowercase ASCII letter" and opens a word on its own
        self.assertEqual(pieces("ÉCOLE"), ["É", "COLE"])

    def test_accents_and_apostrophes(self):
        self.assertEqual(pieces("L'été"), ["L", "'été"])
        self.assertEqual(pieces("l'école"), ["l", "'école"])
        self.assertEqual(pieces("Élève"), ["Élève"])

    def test_whitespace_and_lines(self):
        self.assertEqual(pieces("a  b"), ["a", " ", " b"])
        self.assertEqual(pieces("a\n\nb"), ["a", "\n\n", "b"])
        self.assertEqual("".join(pieces("  x \t\n y  ")), "  x \t\n y  ")


@unittest.skipUnless(GGUF.is_file() and GOLDEN.is_file(), "the NemoChonk GGUF or the golden file is missing")
class IdsAgainstLlamaCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ST.Tokenizer.from_gguf(GGUF)
        cls.cases = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]

    def test_the_tokenizer_is_tekken(self):
        self.assertEqual(self.tok.pre, "tekken-num3")
        self.assertTrue(self.tok.ignore_merges)
        self.assertEqual(len(self.tok.tokens), 262144)

    def test_ids_are_llama_cpps(self):
        self.assertGreaterEqual(len(self.cases), 80)
        for c in self.cases:
            with self.subTest(text=c["text"][:40]):
                self.assertEqual(self.tok.encode(c["text"], parse_special=False), c["plain"])
                self.assertEqual(self.tok.encode(c["text"], parse_special=True), c["special"])

    def test_round_trip(self):
        for c in self.cases:
            if c["plain"] == c["special"]:
                self.assertEqual(self.tok.decode(c["plain"]), c["text"])

    def test_control_tokens_the_template_writes(self):
        for text, tid in (("[INST]", 3), ("[/INST]", 4), ("[THINK]", 34), ("[/THINK]", 35), ("[MODEL_SETTINGS]", 36),
                          ("[/MODEL_SETTINGS]", 37), ("[SYSTEM_PROMPT]", 17), ("<s>", 1), ("</s>", 2)):
            self.assertEqual(self.tok.encode(text, parse_special=True), [tid], text)
            self.assertGreater(len(self.tok.encode(text, parse_special=False)), 1, text)   # text in a message stays text


if __name__ == "__main__":
    unittest.main()
