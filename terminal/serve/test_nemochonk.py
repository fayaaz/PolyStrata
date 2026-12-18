"""serve/nemochonk_dialect.py and what serve does for NemoChonk (Mistral 5 Nano, pre `tekken-num3`): the model's own chat
template rendered (the GGUF's `tokenizer.chat_template`, tests/data/nemochonk/chat_template.jinja, 4,959 characters), the
thinking level (low | high | max) it carries, the thinking budget each level stands for, and the parser that reads
`[THINK]...[/THINK]` the way serve reads every other family's reasoning.

    python -m unittest serve.test_nemochonk -v        (from terminal/, with the venv's Python: it has jinja2)

The ids of the tokenizer are tests/tools in tools/test_nemochonk_tokenizer.py.
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import nemochonk_dialect as D  # noqa: E402
from serve.frontend import ChatTemplate, OutputParser  # noqa: E402

TEMPLATE = ROOT / "tests" / "data" / "nemochonk" / "chat_template.jinja"
TOKENS = {"bos_token": "<s>", "eos_token": "</s>"}   # what serve's _read_tokenizer() reads from the GGUF's special ids

TOOLS = [{"type": "function", "function": {"name": "meteo", "description": "La météo",
                                           "parameters": {"type": "object", "properties": {"ville": {"type": "string"}}}}}]


def render(tpl, messages, tools=None, default=None, **kwargs):
    return tpl.render(messages, tools=tools, **D.template_kwargs(kwargs, TOKENS, default))


class TemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tpl = ChatTemplate(TEMPLATE)

    def test_template_is_the_ggufs(self):
        self.assertEqual(len(TEMPLATE.read_text(encoding="utf-8")), 4959)

    def test_default_level_is_low_not_the_templates_high(self):
        self.assertEqual(render(self.tpl, [{"role": "user", "content": "Bonjour"}]),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Bonjour[/INST]')
        # the template alone, with no level, is high: that is what serve's default overrides
        self.assertIn('"reasoning_effort": "high"', self.tpl.render([{"role": "user", "content": "x"}], **TOKENS))

    def test_each_level(self):
        for level in D.EFFORTS:
            p = render(self.tpl, [{"role": "user", "content": "x"}], reasoning_effort=level)
            self.assertEqual(p, '<s>[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS][INST]x[/INST]' % level)

    def test_config_default(self):
        p = render(self.tpl, [{"role": "user", "content": "x"}], default="high")
        self.assertIn('"high"', p)
        # a request's own level wins over the config's
        p = render(self.tpl, [{"role": "user", "content": "x"}], default="high", reasoning_effort="max")
        self.assertIn('"max"', p)

    def test_system_prompt_and_multi_turn(self):
        self.assertEqual(
            render(self.tpl, [{"role": "system", "content": "Tu es utile."}, {"role": "user", "content": "Salut"}],
                   reasoning_effort="high"),
            '<s>[SYSTEM_PROMPT]Tu es utile.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
            '[INST]Salut[/INST]')
        self.assertEqual(
            render(self.tpl, [{"role": "user", "content": "2+2 ?"},
                              {"role": "assistant", "content": "4", "reasoning_content": "Simple."},
                              {"role": "user", "content": "Et 3+3 ?"}], reasoning_effort="max"),
            '<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]2+2 ?[/INST]'
            '[THINK]Simple.[/THINK]4</s>[INST]Et 3+3 ?[/INST]')

    def test_tools_in_the_first_user_turn(self):
        p = render(self.tpl, [{"role": "user", "content": "Météo à Paris ?"}], tools=TOOLS)
        self.assertEqual(
            p, '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "meteo", "description": "La météo", '
               '"parameters": {"type": "object", "properties": {"ville": {"type": "string"}}}}}][/AVAILABLE_TOOLS]'
               '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Météo à Paris ?[/INST]')

    def test_the_template_itself_refuses_another_level(self):
        with self.assertRaises(Exception) as cm:
            self.tpl.render([{"role": "user", "content": "x"}], reasoning_effort="ultra", **TOKENS)
        self.assertIn("low, high or max", str(cm.exception))


class DialectTest(unittest.TestCase):
    def test_levels_and_aliases(self):
        self.assertEqual([D.normalize_effort(x) for x in ("low", "HIGH", " max ")], ["low", "high", "max"])
        self.assertEqual([D.normalize_effort(x) for x in ("minimal", "medium", "xhigh", "off", "none", False)],
                         ["low", "high", "max", "low", "low", "low"])
        self.assertEqual(D.normalize_effort(None), "low")
        self.assertEqual(D.normalize_effort("", "high"), "high")
        with self.assertRaises(ValueError):
            D.normalize_effort("ultra")

    def test_enable_thinking_false_is_low(self):
        kw = D.template_kwargs({"enable_thinking": False}, TOKENS)
        self.assertEqual(kw["reasoning_effort"], "low")
        self.assertNotIn("enable_thinking", kw)
        self.assertIsNotNone(D.effort_note({"enable_thinking": False}))
        self.assertIsNone(D.effort_note({"reasoning_effort": "high"}))

    def test_budgets_are_llama_cpps_measured_ones(self):
        self.assertEqual([D.budget_for_effort(e) for e in D.EFFORTS], [512, 2048, None])
        self.assertEqual([D.temperature_hint(e) for e in D.EFFORTS], [0.3, 0.9, 0.9])
        # a temperature of 0.9 asks for a budget of 2048 or more
        for level in D.EFFORTS:
            if D.temperature_hint(level) >= 0.9:
                self.assertTrue(D.budget_for_effort(level) is None or D.budget_for_effort(level) >= 2048)

    def test_service_budget_follows_the_level(self):
        try:
            from serve.server import Service
        except Exception as e:                      # noqa: BLE001 - the server's own imports are not this test's business
            self.skipTest("serve.server is not importable here: %s" % e)
        svc = types.SimpleNamespace(call_format="mistral", reasoning_budget_configured=False, reasoning_budget_tokens=0,
                                    effort_default=lambda: None)
        budget = lambda req: Service.reasoning_budget(svc, req)   # noqa: E731
        self.assertEqual(budget({}), 512)                                          # no level named: low
        self.assertEqual(budget({"reasoning_effort": "high"}), 2048)
        self.assertIsNone(budget({"reasoning_effort": "max"}))
        self.assertEqual(budget({"reasoning_budget_tokens": 100, "reasoning_effort": "high"}), 100)   # an explicit budget wins
        svc.effort_default = lambda: "high"
        self.assertEqual(budget({}), 2048)                                         # the config's level
        svc.reasoning_budget_configured, svc.reasoning_budget_tokens = True, 300
        self.assertEqual(budget({"reasoning_effort": "high"}), 300)                # a configured budget wins over the level
        other = types.SimpleNamespace(call_format="function", reasoning_budget_configured=False, reasoning_budget_tokens=0,
                                      effort_default=lambda: None)
        self.assertIsNone(Service.reasoning_budget(other, {"reasoning_effort": "high"}))   # another family: untouched

    def test_closing_the_thinking_is_the_models_own_tag(self):
        try:
            from serve.server import REASONING_WRAP_UP, closed_with
        except Exception as e:                      # noqa: BLE001
            self.skipTest("serve.server is not importable here: %s" % e)
        text = closed_with(REASONING_WRAP_UP, "[/THINK]")
        self.assertTrue(text.endswith("[/THINK]"))
        self.assertNotIn("</think>", text)


def events(chunks, thinking=True):
    p = OutputParser(thinking=thinking, call_format="mistral")
    out = []
    for c in chunks:
        out += p.feed(c)
    out += p.finish("stop")
    return [(e.kind, e.text) for e in out] if out and hasattr(out[0], "kind") else [(e.type, e.data) for e in out]


def joined(evs):
    merged = []
    for k, t in evs:
        if merged and merged[-1][0] == k:
            merged[-1] = (k, merged[-1][1] + t)
        else:
            merged.append((k, t))
    return merged


class ParserTest(unittest.TestCase):
    def test_thinking_then_answer(self):
        self.assertEqual(joined(events(["[THINK]je réfléchis[/THINK]La réponse est 42."])),
                         [("reasoning", "je réfléchis"), ("content", "La réponse est 42.")])

    def test_tags_split_across_deltas(self):
        for cut in range(1, len("[THINK]a[/THINK]b")):
            text = "[THINK]a[/THINK]b"
            self.assertEqual(joined(events([text[:cut], text[cut:]])), [("reasoning", "a"), ("content", "b")], cut)

    def test_no_thinking_block_is_an_answer(self):
        self.assertEqual(joined(events(["Bonjour ", "monde"])), [("content", "Bonjour monde")])

    def test_square_brackets_in_the_answer_are_text(self):
        self.assertEqual(joined(events(["a [b] c ", "[1] z"])), [("content", "a [b] c [1] z")])

    def test_unfinished_thinking_is_reasoning(self):
        self.assertEqual(joined(events(["[THINK]long"])), [("reasoning", "long")])

    def test_other_families_keep_their_fast_path(self):
        p = OutputParser(thinking=False)
        self.assertFalse(p._square_tags)
        self.assertEqual(joined([(e.kind, e.text) for e in p.feed("a [b] c")]), [("content", "a [b] c")])


if __name__ == "__main__":
    unittest.main()
