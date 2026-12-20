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
from serve.frontend import ChatTemplate, OutputParser, forced_call, mistral_forced_call  # noqa: E402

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


class ToolCallParserTest(unittest.TestCase):
    DECLARED = [
        {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "i": {"type": "string"}}}},
        {"name": "grep", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}}},
        {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
        {"name": "mcp__coco__coco_recall", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
    ]

    def _run(self, chunks, tools=None, thinking=True, stream_tools=False, declared_only=True, reason="stop"):
        p = OutputParser(thinking=thinking, tools=self.DECLARED if tools is None else tools,
                         stream_tools=stream_tools, declared_only=declared_only, call_format="mistral")
        evs = []
        for c in chunks:
            evs += p.feed(c)
        evs += p.finish(reason)
        return p, evs

    def test_single_tool_call_after_thinking_real_omp_capture(self):
        raw = (
            '[THINK]User asks for today priorities.[/THINK]'
            '[TOOL_CALLS]read[ARGS]{"path": "C:/Users/hlfng/IA/coffre-memoire/Mémoire/Mémoires à consulter/memoire-priorites.md", '
            '"i": "Lecture des priorités actives et échéances du jour"}'
        )
        _, evs = self._run([raw])
        reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
        content = "".join(e.text for e in evs if e.kind == "content")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(reasoning, "User asks for today priorities.")
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read")
        self.assertEqual(calls[0].arguments["path"],
                         "C:/Users/hlfng/IA/coffre-memoire/Mémoire/Mémoires à consulter/memoire-priorites.md")

    def test_parallel_tool_calls(self):
        raw = (
            '[THINK]Read two files.[/THINK]'
            '[TOOL_CALLS]read[ARGS]{"path": "a.md"}'
            '[TOOL_CALLS]grep[ARGS]{"pattern": "priorite"}'
        )
        _, evs = self._run([raw])
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls, [("read", {"path": "a.md"}), ("grep", {"pattern": "priorite"})])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "")

    def test_streaming_character_by_character_with_stream_tools(self):
        raw = '[THINK]ok[/THINK][TOOL_CALLS]read[ARGS]{"path": "a.md"}[TOOL_CALLS]grep[ARGS]{"pattern": "x"}'
        _, evs = self._run(list(raw), stream_tools=True)
        starts = [e.call for e in evs if e.kind == "tool_start"]
        args_evs = [(e.call.id, e.text) for e in evs if e.kind == "tool_args"]
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual([c.name for c in starts], ["read", "grep"])
        self.assertEqual([(c.name, c.arguments) for c in calls], [("read", {"path": "a.md"}), ("grep", {"pattern": "x"})])
        self.assertEqual([c.id for c in starts], [c.id for c in calls])
        self.assertEqual(len(args_evs), 2)

    def test_nested_json_braces_escapes_and_embedded_tags_in_strings(self):
        payload = {
            "path": "x.py",
            "content": 'd = {"a": "[TOOL_CALLS]foo[ARGS]{}"}\n# backslash \\\\ and quote \\"',
        }
        import json
        raw = "[TOOL_CALLS]write[ARGS]" + json.dumps(payload, ensure_ascii=False)
        for chunks in ([raw], [raw[:i] for i in range(0, 0)] or [raw[i:i + 3] for i in range(0, len(raw), 3)]):
            _, evs = self._run(chunks, thinking=False)
            calls = [e.call for e in evs if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].name, "write")
            self.assertEqual(calls[0].arguments, payload)

    def test_prose_mentioning_tool_calls_before_real_call(self):
        raw = 'Le marqueur [TOOL_CALLS] ouvre un appel.\n[TOOL_CALLS]read[ARGS]{"path": "ok.md"}'
        _, evs = self._run(list(raw), thinking=False, stream_tools=True)
        content = "".join(e.text for e in evs if e.kind == "content")
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(content, "Le marqueur [TOOL_CALLS] ouvre un appel.")
        self.assertEqual(calls, [("read", {"path": "ok.md"})])

    def test_undeclared_tool_is_rejected_and_kept_as_text(self):
        raw = '[TOOL_CALLS]ghost[ARGS]{"x": 1}'
        p, evs = self._run(list(raw), thinking=False, stream_tools=True, declared_only=True)
        self.assertEqual([e for e in evs if e.kind in ("tool_start", "tool_args", "tool_call")], [])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), raw)
        self.assertEqual(p.unread, 1)
        self.assertEqual(p.unread_names, ["ghost"])

    def test_declared_tool_aliases_resolve(self):
        raw = '[TOOL_CALLS]mcp_coco_coco_recall[ARGS]{"query": "brent"}[TOOL_CALLS]tools.read[ARGS]{"path": "a.md"}'
        _, evs = self._run([raw], thinking=False)
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls, [("mcp__coco__coco_recall", {"query": "brent"}), ("read", {"path": "a.md"})])

    def test_truncated_call_produces_no_tool_call(self):
        raw = '[TOOL_CALLS]read[ARGS]{"path": "cut'
        _, evs = self._run([raw], thinking=False, stream_tools=False, reason="length")
        self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), raw)

    def test_forced_call_mistral(self):
        one = [{"name": "read"}]
        two = [{"name": "read"}, {"name": "grep"}]
        self.assertEqual(mistral_forced_call(forced_call("required", two)), "[TOOL_CALLS]")
        self.assertEqual(mistral_forced_call(forced_call("required", one)), "[TOOL_CALLS]read[ARGS]")
        self.assertEqual(mistral_forced_call(forced_call({"type": "function", "function": {"name": "grep"}}, two)),
                         "[TOOL_CALLS]grep[ARGS]")
        self.assertIsNone(mistral_forced_call(None))

    def test_template_capabilities_report_tools_supported(self):
        tpl = ChatTemplate(TEMPLATE)
        self.assertTrue(tpl.caps["supports_tools"])
        self.assertTrue(tpl.caps["supports_tool_calls"])
        self.assertTrue(tpl.caps["supports_parallel_tool_calls"])
        self.assertTrue(tpl.caps["supports_preserve_reasoning"])

    def test_fast_path_disabled_for_square_tags(self):
        p = OutputParser(thinking=False, call_format="mistral")
        self.assertFalse(p.fast_path_ok("content"))
        self.assertFalse(p.fast_path_ok("reasoning_content"))

    def test_tool_call_implicitly_closes_unclosed_thinking(self):
        raw = '[THINK]forgot close tag[TOOL_CALLS]read[ARGS]{"path": "a.md"}'
        _, evs = self._run(list(raw), thinking=True, stream_tools=True)
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "forgot close tag")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "")
        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
        self.assertEqual(calls, [("read", {"path": "a.md"})])


class ServiceHttpToolCallsTest(unittest.TestCase):
    def _make_service(self, reply_text: str):
        import http.client  # noqa: F401
        from serve.server import ByteTokenizer, MockEngine, Service
        tok = ByteTokenizer()
        tok.pre = "tekken-num3"
        tok.SPECIALS = ["<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
                        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
                        "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]"]
        tok.special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 257}
        svc = Service(MockEngine(tok, reply_text, max_context=8192), tok, ChatTemplate(TEMPLATE))
        return svc, tok

    def test_tool_call_ban_ids_includes_mistral_marker(self):
        svc, tok = self._make_service("hi</s>")
        expected = tok.encode("[TOOL_CALLS]", parse_special=True)[0]
        self.assertIn(expected, svc.tool_call_ban_ids)

    def test_http_chat_completions_non_stream_and_stream(self):
        import http.client
        import json
        from serve.server import serve
        reply = '[THINK]check weather[/THINK][TOOL_CALLS]meteo[ARGS]{"ville": "Paris"}</s>'
        svc, _ = self._make_service(reply)
        httpd = serve(svc, port=0)
        try:
            for stream in (False, True):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
                try:
                    conn.request("POST", "/v1/chat/completions", json.dumps({
                        "messages": [{"role": "user", "content": "Météo à Paris ?"}],
                        "tools": TOOLS,
                        "max_tokens": 256,
                        "stream": stream,
                    }), {"Content-Type": "application/json"})
                    r = conn.getresponse()
                    raw = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200, raw)
                    if not stream:
                        body = json.loads(raw)
                        choice = body["choices"][0]
                        self.assertEqual(choice["finish_reason"], "tool_calls")
                        msg = choice["message"]
                        self.assertEqual(msg.get("reasoning_content"), "check weather")
                        self.assertEqual(len(msg["tool_calls"]), 1)
                        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "meteo")
                        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"ville": "Paris"})
                    else:
                        chunks = [json.loads(line[6:]) for line in raw.splitlines()
                                  if line.startswith("data: ") and line != "data: [DONE]"]
                        finish = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"][0].get("finish_reason")]
                        self.assertEqual(finish[-1], "tool_calls")
                        tcs = [tc for c in chunks for tc in (c["choices"][0]["delta"].get("tool_calls") or [])]
                        name = next(tc["function"]["name"] for tc in tcs if (tc.get("function") or {}).get("name"))
                        args = "".join((tc.get("function") or {}).get("arguments", "") for tc in tcs)
                        self.assertEqual(name, "meteo")
                        self.assertEqual(json.loads(args), {"ville": "Paris"})
                finally:
                    conn.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
