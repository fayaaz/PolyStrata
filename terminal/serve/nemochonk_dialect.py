"""NemoChonk (Mistral 5 Nano, `tokenizer.ggml.pre` = `tekken-num3`) as serve sees it: the thinking level and its budget.

The model's own chat template (the GGUF's `tokenizer.chat_template`, 4,959 characters, extracted into the pack's
`tokenizer/chat_template.jinja` by tools/strata_tokenizer.py) writes the level into the first user turn:

    <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]...[/INST]

and the model answers `[THINK]...[/THINK]answer</s>`.  The template reads `reasoning_effort` (low, high or max; it
raises for anything else and defaults to `high` when the variable is missing).  It has no way to switch thinking off.

What serve adds, and nothing else of the model is touched:

* the level is chosen per request (`reasoning_effort`, or the config's), and a request that names none gets `low` -
  the quick answers Frédéric wants every day - not the template's own `high`;
* a thinking budget follows the level (EFFORT_BUDGET), through serve's existing `reasoning_budget_tokens` (#123): when the
  thinking reaches the budget, serve closes it the way the model would (`[/THINK]`) and lets it answer.  llama.cpp's
  measured settings for this model are `--reasoning-budget 512` at temperature 0.3 (the quick mode) and 2048 at 0.9 (the
  deep mode; a temperature of 0.9 needs a budget of at least 2048).  `max` has no budget.

Written as a module of its own so every other family's path stays as it was: nothing here is read unless the tokenizer's
`pre` is `tekken-num3` (serve/server.py, `call_format` "mistral").
"""
from __future__ import annotations

PRE = "tekken-num3"
EFFORTS = ("low", "high", "max")
DEFAULT_EFFORT = "low"
#: the thinking budget a level stands for, in tokens (None: no budget).  low and high are llama.cpp's measured
#: `--reasoning-budget` values for this model; max leaves the thinking to the model (it ends at max_tokens at worst).
EFFORT_BUDGET = {"low": 512, "high": 2048, "max": None}
#: the temperature llama.cpp's measurements paired with each level (advice for clients; serve does not force it):
#: 0.9 asks for a budget of 2048 or more.
EFFORT_TEMPERATURE = {"low": 0.3, "high": 0.9, "max": 0.9}
#: the other names clients send for a level (OpenAI's, Anthropic's, Qwen's) and the level each stands for.  The model has
#: no "off": it still thinks a little at `low`, so off and none are `low` too (reported by effort_note()).
ALIASES = {"minimal": "low", "none": "low", "off": "low", "medium": "high", "xhigh": "max"}


def is_nemochonk(pre) -> bool:
    return pre == PRE


def normalize_effort(value, default: str | None = None) -> str:
    """The level a request or config value stands for: low, high or max.  `None` or "" is `default` (low unless given).
    ValueError for a name the template does not know and no alias covers (a 400 for the client)."""
    if value is None or value == "":
        value = default if default not in (None, "") else DEFAULT_EFFORT
    if value is False:                               # enable_thinking=false: the nearest the model has
        return "low"
    name = str(value).strip().lower()
    name = ALIASES.get(name, name)
    if name not in EFFORTS:
        raise ValueError(f"reasoning_effort {value!r}: NemoChonk reads low, high or max")
    return name


def template_kwargs(kwargs: dict, tokens: dict | None = None, default=None) -> dict:
    """The arguments the template is rendered with: the tokenizer's bos_token / eos_token, the request's other
    template arguments as they are, and `reasoning_effort` as one of the three levels.  `enable_thinking` is the
    other families' switch: false is `low` here, and the template never sees it."""
    kw = {**(tokens or {}), **kwargs}
    enable = kw.pop("enable_thinking", None)
    effort = kw.get("reasoning_effort")
    if effort in (None, "") and enable is False:
        effort = False
    kw["reasoning_effort"] = normalize_effort(effort, default)
    return kw


def effort_note(kwargs: dict) -> str | None:
    """A sentence for the client when its request asked for no thinking: the model cannot do that."""
    effort = str(kwargs.get("reasoning_effort") or "").strip().lower()
    if kwargs.get("enable_thinking") is False or effort in ("off", "none"):
        return "NemoChonk cannot answer without thinking: reasoning_effort low is used (the shortest thinking)."
    return None


def budget_for_effort(effort, default: str | None = None) -> int | None:
    """The thinking budget (tokens) of a level, or None for no budget."""
    return EFFORT_BUDGET[normalize_effort(effort, default)]


def temperature_hint(effort, default: str | None = None) -> float:
    return EFFORT_TEMPERATURE[normalize_effort(effort, default)]
