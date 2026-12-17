"""Model interface, deterministic mock models, and an HTTP adapter stub.

Every model implements one method::

    complete(prompt: str) -> str

That narrow interface is the whole point: the runner, scorers and stats
never know whether they are talking to a mock, a local server, or a hosted
API, so a prompt/config change can be regression-tested offline against the
mock and then re-run unchanged against a real endpoint.

Mock variants
-------------
``strong`` and ``weak`` are small rule-based solvers over the demo task
families (arithmetic, email extraction, sentiment classification). They
differ *algorithmically*, not by injected random failure:

* arithmetic: strong respects operator precedence (AST evaluation) and
  keeps two decimals on division; weak evaluates strictly left-to-right
  and truncates division to an integer.
* extraction: strong strips trailing sentence punctuation from an email;
  weak returns the raw regex match, punctuation included.
* sentiment: strong handles negation ("not good" -> negative, "not bad"
  -> positive) with a wider lexicon; weak is a plain keyword counter.

That makes the A/B demo a real behavioural difference that the paired
statistics then have to detect, rather than a coin flip with a seed.
"""
from __future__ import annotations

import ast
import json
import operator
import os
import re
import urllib.request
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Model(Protocol):
    name: str

    def complete(self, prompt: str) -> str:
        """Return the model's completion for ``prompt``."""
        ...


# --------------------------------------------------------------------------
# Arithmetic helpers
# --------------------------------------------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}

_EXPR_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*[-+*/]\s*-?\d+(?:\.\d+)?)+")


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError(f"unsupported expression node: {ast.dump(node)}")


def _eval_left_to_right(expr: str) -> float:
    """Naive evaluation ignoring precedence; division truncates to int."""
    tokens = re.findall(r"-?\d+(?:\.\d+)?|[-+*/]", expr)
    # A leading '-' binds to the first number; interior '-' is an operator.
    values: list[float] = []
    ops: list[str] = []
    expect_value = True
    for tok in tokens:
        if expect_value:
            values.append(float(tok))
            expect_value = False
        else:
            ops.append(tok)
            expect_value = True
    result = values[0]
    for op, val in zip(ops, values[1:]):
        if op == "+":
            result += val
        elif op == "-":
            result -= val
        elif op == "*":
            result *= val
        elif op == "/":
            result = float(int(result / val))  # truncation: the weak shortcut
    return result


def _fmt(value: float, decimals: int) -> str:
    if decimals == 0 or float(value).is_integer():
        return str(int(round(value)))
    return f"{value:.{decimals}f}"


# --------------------------------------------------------------------------
# Sentiment helpers
# --------------------------------------------------------------------------

_POS = {"good", "great", "excellent", "love", "loved", "amazing", "happy",
        "fantastic", "wonderful", "best", "brilliant", "enjoyed", "smooth",
        "fast", "helpful", "impressive", "delightful", "superb", "perfect"}
_NEG = {"bad", "terrible", "awful", "hate", "hated", "horrible", "sad",
        "worst", "boring", "broken", "slow", "useless", "disappointing",
        "frustrating", "poor", "dreadful", "annoying", "buggy", "clunky"}
# The weak lexicon is a strict subset: it misses the less-common words.
_POS_WEAK = {"good", "great", "love", "happy", "best"}
_NEG_WEAK = {"bad", "terrible", "hate", "sad", "worst"}
_NEGATORS = {"not", "never", "no", "isn't", "wasn't", "don't", "didn't", "hardly"}


def _sentiment(text: str, *, negation_aware: bool) -> str:
    pos_words = _POS if negation_aware else _POS_WEAK
    neg_words = _NEG if negation_aware else _NEG_WEAK
    words = re.findall(r"[a-z']+", text.lower())
    score = 0
    for i, word in enumerate(words):
        polarity = 0
        if word in pos_words:
            polarity = 1
        elif word in neg_words:
            polarity = -1
        if polarity and negation_aware and i > 0 and words[i - 1] in _NEGATORS:
            polarity = -polarity
        score += polarity
    return "positive" if score >= 0 else "negative"


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}[.,;:!?)]?")


class MockModel:
    """Deterministic offline model. ``variant`` is ``"strong"`` or ``"weak"``."""

    def __init__(self, variant: str = "strong", name: str | None = None) -> None:
        if variant not in ("strong", "weak"):
            raise ValueError(f"unknown mock variant {variant!r} (want strong|weak)")
        self.variant = variant
        self.name = name or f"mock-{variant}"

    def complete(self, prompt: str) -> str:
        strong = self.variant == "strong"
        lowered = prompt.lower()
        if "sentiment" in lowered or "classify" in lowered:
            return _sentiment(prompt, negation_aware=strong)
        if "@" in prompt and ("extract" in lowered or "email" in lowered):
            match = _EMAIL_RE.search(prompt)
            if not match:
                return "not found"
            email = match.group(0)
            return email.rstrip(".,;:!?)]") if strong else email
        expr = _EXPR_RE.search(prompt)
        if expr:
            text = expr.group(0)
            if strong:
                return _fmt(_eval_ast(ast.parse(text, mode="eval")), 2)
            return _fmt(_eval_left_to_right(text), 0)
        return "I don't know."


# --------------------------------------------------------------------------
# Real-endpoint adapter (never called by the test suite)
# --------------------------------------------------------------------------

class OpenAICompatibleModel:
    """Adapter for any OpenAI-compatible ``/chat/completions`` endpoint.

    Works against hosted APIs and local servers (vLLM, Ollama's OpenAI shim,
    LM Studio, ...). The API key is read from an environment variable at
    call time and is never stored on the object or written to reports.
    Stdlib ``urllib`` only, so the harness stays dependency-free.
    """

    def __init__(self, *, base_url: str, model: str,
                 api_key_env: str = "OPENAI_API_KEY",
                 system_prompt: str | None = None,
                 temperature: float = 0.0, timeout_s: float = 60.0,
                 name: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.name = name or model

    def complete(self, prompt: str) -> str:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload,
            headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])


def build_model(config: dict[str, Any]) -> Model:
    """Build a model from a config dict, e.g. loaded from a JSON config file.

    ``{"type": "mock", "variant": "strong"}`` or
    ``{"type": "openai_compatible", "base_url": ..., "model": ...}``.
    An optional ``system_prompt`` in the config is prepended for the HTTP
    adapter and ignored by the mock (the mock has no prompt to regress --
    which is exactly why real prompt A/Bs need the adapter).
    """
    kind = config.get("type")
    if kind == "mock":
        return MockModel(variant=config.get("variant", "strong"),
                         name=config.get("name"))
    if kind == "openai_compatible":
        return OpenAICompatibleModel(
            base_url=config["base_url"], model=config["model"],
            api_key_env=config.get("api_key_env", "OPENAI_API_KEY"),
            system_prompt=config.get("system_prompt"),
            temperature=float(config.get("temperature", 0.0)),
            name=config.get("name"))
    raise ValueError(f"unknown model type {kind!r} (want mock|openai_compatible)")
