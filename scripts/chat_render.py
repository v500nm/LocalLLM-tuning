"""Render training rows with the model's own chat template, exactly as llama-server sees them (Step 8).

The template comes from the GGUF that is served daily (config/chat_templates/<profile>.jinja), so the
text the model is trained on is the text it later receives. Loss spans are found by rendering
prefixes, which also proves the template is prefix-stable for the row.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

from scripts.common import REPO_ROOT

TEMPLATE_DIR = REPO_ROOT / "config" / "chat_templates"


class TemplatePrefixError(ValueError):
    """Raised when rendering a prefix of the conversation does not yield a prefix of the full text."""


def load_template(profile_name: str) -> str:
    path = TEMPLATE_DIR / f"{profile_name}.jinja"
    if not path.is_file():
        raise FileNotFoundError(f"chat template missing: {path} (extract it from the served GGUF)")
    return path.read_text(encoding="utf-8")


def _raise(message: str) -> None:
    raise ValueError(message)


def _tojson(value: Any, indent: int | None = None, ensure_ascii: bool = False, sort_keys: bool = False) -> str:
    return json.dumps(value, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys)


def _environment() -> ImmutableSandboxedEnvironment:
    # Same settings as transformers' chat-template renderer.
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def to_template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip harness-only keys and give tool-call arguments as objects, as chat templates expect."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        clean: dict[str, Any] = {"role": msg["role"], "content": msg.get("content") or ""}
        if msg.get("tool_call_id"):
            clean["tool_call_id"] = msg["tool_call_id"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append({"id": tc.get("id"), "type": "function", "function": {"name": fn.get("name"), "arguments": args}})
        if calls:
            clean["tool_calls"] = calls
        out.append(clean)
    return out


def normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Keep only the fields llama-server passes to the template (it drops e.g. "strict")."""
    if not tools:
        return None
    out = []
    for tool in tools:
        fn = tool.get("function", tool)
        clean_fn = {"name": fn["name"]}
        if "description" in fn:
            clean_fn["description"] = fn["description"]
        if "parameters" in fn:
            clean_fn["parameters"] = fn["parameters"]
        out.append({"type": "function", "function": clean_fn})
    return out


def render(
    messages: list[dict[str, Any]],
    template: str,
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
) -> str:
    tmpl = _environment().from_string(template)
    return tmpl.render(
        messages=to_template_messages(messages),
        tools=normalize_tools(tools),
        add_generation_prompt=add_generation_prompt,
        bos_token="",
        eos_token="<|im_end|>",
    )


def render_with_loss_spans(
    row: dict[str, Any],
    template: str,
) -> tuple[str, list[tuple[int, int]]]:
    """Return (full_text, [(start, end)]) where each span covers one train=true assistant turn.

    A span starts after the generation prompt ("<|im_start|>assistant\\n") and ends after the turn's
    end token, so the model learns to stop.
    """
    messages = row["messages"]
    tools = row.get("tools") or None
    full = render(messages, template, tools=tools)
    spans: list[tuple[int, int]] = []
    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant" or msg.get("train") is not True:
            continue
        before = render(messages[:i], template, tools=tools, add_generation_prompt=True)
        through = render(messages[: i + 1], template, tools=tools)
        if not full.startswith(before) or not full.startswith(through) or len(through) < len(before):
            raise TemplatePrefixError(f"row {row.get('id')}: template is not prefix-stable at message {i}")
        end = len(through)
        # Keep the newline after <|im_end|> out of the loss; the model emits <|im_end|> and stops.
        while end > len(before) and full[end - 1] == "\n":
            end -= 1
        spans.append((len(before), end))
    return full, spans
