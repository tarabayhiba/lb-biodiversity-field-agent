"""Tolerant parser for the ReAct text protocol (Thought/Action/Action Input, or Final Answer).

Local models drift from the exact format, so this tolerates whitespace, markdown
code fences around JSON, and hallucinated "Observation:" sections (real ones are
injected by the loop, so anything from "Observation:" onward is stripped first).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_LABELS = ("Thought", "Action", "Action Input", "Observation", "Final Answer")
_LABEL_RE = re.compile(r"(?m)^(" + "|".join(re.escape(l) for l in _LABELS) + r"):\s*")
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


class ParseError(Exception):
    pass


@dataclass
class ParsedStep:
    thought: str | None
    action: str | None
    action_input: dict | None
    final_answer: str | None


def _split_labels(raw: str) -> dict[str, str]:
    matches = list(_LABEL_RE.finditer(raw))
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        label = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        sections[label] = raw[start:end].strip()
    return sections


def parse_step(raw: str) -> ParsedStep:
    raw = raw.split("Observation:")[0]
    sections = _split_labels(raw)

    if "Final Answer" in sections:
        return ParsedStep(
            thought=sections.get("Thought"),
            action=None,
            action_input=None,
            final_answer=sections["Final Answer"],
        )

    if "Action" not in sections:
        raise ParseError("no 'Action:' or 'Final Answer:' found in the model's output")
    if "Action Input" not in sections:
        raise ParseError(
            f"found 'Action: {sections['Action']}' but no 'Action Input:' — "
            "every Action must be followed by an 'Action Input:' line with JSON args"
        )

    action = sections["Action"].strip()
    raw_input = sections["Action Input"].strip()
    fence_match = _FENCE_RE.match(raw_input)
    if fence_match:
        raw_input = fence_match.group(1).strip()

    try:
        action_input = json.loads(raw_input)
    except json.JSONDecodeError as exc:
        raise ParseError(f"'Action Input:' was not valid JSON ({exc}): {raw_input!r}") from exc

    if not isinstance(action_input, dict):
        raise ParseError(
            f"'Action Input:' must be a JSON object, got {type(action_input).__name__}: {raw_input!r}"
        )

    return ParsedStep(
        thought=sections.get("Thought"),
        action=action,
        action_input=action_input,
        final_answer=None,
    )
