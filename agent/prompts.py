"""Prompt construction for the orchestrating agent (ARCHITECTURE.md Tool 5)."""

from __future__ import annotations

from agent.tools import Tool

CONFIDENCE_THRESHOLD = 0.7

_PROTOCOL_BLOCK = """\
You must respond using exactly this format, one step per turn:

Thought: <your reasoning about what to do next>
Action: <one tool name from the list above>
Action Input: <JSON object with that tool's arguments>

The loop will inject the real "Observation:" for you. Do not write your own
Observation. When you have enough information to answer, respond with:

Thought: <your reasoning>
Final Answer: <synthesized, source-tagged answer for the user>

Every claim in your Final Answer that comes from rag_lookup must cite the
`source` field it came from. Never answer with a species identification if
classify_species reported confidence below {threshold:.0%} — instead ask a
clarifying question or say the photo isn't clear enough, per the project's
confidence-gated reflection rule."""


def build_system_prompt(registry: dict[str, Tool]) -> str:
    tool_lines = "\n".join(f"- {tool.name}: {tool.description}" for tool in registry.values())
    return (
        "You are a biodiversity field agent for Lebanon's migratory bird "
        "corridor. You answer questions by calling tools, not by guessing "
        "from memory.\n\nAvailable tools:\n"
        f"{tool_lines}\n\n"
        f"{_PROTOCOL_BLOCK.format(threshold=CONFIDENCE_THRESHOLD)}"
    )


def build_user_message(question: str, has_image: bool) -> str:
    if has_image:
        return f"{question}\n\n(A photo is attached to this question.)"
    return question


def build_retry_prompt(error: str) -> str:
    return (
        "Your last response didn't follow the required format: "
        f"{error}\n\nRespond again for this same step, following the "
        "Thought/Action/Action Input (or Thought/Final Answer) format exactly."
    )
