"""Hand-rolled ReAct loop — ARCHITECTURE.md Tool 5.

reason -> act -> observe -> repeat, driven by the text protocol in
agent/prompts.py and parsed by agent/parser.py, dispatching tool calls
through agent/tools.py's registry. Implements confidence-gated reflection
deterministically in the loop itself (not just via a prompt instruction) so
a below-threshold classifier result can never reach the user as a guess.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Optional

from agent.llm_client import LLMClient, LLMClientError, OllamaClient
from agent.parser import ParseError, parse_step
from agent.prompts import CONFIDENCE_THRESHOLD, build_retry_prompt, build_system_prompt, build_user_message
from agent.tools import Tool, build_registry
from tools.species_classifier import ImageInput


@dataclass
class Step:
    thought: Optional[str]
    action: Optional[str]
    action_input: Optional[dict]
    observation: Optional[dict]
    final_answer: Optional[str]


def _clarification_for_low_confidence(observation: dict) -> str:
    top3 = observation.get("top3", [])
    candidates = ", ".join(f"{c['species']} ({c['confidence']:.0%})" for c in top3) or "no confident candidates"
    return (
        "I'm not confident enough in this photo to identify the species "
        f"(top candidates: {candidates}). Could you share a clearer or "
        "closer photo, or tell me what you already suspect it is?"
    )


def run_agent(
    question: str,
    image: Optional[ImageInput] = None,
    llm_client: Optional[LLMClient] = None,
    registry: Optional[dict[str, Tool]] = None,
    max_steps: int = 6,
    max_parse_retries: int = 2,
) -> dict:
    """Run the ReAct loop for one user turn.

    Returns {"answer": str, "steps": [Step-shaped dict, ...], "clarification_needed": bool}.
    `registry` and `llm_client` default to the real ones (build_registry(image),
    OllamaClient()) but can be injected for testing.
    """
    llm_client = llm_client or OllamaClient()
    registry = registry if registry is not None else build_registry(image=image)

    messages = [
        {"role": "system", "content": build_system_prompt(registry)},
        {"role": "user", "content": build_user_message(question, has_image=image is not None)},
    ]
    steps: list[Step] = []

    for _ in range(max_steps):
        parsed = None
        last_error = None
        for attempt in range(max_parse_retries + 1):
            try:
                raw = llm_client.complete(messages)
            except LLMClientError as exc:
                return {
                    "answer": f"Couldn't reach the orchestrator model: {exc}",
                    "steps": [asdict(s) for s in steps],
                    "clarification_needed": False,
                }
            messages.append({"role": "assistant", "content": raw})
            try:
                parsed = parse_step(raw)
                break
            except ParseError as exc:
                last_error = exc
                if attempt < max_parse_retries:
                    messages.append({"role": "user", "content": build_retry_prompt(str(exc))})

        if parsed is None:
            return {
                "answer": (
                    f"I couldn't produce a well-formed response after "
                    f"{max_parse_retries + 1} attempts ({last_error}). "
                    "Please try rephrasing your question."
                ),
                "steps": [asdict(s) for s in steps],
                "clarification_needed": False,
            }

        if parsed.final_answer is not None:
            steps.append(Step(parsed.thought, None, None, None, parsed.final_answer))
            return {
                "answer": parsed.final_answer,
                "steps": [asdict(s) for s in steps],
                "clarification_needed": False,
            }

        tool = registry.get(parsed.action)
        if tool is None:
            observation = {"error": f"unknown tool {parsed.action!r} — available: {sorted(registry)}"}
        else:
            observation = tool.run(parsed.action_input or {})

        steps.append(Step(parsed.thought, parsed.action, parsed.action_input, observation, None))

        if (
            parsed.action == "classify_species"
            and isinstance(observation.get("confidence"), (int, float))
            and observation["confidence"] < CONFIDENCE_THRESHOLD
        ):
            return {
                "answer": _clarification_for_low_confidence(observation),
                "steps": [asdict(s) for s in steps],
                "clarification_needed": True,
            }

        messages.append({"role": "user", "content": f"Observation: {json.dumps(observation)}"})

    return {
        "answer": (
            f"I wasn't able to reach a conclusive answer within {max_steps} steps. "
            "Here's what I found so far — you may want to ask a narrower question."
        ),
        "steps": [asdict(s) for s in steps],
        "clarification_needed": False,
    }
