"""Self-authored agent evaluation scenarios — CLAUDE.md Stage 3.

Each scenario poses a question (optionally with a photo) to `run_agent` and
checks: the right tools were called, in the order that matters; confidence-gated
reflection fires when it should; and where the answer should be source-traceable
(ARCHITECTURE.md's rule for rag_lookup-derived claims), that it actually cites a
source path.

Requires the orchestrator LLM (Ollama, ARCHITECTURE.md Tool 5) to be running.
`run_agent`'s default OllamaClient surfaces a clear error if it's unreachable —
scenarios report that as a failure rather than crashing, so this script is safe
to run before the model is pulled/serving.

Usage:
    python eval/agent_scenarios.py
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from agent.react_loop import run_agent

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Scenario:
    id: str
    question: str
    expected_tools: tuple[str, ...]
    image: Optional[object] = None  # None, a Path to a fixture, or a zero-arg factory
    expect_clarification: bool = False
    check_answer: Optional[Callable[[str], bool]] = None
    answer_check_description: str = ""


def _has_source_citation(answer: str) -> bool:
    """rag_lookup's `source` is a repo-relative path (data/raw/...); a properly
    source-tagged Final Answer should quote it, per ARCHITECTURE.md's rule that
    every rag_lookup-derived claim must cite its source."""
    return "data/raw/" in answer


def _mentions_threat_extraction(answer: str) -> bool:
    lowered = answer.lower()
    return "akkar" in lowered or "illegal_shooting" in lowered or "shooting" in lowered


def _blank_photo() -> io.BytesIO:
    """A featureless synthetic image — no real bird content, so the classifier
    should never be confident about it. Used to test the confidence-gated
    reflection path without needing a curated fixture photo."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (300, 300), color=(128, 128, 128)).save(buf, format="JPEG")
    buf.seek(0)
    return buf


# A real bird photo isn't tracked in this repo (curated training images live
# outside version control), so the "confident classification" scenario is
# opt-in via this env var rather than silently skipped or faked with a
# meaningless synthetic image.
_SAMPLE_PHOTO_ENV = "EVAL_SAMPLE_PHOTO"

SCENARIOS: list[Scenario] = [
    Scenario(
        id="species_status_text_only",
        question="What is the IUCN conservation status of the Eastern Imperial Eagle in Lebanon?",
        expected_tools=("rag_lookup",),
        check_answer=_has_source_citation,
        answer_check_description="should cite a source path (e.g. data/raw/species_profiles/aquila_heliaca.md)",
    ),
    Scenario(
        id="protected_area_lookup",
        question="What habitat does the Shouf Biosphere Reserve protect?",
        expected_tools=("rag_lookup",),
        check_answer=_has_source_citation,
        answer_check_description="should cite a protected-area source path",
    ),
    Scenario(
        id="threat_report_extraction",
        question=(
            "Extract the structured threat record from this report: 'Hunters in "
            "Akkar were filmed shooting migratory storks and eagles with military "
            "rifles on April 9, 2023.'"
        ),
        expected_tools=("extract_threat_report",),
        check_answer=_mentions_threat_extraction,
        answer_check_description="should surface the extracted location/threat_type",
    ),
    Scenario(
        id="occurrence_data_lookup",
        question="How many recent Lebanon occurrence records are there for the Egyptian Vulture?",
        expected_tools=("get_occurrence_data",),
        answer_check_description="no fixed content check — live GBIF/eBird data changes",
    ),
    Scenario(
        id="low_confidence_photo_triggers_clarification",
        question="What species is in this photo?",
        image=_blank_photo,
        expected_tools=("classify_species",),
        expect_clarification=True,
        answer_check_description="a low-confidence classification should ask for a clearer photo, not guess",
    ),
    Scenario(
        id="photo_id_then_status",
        question="What bird is this, and what's its conservation status?",
        image=Path(os.environ[_SAMPLE_PHOTO_ENV]) if os.environ.get(_SAMPLE_PHOTO_ENV) else None,
        expected_tools=("classify_species", "rag_lookup"),
        check_answer=_has_source_citation,
        answer_check_description=(
            f"classify then look up the identified species; needs a real photo — "
            f"set {_SAMPLE_PHOTO_ENV}=path/to/photo.jpg, otherwise skipped"
        ),
    ),
]


def _tool_sequence(steps: list[dict]) -> list[str]:
    return [s["action"] for s in steps if s.get("action")]


def _is_subsequence(expected: tuple[str, ...], actual: list[str]) -> bool:
    """True if every tool in `expected` appears in `actual`, in that relative
    order (not necessarily contiguous — other tool calls may fall between)."""
    it = iter(actual)
    return all(tool in it for tool in expected)


@dataclass
class ScenarioResult:
    scenario_id: str
    skipped_reason: Optional[str]
    tools_called: list[str]
    tool_order_ok: bool
    clarification_ok: bool
    answer_check_ok: Optional[bool]
    orchestrator_unreachable: bool
    answer: str

    @property
    def success(self) -> bool:
        if self.skipped_reason is not None:
            return False
        return (
            not self.orchestrator_unreachable
            and self.tool_order_ok
            and self.clarification_ok
            and self.answer_check_ok is not False
        )


def run_scenario(scenario: Scenario, llm_client=None) -> ScenarioResult:
    image = scenario.image
    if callable(image):
        image = image()
    elif isinstance(image, Path):
        if not image.exists():
            return ScenarioResult(
                scenario.id, skipped_reason=f"fixture not found: {image}",
                tools_called=[], tool_order_ok=False, clarification_ok=False,
                answer_check_ok=None, orchestrator_unreachable=False, answer="",
            )
        image = open(image, "rb")
    elif image is None and scenario.id == "photo_id_then_status":
        return ScenarioResult(
            scenario.id, skipped_reason=f"{_SAMPLE_PHOTO_ENV} not set — no photo fixture provided",
            tools_called=[], tool_order_ok=False, clarification_ok=False,
            answer_check_ok=None, orchestrator_unreachable=False, answer="",
        )

    result = run_agent(scenario.question, image=image, llm_client=llm_client)
    tools_called = _tool_sequence(result["steps"])
    orchestrator_unreachable = "Couldn't reach the orchestrator model" in result["answer"]

    return ScenarioResult(
        scenario_id=scenario.id,
        skipped_reason=None,
        tools_called=tools_called,
        tool_order_ok=_is_subsequence(scenario.expected_tools, tools_called),
        clarification_ok=result["clarification_needed"] == scenario.expect_clarification,
        answer_check_ok=scenario.check_answer(result["answer"]) if scenario.check_answer else None,
        orchestrator_unreachable=orchestrator_unreachable,
        answer=result["answer"],
    )


def run_all(llm_client=None) -> list[ScenarioResult]:
    results = [run_scenario(s, llm_client=llm_client) for s in SCENARIOS]

    ran = [r for r in results if r.skipped_reason is None]
    skipped = [r for r in results if r.skipped_reason is not None]
    task_success_rate = sum(r.success for r in ran) / len(ran) if ran else 0.0
    tool_call_correctness_rate = sum(r.tool_order_ok for r in ran) / len(ran) if ran else 0.0

    print(f"{len(ran)} run, {len(skipped)} skipped\n")
    for r in results:
        if r.skipped_reason:
            print(f"[SKIP] {r.scenario_id}: {r.skipped_reason}")
            continue
        status = "PASS" if r.success else "FAIL"
        print(f"[{status}] {r.scenario_id}")
        print(f"    tools called: {r.tools_called}")
        if not r.tool_order_ok:
            print("    ✗ expected tool sequence not found")
        if not r.clarification_ok:
            print("    ✗ clarification_needed mismatch")
        if r.answer_check_ok is False:
            print("    ✗ answer content check failed")
        if r.orchestrator_unreachable:
            print("    ✗ orchestrator model unreachable")
        print(f"    answer: {r.answer[:200]}")

    print(f"\ntask success rate: {task_success_rate:.0%} ({sum(r.success for r in ran)}/{len(ran)})")
    print(f"tool-call correctness rate: {tool_call_correctness_rate:.0%} ({sum(r.tool_order_ok for r in ran)}/{len(ran)})")
    return results


if __name__ == "__main__":
    run_all()
