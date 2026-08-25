"""Common tool-call interface for the orchestrating agent — Stage 2 ("Wrap
each tool behind a common call signature") per ARCHITECTURE.md §4.

Wraps the four ARCHITECTURE.md tools (classify_species, rag_lookup,
get_occurrence_data, extract_threat_report) behind one shape:
    Tool.run(action_input: dict) -> dict
so agent/react_loop.py can dispatch on the LLM's `Action` name without
knowing each underlying tool's real Python signature. Every wrapper catches
its own exceptions and returns {"error": str} instead of raising, so the
loop can always inject a well-formed Observation regardless of tool outcome.

Tool 1 (classify_species) doesn't take its image through Action Input —
local LLMs can't usefully round-trip image bytes through JSON text — so the
image is bound per-run via `build_registry(image=...)` instead; the LLM's
Action Input for this tool is just `{}`.

Tool 2 (extract_threat_report) is a stub: Track B's fine-tuned extractor
isn't ready yet (CLAUDE.md Stage 1 Track B). It's registered so the agent's
prompt lists it and the ReAct loop can route to it, but calling it returns a
graceful "not available" error instead of a real extraction, so the model
doesn't fabricate threat-report fields. Swap in the real implementation
later by replacing `_extract_threat_report_stub` with a call into Track B's
extractor module — the registry entry's name/description/shape stay put.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from tools.live_data import get_occurrence_data
from tools.rag import rag_lookup
from tools.species_classifier import ImageInput, classify_species


@dataclass
class Tool:
    name: str
    description: str
    run: Callable[[dict], dict]


def _classify_species_wrapper(image: Optional[ImageInput]) -> Callable[[dict], dict]:
    def run(args: dict) -> dict:
        if image is None:
            return {"error": "no image was provided with this question — ask the user to upload a photo"}
        try:
            return classify_species(image)
        except Exception as exc:  # noqa: BLE001 - tool boundary, must not raise
            return {"error": f"classify_species failed: {exc}"}
    return run


def _rag_lookup_wrapper(args: dict) -> dict:
    query = args.get("query")
    if not query:
        return {"error": "rag_lookup requires a non-empty 'query' string in Action Input"}
    k = args.get("k", 5)
    try:
        results = rag_lookup(query, k=k)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"rag_lookup failed: {exc}"}
    return {"results": results}


def _get_occurrence_data_wrapper(args: dict) -> dict:
    region = args.get("region", "LB")
    species = args.get("species")
    try:
        return get_occurrence_data(region=region, species=species)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"get_occurrence_data failed: {exc}"}


def _extract_threat_report_stub(args: dict) -> dict:
    return {
        "error": (
            "extract_threat_report is not available yet — Track B's fine-tuned "
            "extractor is still in progress. Do not fabricate threat-report "
            "fields; tell the user this tool is unavailable."
        )
    }


def build_registry(image: Optional[ImageInput] = None) -> dict[str, Tool]:
    """Build the tool registry for one agent run, binding `image` (if any) to
    the classify_species tool. Call once per run_agent() invocation."""
    return {
        "classify_species": Tool(
            name="classify_species",
            description=(
                "Identify the bird species in the photo attached to this question. "
                "Action Input: {} (no arguments — uses the attached photo). "
                'Returns {"species", "confidence", "top3": [{"species","confidence"}, ...]}.'
            ),
            run=_classify_species_wrapper(image),
        ),
        "rag_lookup": Tool(
            name="rag_lookup",
            description=(
                "Retrieve grounded facts from the knowledge base (species profiles, "
                "protected-area descriptions, incident summaries). "
                'Action Input: {"query": "<search text>", "k": <optional int, default 5>}. '
                'Returns {"results": [{"chunk","source","score"}, ...]}.'
            ),
            run=_rag_lookup_wrapper,
        ),
        "get_occurrence_data": Tool(
            name="get_occurrence_data",
            description=(
                "Current sighting density for a species/region from GBIF/eBird. "
                'Action Input: {"region": "<optional ISO country code, default \\"LB\\">", '
                '"species": "<optional scientific name>"}. '
                'Returns {"counts", "date_range", "records", ...}.'
            ),
            run=_get_occurrence_data_wrapper,
        ),
        "extract_threat_report": Tool(
            name="extract_threat_report",
            description=(
                "Extract structured fields (species, location, threat_type, date) from "
                "unstructured threat-report text. NOT YET AVAILABLE (Track B in progress) "
                "— calling it returns an error; don't rely on it for now. "
                'Action Input: {"text": "<report text>"}.'
            ),
            run=_extract_threat_report_stub,
        ),
    }
