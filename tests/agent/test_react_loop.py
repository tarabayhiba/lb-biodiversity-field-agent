from agent.llm_client import LLMClientError
from agent.react_loop import run_agent
from agent.tools import Tool, build_registry


class ScriptedLLMClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return self._responses.pop(0)


def _registry_with(name, run_fn):
    registry = build_registry()
    registry[name] = Tool(name=name, description="test", run=run_fn)
    return registry


def test_happy_path_one_tool_call_then_final_answer():
    responses = [
        'Thought: check kb\nAction: rag_lookup\nAction Input: {"query": "vulture"}\n',
        'Thought: got it\nFinal Answer: The Egyptian vulture is Endangered.\n',
    ]
    client = ScriptedLLMClient(responses)
    registry = _registry_with(
        "rag_lookup",
        lambda args: {"results": [{"chunk": "Endangered", "source": "s.md", "score": 0.9}]},
    )
    result = run_agent("what is its status?", llm_client=client, registry=registry)

    assert result["answer"] == "The Egyptian vulture is Endangered."
    assert result["clarification_needed"] is False
    assert client.calls == 2
    assert result["steps"][0]["action"] == "rag_lookup"


def test_parse_and_retry_recovers_from_malformed_output():
    responses = [
        'Thought: oops\nAction: rag_lookup\n',  # missing Action Input -> ParseError
        'Thought: fixed\nFinal Answer: done\n',
    ]
    client = ScriptedLLMClient(responses)
    result = run_agent("q", llm_client=client, registry=_registry_with("noop", lambda a: {}))

    assert result["answer"] == "done"
    assert client.calls == 2


def test_gives_up_gracefully_after_exhausting_parse_retries():
    responses = ["not even close to the format"] * 3
    client = ScriptedLLMClient(responses)
    result = run_agent("q", llm_client=client, registry={}, max_parse_retries=2)

    assert "couldn't produce a well-formed response" in result["answer"].lower()
    assert client.calls == 3


def test_confidence_gated_reflection_short_circuits_on_low_confidence():
    responses = ['Thought: check photo\nAction: classify_species\nAction Input: {}\n']
    client = ScriptedLLMClient(responses)
    registry = _registry_with(
        "classify_species",
        lambda args: {
            "species": "buteo_buteo", "confidence": 0.4,
            "top3": [{"species": "buteo_buteo", "confidence": 0.4}],
        },
    )
    result = run_agent("what bird is this?", image="fake_photo", llm_client=client, registry=registry)

    assert result["clarification_needed"] is True
    assert "buteo_buteo" in result["answer"]
    assert client.calls == 1  # loop short-circuits, doesn't ask the model again


def test_multi_tool_chaining_across_two_calls():
    responses = [
        'Thought: identify species first\nAction: classify_species\nAction Input: {}\n',
        'Thought: now check its status\nAction: rag_lookup\nAction Input: {"query": "aquila_heliaca status"}\n',
        'Thought: done\nFinal Answer: It is an Eastern Imperial Eagle, listed as Vulnerable.\n',
    ]
    client = ScriptedLLMClient(responses)
    registry = build_registry()
    registry["classify_species"] = Tool(
        name="classify_species", description="test",
        run=lambda args: {"species": "aquila_heliaca", "confidence": 0.95, "top3": []},
    )
    registry["rag_lookup"] = Tool(
        name="rag_lookup", description="test",
        run=lambda args: {"results": [{"chunk": "Vulnerable", "source": "aquila_heliaca.md", "score": 0.9}]},
    )
    result = run_agent(
        "what bird is this and is it endangered?", image="fake_photo", llm_client=client, registry=registry,
    )

    assert result["answer"] == "It is an Eastern Imperial Eagle, listed as Vulnerable."
    assert result["clarification_needed"] is False
    assert client.calls == 3
    assert [s["action"] for s in result["steps"] if s.get("action")] == ["classify_species", "rag_lookup"]


def test_unknown_tool_name_becomes_an_error_observation():
    responses = [
        'Thought: t\nAction: not_a_real_tool\nAction Input: {}\n',
        'Thought: t2\nFinal Answer: fallback\n',
    ]
    client = ScriptedLLMClient(responses)
    result = run_agent("q", llm_client=client, registry={})

    assert result["answer"] == "fallback"
    assert "unknown tool" in result["steps"][0]["observation"]["error"]


def test_max_steps_exhausted_returns_graceful_summary():
    responses = ['Thought: t\nAction: noop\nAction Input: {}\n'] * 3
    client = ScriptedLLMClient(responses)
    result = run_agent(
        "q", llm_client=client, registry=_registry_with("noop", lambda a: {"ok": True}), max_steps=3,
    )

    assert "wasn't able to reach a conclusive answer" in result["answer"]
    assert len(result["steps"]) == 3


def test_llm_client_error_returns_graceful_answer_instead_of_raising():
    class BrokenClient:
        def complete(self, messages):
            raise LLMClientError("ollama not running")

    result = run_agent("q", llm_client=BrokenClient(), registry={})
    assert "couldn't reach the orchestrator model" in result["answer"].lower()
