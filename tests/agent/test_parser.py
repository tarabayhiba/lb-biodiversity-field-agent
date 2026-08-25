import pytest

from agent.parser import ParseError, parse_step


def test_parses_action_step():
    raw = (
        'Thought: I should check the knowledge base\n'
        'Action: rag_lookup\n'
        'Action Input: {"query": "Egyptian vulture status"}\n'
    )
    step = parse_step(raw)
    assert step.action == "rag_lookup"
    assert step.action_input == {"query": "Egyptian vulture status"}
    assert step.final_answer is None


def test_parses_final_answer_step():
    raw = 'Thought: I have enough info\nFinal Answer: It is an Egyptian vulture.\n'
    step = parse_step(raw)
    assert step.final_answer == "It is an Egyptian vulture."
    assert step.action is None


def test_truncates_hallucinated_observation():
    raw = (
        'Thought: t\nAction: rag_lookup\nAction Input: {"query": "x"}\n'
        'Observation: {"results": []}\nThought: fake continuation\nFinal Answer: nope\n'
    )
    step = parse_step(raw)
    assert step.action == "rag_lookup"
    assert step.final_answer is None


def test_strips_json_code_fence():
    raw = 'Thought: t\nAction: rag_lookup\nAction Input: ```json\n{"query": "x"}\n```\n'
    step = parse_step(raw)
    assert step.action_input == {"query": "x"}


def test_final_answer_takes_priority_over_action():
    raw = 'Thought: t\nAction: rag_lookup\nAction Input: {"query": "x"}\nFinal Answer: done\n'
    step = parse_step(raw)
    assert step.final_answer == "done"
    assert step.action is None


def test_missing_action_and_final_answer_raises():
    with pytest.raises(ParseError):
        parse_step("Thought: just thinking, nothing else\n")


def test_action_without_action_input_raises():
    with pytest.raises(ParseError):
        parse_step("Thought: t\nAction: rag_lookup\n")


def test_invalid_json_action_input_raises():
    with pytest.raises(ParseError):
        parse_step('Thought: t\nAction: rag_lookup\nAction Input: {not json}\n')


def test_non_object_action_input_raises():
    with pytest.raises(ParseError):
        parse_step('Thought: t\nAction: rag_lookup\nAction Input: ["a", "b"]\n')
