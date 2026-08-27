from eval.agent_scenarios import _is_subsequence


def test_subsequence_exact_match():
    assert _is_subsequence(("a", "b"), ["a", "b"])


def test_subsequence_allows_gaps():
    assert _is_subsequence(("a", "c"), ["a", "b", "c"])


def test_subsequence_wrong_order_fails():
    assert not _is_subsequence(("b", "a"), ["a", "b"])


def test_subsequence_missing_tool_fails():
    assert not _is_subsequence(("a", "c"), ["a", "b"])


def test_subsequence_empty_expected_always_true():
    assert _is_subsequence((), ["a", "b"])
