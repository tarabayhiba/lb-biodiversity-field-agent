from agent.prompts import (
    CONFIDENCE_THRESHOLD,
    build_retry_prompt,
    build_system_prompt,
    build_user_message,
)
from agent.tools import build_registry


def test_system_prompt_lists_every_tool():
    registry = build_registry()
    prompt = build_system_prompt(registry)
    for name in registry:
        assert name in prompt


def test_system_prompt_includes_protocol_keywords():
    prompt = build_system_prompt(build_registry())
    for keyword in ("Thought:", "Action:", "Action Input:", "Final Answer:"):
        assert keyword in prompt


def test_system_prompt_mentions_confidence_threshold():
    prompt = build_system_prompt(build_registry())
    assert f"{CONFIDENCE_THRESHOLD:.0%}" in prompt


def test_user_message_notes_attached_image():
    assert "attached" in build_user_message("what is this bird?", has_image=True).lower()


def test_user_message_without_image_is_unchanged():
    assert build_user_message("what is this bird?", has_image=False) == "what is this bird?"


def test_retry_prompt_includes_error_detail():
    prompt = build_retry_prompt("missing Action Input")
    assert "missing Action Input" in prompt
