from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent.parent / "app" / "streamlit_app.py")


def _fake_run_agent(question, image=None):
    return {
        "answer": f"Answer to: {question}",
        "steps": [
            {
                "thought": "t", "action": "rag_lookup",
                "action_input": {"query": question},
                "observation": {"results": []}, "final_answer": None,
            }
        ],
        "clarification_needed": False,
    }


def test_app_renders_answer_after_chat_input():
    with patch("agent.react_loop.run_agent", side_effect=_fake_run_agent):
        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("what is the Egyptian vulture's status?").run()

    assert not at.exception
    assert any(
        "Answer to: what is the Egyptian vulture's status?" in md.value for md in at.markdown
    )


def test_app_shows_warning_on_clarification_needed():
    def fake_clarify(question, image=None):
        return {"answer": "not confident enough", "steps": [], "clarification_needed": True}

    with patch("agent.react_loop.run_agent", side_effect=fake_clarify):
        at = AppTest.from_file(APP_PATH)
        at.run()
        at.chat_input[0].set_value("what bird is this?").run()

    assert not at.exception
    assert any("not confident enough" in w.value for w in at.warning)
