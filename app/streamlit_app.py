"""Streamlit UI — thin interaction layer per ARCHITECTURE.md's "Streamlit UI"
component. Photo upload + free-text question in, synthesized source-tagged
answer out, via agent.react_loop.run_agent — no separate frontend.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run` sets sys.path[0] to this file's own directory (app/), not
# the repo root, so the top-level `agent` package isn't importable otherwise.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from agent.react_loop import run_agent

st.set_page_config(page_title="Lebanon Biodiversity Field Agent", page_icon="🦅")

# .streamlit/config.toml's primaryColor (red) only applies to focus/active
# widget states by default — the file-uploader and chat-input buttons stay
# plain at rest. This makes the red accent visible there too.
st.markdown(
    """
    <style>
    [data-testid="stFileUploaderDropzone"] button,
    button[kind="secondary"] {
        border-color: #D7141A;
        color: #D7141A;
    }
    [data-testid="stFileUploaderDropzone"] button:hover,
    button[kind="secondary"]:hover {
        border-color: #D7141A;
        color: #FFFFFF;
        background-color: #D7141A;
    }
    [data-testid="stChatInputSubmitButton"],
    [data-testid="stChatInput"] button {
        background-color: #D7141A;
        border-color: #D7141A;
    }
    [data-testid="stChatInputSubmitButton"]:hover,
    [data-testid="stChatInput"] button:hover {
        background-color: #A80F14;
        border-color: #A80F14;
    }
    [data-testid="stChatInputSubmitButton"] svg,
    [data-testid="stChatInput"] button svg {
        fill: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🦅 Lebanon Biodiversity Field Agent")
st.caption(
    "Upload a bird photo and/or ask a question about species, protected areas, "
    "or threat reports along Lebanon's migratory corridor."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

uploaded_image = st.file_uploader("Photo (optional)", type=["jpg", "jpeg", "png"])
if uploaded_image is not None:
    st.image(uploaded_image, caption="Attached photo", width=240)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about a species, protected area, or threat report...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Reasoning..."):
            result = run_agent(question, image=uploaded_image)

        if result["clarification_needed"]:
            st.warning(result["answer"])
        else:
            st.markdown(result["answer"])

        with st.expander("Reasoning steps"):
            for i, step in enumerate(result["steps"], start=1):
                if step.get("final_answer"):
                    st.markdown(f"**Step {i} — Final Answer:** {step['final_answer']}")
                else:
                    st.markdown(
                        f"**Step {i} — Thought:** {step.get('thought')}\n\n"
                        f"**Action:** `{step.get('action')}`  \n"
                        f"**Action Input:** `{step.get('action_input')}`  \n"
                        f"**Observation:** `{step.get('observation')}`"
                    )

    st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
