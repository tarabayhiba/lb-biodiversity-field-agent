# Lebanon Biodiversity Field Agent

Twice a year, hundreds of thousands of migratory birds funnel through
Lebanon's narrow airspace between Africa and Europe — and so does a
disproportionate amount of illegal hunting and trapping. This project is an
agentic AI system that tries to be useful about that: point it at a bird
photo or ask it a question, and it reasons its way to an answer using a
fine-tuned classifier, a fine-tuned information extractor, a knowledge base,
and live sighting data — not by guessing from memory.

It's a solo course project (LebNet Tech Fellows 2026), not a production
conservation tool. It's also, genuinely, a small flock of five different ML
techniques wearing a trenchcoat and calling itself one agent.

## What it actually does

Ask it things like:

> *"What is the IUCN status of the Egyptian Vulture, and where has it been sighted recently in Lebanon?"*

...and it will:

1. Reason about which tools it needs (out loud, in a `Thought:` / `Action:` /
   `Action Input:` protocol you can watch in the UI's "Reasoning steps"
   expander)
2. Look up grounded facts in a local knowledge base (RAG over species
   profiles, protected-area descriptions, and incident summaries)
3. Pull live sighting counts from GBIF/eBird
4. Optionally classify a bird photo you upload — and if it's not confident
   enough, it asks for a better photo instead of guessing
5. Optionally extract structured `{species, location, threat_type, date}`
   fields from a pasted threat report
6. Synthesize all of that into one source-traceable answer

All of it runs **locally and free** — no API keys required for the LLM
itself (it talks to a local Ollama model), though `EBIRD_API_KEY` unlocks
richer live-sighting data.

## The five pieces

| # | Component | What it is |
|---|---|---|
| 1 | Species classifier | EfficientNet-B0, fine-tuned on curated GBIF photos, 25 species |
| 2 | Threat-report extractor | LoRA fine-tune of Qwen2.5-0.5B-Instruct, structured JSON out |
| 3 | RAG knowledge base | Chroma + local `sentence-transformers` embeddings |
| 4 | Live data tool | Direct GBIF + eBird API calls for current sighting density |
| 5 | Orchestrating agent | Hand-rolled ReAct loop, local Qwen2.5-7B-Instruct via Ollama |

## Does it actually work? (the numbers, not the vibes)

- **Classifier:** 53.2% top-1 / 75.9% top-3 accuracy on a held-out test split
  (25 classes).
- **Extractor, fine-tuned vs. prompted baseline** (the actual fine-tuning
  deliverable): `threat_type` accuracy jumps 0.25 → 0.75; species-extraction
  F1 jumps 0.063 → 0.438.
- **Agent, against the live model:** 100% tool-call correctness, 60%
  end-to-end task success — it consistently picks the right tools and finds
  the right facts, but doesn't always cite its source strictly enough to
  pass the stricter check. Turns take ~140s on CPU.

The full, unflattering breakdown — what's small, what's missing, what we'd
fix first, plus the learning takeaways and reflection — is in
[`PROJECT_REPORT.md`](PROJECT_REPORT.md). Reading a project's limitations
section is the fastest way to tell if the people who built it know what
they built; this one's written to survive that test.

## How to run it (no coding experience needed)

This section assumes you've never used a terminal before. It's just a window
where you type commands instead of clicking — every step below tells you
exactly what to type and what it does. Do the steps in order, once each,
top to bottom.

**What you need first:**
- A Mac or Linux computer (a fresh Windows setup needs an extra step not
  covered here — ask if that's you)
- [Python](https://www.python.org/downloads/) installed (this project needs
  version 3.10 or newer)

### Step 1 — Open a terminal in this folder

On Mac: open **Terminal** (search for it with Spotlight, ⌘+Space). On Linux:
open your terminal app. Then type `cd ` (with a trailing space), drag this
project's folder into the window, and press Enter — that moves you "into"
the project so the rest of the commands work.

### Step 2 — Set up a private space for this project's tools

Copy-paste each line below one at a time, pressing Enter after each. This
only needs to be done once, ever, on this computer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

What's happening: the first line creates a little isolated folder (`.venv`)
just for this project's dependencies, so they don't clash with anything else
on your computer. The second line "switches into" that space. The third line
downloads everything the project needs — this can take a few minutes.

*(Every time you come back later to run the app again, you only need to
redo the second line, `source .venv/bin/activate`, before Step 4.)*

### Step 3 — Install the free local AI model

This project runs its own AI model on your computer instead of paying for a
cloud service. Go to [ollama.com](https://ollama.com), download and install
Ollama like any normal app, then back in your terminal run:

```bash
ollama pull qwen2.5:7b-instruct
```

This downloads the model (a few gigabytes — it'll take a while depending on
your internet). You only need to do this once.

*Optional:* if you also want live bird-sighting data instead of a smaller
built-in dataset, get a free key at
[ebird.org/api/keygen](https://ebird.org/api/keygen) and run:

```bash
export EBIRD_API_KEY=paste-your-key-here
```

Skip this if you'd rather not bother — the app still works fine without it.

### Step 4 — Start the app

```bash
streamlit run app/streamlit_app.py
```

A browser tab should open by itself. If it doesn't, the terminal will print
a web address like `http://localhost:8501` — copy that into your browser.

You'll see a page titled "Lebanon Biodiversity Field Agent." Upload a bird
photo, type a question in the box at the bottom, or both. Click the little
"Reasoning steps" arrow under any answer if you're curious how it figured
that out.

To stop the app, go back to the terminal window and press `Ctrl+C`.

---

**For the technically curious**, here's how to check the project's automated
tests pass and re-run its own evaluation of the agent (needs Step 3's model
running):

```bash
pytest                        # runs the test suite
python -m eval.agent_scenarios   # re-checks the agent against real questions
```

## Repo layout

```
data/       raw and processed data (species lists, threat reports, RAG chroma store)
models/     trained classifier + LoRA extractor artifacts
tools/      the four callable tools (classifier, extractor, RAG, live data)
agent/      the ReAct loop, prompts, parser, and Ollama client
app/        the Streamlit UI
eval/       self-authored agent evaluation scenarios
notebooks/  exploratory data pulls and fine-tuning notebooks
```
