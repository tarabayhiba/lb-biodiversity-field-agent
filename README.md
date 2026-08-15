# lb_biodiversity_field_agent
Agentic AI system for bird species ID and threat assessment along Lebanon's migratory flyway — combining a fine-tuned image classifier, RAG, live GBIF/eBird data, and a LoRA-tuned threat-report extractor, orchestrated by a ReAct agent.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The eBird-related code paths (`scripts/fetch_species_counts.py`, `tools/live_data.py`) need
a free API key set as an environment variable:

```
export EBIRD_API_KEY=your-key-here
```

Get a key at https://ebird.org/api/keygen. Without it, eBird calls are skipped (not an
error) and GBIF-only results are returned.
