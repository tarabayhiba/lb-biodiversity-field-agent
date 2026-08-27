"""Fine-tuned threat-report extractor — Architecture component 2 (`tools/threat_extractor.py`).

Turns unstructured SPNL/CABS/news text into a structured threat record, per
`ARCHITECTURE.md` Tool 2's interface: `extract_threat_report(text) -> {species,
location, threat_type, date}` (JSON). Backed by a LoRA adapter fine-tuned on
`data/raw/threat_reports/threat_reports_draft.json` — see
`notebooks/04_extractor_finetune.ipynb` for the fine-tune, the zero/few-shot
baseline it's benchmarked against, and the held-out evaluation.

Runtime deviation from `ARCHITECTURE.md` (documented in the notebook and
`summary.md`): the base model is `Qwen/Qwen2.5-0.5B-Instruct` (below the
architecture's 0.8B-4B range) run via plain HuggingFace `transformers` + `peft`
LoRA on CPU, not Unsloth/QLoRA — the machine's network couldn't reasonably pull
the CUDA `torch` build, and Unsloth/bitsandbytes 4-bit quantization are both
CUDA-only. Served as a separate process/checkpoint from the orchestrator model
(Stage 2), consistent with the architecture's runtime note — this module has no
dependency on the orchestrator LLM.

The model and tokenizer are lazy-loaded on first call and cached at module
level, so importing this module is cheap and repeated calls don't reload the
adapter from disk each time.

Usage:
    python tools/threat_extractor.py "Videos filmed in Akkar show hunters..."
    echo "some report text" | python tools/threat_extractor.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ADAPTER_DIR = REPO_ROOT / "models/extractor_lora"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Must match notebooks/04_extractor_finetune.ipynb's schema exactly — the
# fine-tuned adapter was trained against this instruction and vocabulary.
THREAT_TYPES = [
    "illegal_shooting", "illegal_trapping", "illegal_night_hunting",
    "illegal_captivity", "illegal_captivity_trade", "illegal_falconry_use",
    "illegal_hunting_arrest", "market_trade", "habitat_pollution",
    "general_threat_context",
]

SYSTEM_INSTRUCTION = (
    "You are an information-extraction system for Lebanese bird-conservation "
    "threat reports. Given a news/NGO report about a threat to birds in "
    "Lebanon, extract a single JSON object with exactly these fields:\n"
    '- "species": list of bird species/group names mentioned as affected (strings, as named in the text)\n'
    '- "location": the specific place name mentioned (village/region, Lebanon), as a short string\n'
    f'- "threat_type": exactly one of {THREAT_TYPES}\n'
    '- "date": the date or date range the incident refers to, in the format given in the text (e.g. YYYY-MM-DD or YYYY-YYYY)\n\n'
    "Respond with ONLY the JSON object, no other text, no markdown fences."
)

_model = None
_tokenizer = None


def _load():
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"No adapter found at {ADAPTER_DIR} — run notebooks/04_extractor_finetune.ipynb first."
        )
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    # float32, matching notebooks/04_extractor_finetune.ipynb's training setup — bf16 has no
    # hardware support on this CPU and is ~150x slower here (benchmarked), so fp32 is used
    # despite the larger footprint. Avoids a train/inference dtype mismatch either way.
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    model.eval()
    _model, _tokenizer = model, tokenizer
    return model, tokenizer


def _parse_model_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def extract_threat_report(text: str) -> dict:
    """Extract {species, location, threat_type, date} from unstructured report text.

    On a parse failure (malformed/non-JSON model output), returns the schema
    with all fields empty/None plus `_raw_output` and `_parse_error: True` so
    callers (the orchestrating agent, in Stage 2) can detect and handle it
    rather than silently getting a well-formed-looking but wrong record.
    """
    model, tokenizer = _load()
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": f"Text:\n{text}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        generated = model.generate(
            **inputs, max_new_tokens=200, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = generated[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)

    parsed = _parse_model_json(raw)
    if parsed is None:
        return {
            "species": [], "location": None, "threat_type": None, "date": None,
            "_raw_output": raw, "_parse_error": True,
        }
    return {
        "species": parsed.get("species", []),
        "location": parsed.get("location"),
        "threat_type": parsed.get("threat_type"),
        "date": parsed.get("date"),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Extract a structured threat record from report text.")
    ap.add_argument("text", nargs="?", help="Report text; reads stdin if omitted")
    args = ap.parse_args()
    input_text = args.text or sys.stdin.read()
    print(json.dumps(extract_threat_report(input_text), indent=2, ensure_ascii=False))
