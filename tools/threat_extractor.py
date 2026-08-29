"""Fine-tuned threat-report extractor: turns unstructured SPNL/CABS/news text into
`extract_threat_report(text) -> {species, location, threat_type, date}`.

LoRA adapter on `Qwen2.5-0.5B-Instruct`, run via HuggingFace `transformers` + `peft`
on CPU (not Unsloth/QLoRA — those need CUDA, unavailable here). See
`notebooks/04_extractor_finetune.ipynb` for the fine-tune and baseline comparison.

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

# must match notebooks/04_extractor_finetune.ipynb's training schema exactly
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
    # fp32: bf16 is ~150x slower on this CPU (benchmarked), and matches training dtype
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

    On parse failure, returns empty fields plus `_raw_output` and `_parse_error: True`
    so callers can detect it instead of silently getting a wrong record.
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
