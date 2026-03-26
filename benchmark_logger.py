"""
benchmark_logger.py
───────────────────
Captures per-run metrics for every LLM extraction call and persists them
to  benchmarks/<MODEL>/YYYY-MM-DD.jsonl  so you can compare models over time.

CHANGES FROM PREVIOUS VERSION
──────────────────────────────
BENCH-01  Import uses `from app import EXTRACTION_SCHEMA` — resolves at runtime
          so the correct EXTRACTION_SCHEMA from app.py is always used.

BENCH-02  Quality scorer completely rewritten with real field-level checks:
          - past_medical_history contamination detection (hospitalization/family leak)
          - current_symptoms empty when chief_complaints non-empty
          - investigations not split (compound test names)
          - medication compliance inconsistency
          - brief_medical_history length guard (>1 sentence = penalty)
          - diagnosis_assessment empty when past_medical_history populated
          Each check has a defined penalty so scores now reflect real accuracy.

BENCH-03  quality_details dict added to saved record — shows exactly which
          checks passed/failed per run so you can review without re-running.
"""

import json
import logging
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import settings

logger = logging.getLogger("benchmark")

BENCHMARK_ROOT = settings.benchmark_root

REQUIRED_FIELDS = [
    "chief_complaints",
    "history_of_present_illness",
    "brief_medical_history",
    "diagnosis_assessment",
]

ARRAY_FIELDS = [
    "chief_complaints", "current_symptoms", "past_medical_history",
    "medication_usage_and_compliance", "hospitalization_and_surgical_history",
    "physical_examination", "investigations", "diagnosis_assessment",
    "allergies_and_hypersensitivities", "lifestyle_and_social_activity",
    "family_history", "doctor_advice_and_plan", "referral_and_redflags",
]

# ── Hospitalization trigger words that must NOT appear in past_medical_history
_HOSP_TRIGGERS = re.compile(
    r"\b(underwent|admitted|hospitalized|surgery|operation|angioplasty|appendectomy|"
    r"dilation and curettage|coronary|procedure)\b",
    re.I,
)

# ── Family relation words that must NOT appear in past_medical_history
_FAMILY_TRIGGERS = re.compile(
    r"\b(mother|father|brother|sister|son|daughter|uncle|aunt|grandfather|grandmother|"
    r"maternal|paternal|sibling|parent|spouse|husband|wife)\b",
    re.I,
)

# ── Compound test pattern: "X and Y" where both sides look like test names
_COMPOUND_TEST = re.compile(
    r"\b\w[\w\s\-]+\s+and\s+\w[\w\s\-]+\b",
    re.I,
)

# ── Placeholder strings that should never appear
_PLACEHOLDERS = re.compile(
    r"\b(not (mentioned|stated|documented|available)|unknown|n/?a|none stated)\b",
    re.I,
)


# ── Context-window cache ──────────────────────────────────────────────────────

_context_cache: dict[str, int] = {}


def get_model_context_size(model: str) -> int:
    if model in _context_cache:
        return _context_cache[model]

    try:
        import urllib.request, json as _json
        req = urllib.request.urlopen(
            "http://localhost:11434/api/show",
            data=_json.dumps({"name": model}).encode(),
            timeout=5,
        )
        data = _json.loads(req.read())
        ctx = (
            data.get("model_info", {}).get("llama.context_length")
            or data.get("parameters", {}).get("num_ctx")
            or 0
        )
        if ctx:
            _context_cache[model] = int(ctx)
            return int(ctx)
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["ollama", "show", model, "--modelfile"],
            timeout=10, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="ignore",
        )
        m = re.search(r"num_ctx\s+(\d+)", out)
        if m:
            _context_cache[model] = int(m.group(1))
            return int(m.group(1))
    except Exception:
        pass

    defaults = {
        "llama3.2": 128_000, "llama3.1": 128_000, "llama3": 8_192,
        "mistral": 32_768, "gemma2": 8_192, "gemma": 8_192,
        "phi3": 128_000, "phi4": 128_000,
        "qwen2.5": 128_000, "qwen2": 128_000, "qwen": 32_768,
        "deepseek": 128_000, "codellama": 16_384,
        "mixtral": 32_768, "neural-chat": 8_192,
        "starling": 8_192, "vicuna": 4_096,
    }
    for k, v in defaults.items():
        if k in model.lower():
            _context_cache[model] = v
            return v

    _context_cache[model] = 0
    return 0


# ── Quality scoring ───────────────────────────────────────────────────────────

def _evaluate_quality(output: dict, input_text: str) -> tuple[dict, int]:
    """
    Real field-level quality checks. Each check has a defined penalty.
    Returns (details_dict, score_0_to_100).

    CHECK                                          PENALTY
    ─────────────────────────────────────────────────────
    Required field empty                           -15 each
    brief_medical_history too short (<20 chars)    -10
    brief_medical_history too long (>2 sentences)  -5
    current_symptoms empty when complaints exist   -15
    past_medical_history has hosp/surgery items    -10
    past_medical_history has family items          -10
    investigations has compound (unsplit) tests    -5 each
    diagnosis_assessment empty when PMH populated  -10
    medication compliance inconsistency            -5
    placeholder contamination                      -5 each
    missing schema keys                            -3 each
    allergy info in medications                    -5
    """
    details: dict[str, Any] = {}
    score = 100

    # ── 1. Required fields populated ─────────────────────────────────────────
    empty_required = [f for f in REQUIRED_FIELDS if not output.get(f)]
    details["empty_required_fields"] = empty_required
    score -= len(empty_required) * 15

    # ── 2. brief_medical_history length ──────────────────────────────────────
    bmh = output.get("brief_medical_history", "")
    bmh_short = len(bmh) < 20
    # Count sentences by splitting on ". " or "." at end
    sentence_count = len(re.split(r'(?<=[.!?])\s+', bmh.strip()))
    bmh_too_long = sentence_count > 2
    details["brief_medical_history_ok"]       = not bmh_short
    details["brief_medical_history_one_sentence"] = not bmh_too_long
    details["brief_medical_history_sentences"] = sentence_count
    if bmh_short:
        score -= 10
    if bmh_too_long:
        score -= 5

    # ── 3. current_symptoms populated when complaints exist ──────────────────
    has_complaints  = bool(output.get("chief_complaints"))
    has_symptoms    = bool(output.get("current_symptoms"))
    symptoms_ok     = (not has_complaints) or has_symptoms
    details["current_symptoms_populated_when_complaints_exist"] = symptoms_ok
    if not symptoms_ok:
        score -= 15

    # ── 4. past_medical_history contamination ────────────────────────────────
    pmh = output.get("past_medical_history", [])
    pmh_hosp_contamination = [
        item for item in pmh if _HOSP_TRIGGERS.search(str(item))
    ]
    pmh_family_contamination = [
        item for item in pmh if _FAMILY_TRIGGERS.search(str(item))
    ]
    details["pmh_hospitalization_contamination"] = pmh_hosp_contamination
    details["pmh_family_contamination"]          = pmh_family_contamination
    if pmh_hosp_contamination:
        score -= 10
    if pmh_family_contamination:
        score -= 10

    # ── 5. Investigations: compound unsplit tests ─────────────────────────────
    # Flag items that contain " and " between two distinct test-like words
    # but are NOT "CBC with peripheral smear" style (which are single tests)
    investigations = output.get("investigations", [])
    unsplit_tests = []
    for item in investigations:
        item_str = str(item)
        # "with" is allowed (single test), "and" between names is not
        if re.search(r"\b\w[\w\s]+\s+and\s+\w[\w\s]+\b", item_str, re.I):
            unsplit_tests.append(item_str)
    details["unsplit_investigations"] = unsplit_tests
    score -= len(unsplit_tests) * 5

    # ── 6. diagnosis_assessment empty when past_medical_history populated ────
    pmh_populated   = bool(output.get("past_medical_history"))
    diag_populated  = bool(output.get("diagnosis_assessment"))
    diag_ok = (not pmh_populated) or diag_populated
    details["diagnosis_populated_when_pmh_exists"] = diag_ok
    if not diag_ok:
        score -= 10

    # ── 7. Medication compliance inconsistency ────────────────────────────────
    meds = output.get("medication_usage_and_compliance", [])
    compliant_count    = sum(1 for m in meds if "compliant" in str(m).lower()
                             and "non-compliant" not in str(m).lower())
    noncompliant_count = sum(1 for m in meds if "non-compliant" in str(m).lower())
    total_meds         = len(meds)
    # Flag if some but not all meds have compliance noted, when there are 2+ meds
    compliance_inconsistent = (
        total_meds >= 2
        and 0 < compliant_count < total_meds
        and noncompliant_count == 0
    )
    details["medication_compliance_inconsistent"] = compliance_inconsistent
    details["medication_compliance_detail"] = {
        "total": total_meds,
        "marked_compliant": compliant_count,
        "marked_noncompliant": noncompliant_count,
    }
    if compliance_inconsistent:
        score -= 5

    # ── 8. Placeholder contamination ─────────────────────────────────────────
    contaminated = []
    for f in ARRAY_FIELDS:
        for item in output.get(f, []):
            if _PLACEHOLDERS.search(str(item)):
                contaminated.append(f"{f}: {item!r}")
    details["placeholder_contamination"] = contaminated
    score -= min(20, len(contaminated) * 5)

    # ── 9. HPI populated when complaints exist ───────────────────────────────
    hpi_ok = bool(output.get("history_of_present_illness")) if has_complaints else True
    details["hpi_populated_when_complaints_exist"] = hpi_ok
    if not hpi_ok:
        score -= 10

    # ── 10. Missing schema keys ───────────────────────────────────────────────
    # BENCH-01 — fixed import to app1
    try:
        from app import EXTRACTION_SCHEMA
        expected_keys = set(EXTRACTION_SCHEMA["properties"].keys())
    except ImportError:
        expected_keys = set()
    missing_keys = expected_keys - set(output.keys())
    details["missing_schema_keys"] = sorted(missing_keys)
    score -= len(missing_keys) * 3

    # ── 11. Allergy in medications ────────────────────────────────────────────
    allergy_in_meds = any(
        re.search(r"\ballerg", str(item), re.I)
        for item in output.get("medication_usage_and_compliance", [])
    )
    details["allergy_in_medications"] = allergy_in_meds
    if allergy_in_meds:
        score -= 5

    score = max(0, min(100, score))
    return details, score


# ── Main entry point ──────────────────────────────────────────────────────────

def save_benchmark(
    *,
    model: str,
    run_id: str,
    input_text: str,
    output: dict,
    ollama_body: dict,
    latency_sec: float,
) -> dict:
    prompt_tokens = ollama_body.get("prompt_eval_count", 0)
    eval_tokens   = ollama_body.get("eval_count", 0)
    total_tokens  = prompt_tokens + eval_tokens
    tps           = round(eval_tokens / latency_sec, 2) if latency_sec > 0 else 0.0

    quality_details, quality_score = _evaluate_quality(output, input_text)
    clean_model = re.sub(r"[^\w\-.]", "_", model)

    record = {
        "model":               clean_model,
        "run_id":              run_id,
        "timestamp":           datetime.now(timezone.utc).isoformat(),
        "latency_sec":         round(latency_sec, 3),
        "tokens_per_sec":      tps,
        "prompt_tokens":       prompt_tokens,
        "eval_tokens":         eval_tokens,
        "total_tokens":        total_tokens,
        "model_context_size":  get_model_context_size(model),
        "quality_score":       quality_score,
        "quality_details":     quality_details,    # BENCH-03 — full detail per check
        "input_text":          input_text,
        "output_json":         output,
    }

    model_dir = BENCHMARK_ROOT / clean_model
    model_dir.mkdir(parents=True, exist_ok=True)
    day_file  = model_dir / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.jsonl"

    with day_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Build a compact issues string for the log line
    issues = []
    if quality_details.get("pmh_hospitalization_contamination"):
        issues.append("pmh_hosp_leak")
    if quality_details.get("pmh_family_contamination"):
        issues.append("pmh_family_leak")
    if not quality_details.get("current_symptoms_populated_when_complaints_exist", True):
        issues.append("symptoms_empty")
    if quality_details.get("unsplit_investigations"):
        issues.append(f"unsplit_tests({len(quality_details['unsplit_investigations'])})")
    if quality_details.get("medication_compliance_inconsistent"):
        issues.append("compliance_inconsistent")
    if not quality_details.get("diagnosis_populated_when_pmh_exists", True):
        issues.append("diagnosis_empty")
    issues_str = " | ".join(issues) if issues else "none"

    logger.info(
        "[benchmark] run=%s model=%s latency=%.1fs prompt_tok=%d eval_tok=%d "
        "total_tok=%d ctx=%d quality=%d/100 issues=%s",
        run_id, model, latency_sec,
        prompt_tokens, eval_tokens, total_tokens,
        record["model_context_size"], quality_score, issues_str,
    )
    return record


# ── Reader helpers ────────────────────────────────────────────────────────────

def load_all_records(model_filter: str | None = None) -> list[dict]:
    records: list[dict] = []
    if not BENCHMARK_ROOT.exists():
        return records
    for jsonl in sorted(BENCHMARK_ROOT.rglob("*.jsonl")):
        with jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if model_filter and r.get("model") != model_filter:
                        continue
                    records.append(r)
                except Exception:
                    pass
    return records


def list_models() -> list[str]:
    if not BENCHMARK_ROOT.exists():
        return []
    return sorted({d.name for d in BENCHMARK_ROOT.iterdir() if d.is_dir()})