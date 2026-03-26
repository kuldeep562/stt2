"""
benchmark_routes.py
────────────────────
FastAPI router that exposes benchmark data via REST.

GET /benchmarks/models        — list all models with benchmark runs
GET /benchmarks/runs          — run history (model filter + limit)
GET /benchmarks/runs/detail   — full record including input_text and output_json
GET /benchmarks/summary       — aggregated stats per model
"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from benchmark_logger import load_all_records, list_models

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])


@router.get("/models")
async def get_models():
    """List all models that have benchmark runs."""
    return {"models": list_models()}


@router.get("/runs")
async def get_runs(model: str | None = None, limit: int = 200):
    records = load_all_records(model_filter=model)
    if not records and model:
        # Try colon replacement: qwen2.5_coder_7b → qwen2.5-coder:7b
        records = load_all_records(model_filter=model.replace("_", ":"))
    if not records and model:
        # Try slash+colon: alibayram_medgemma_latest → alibayram/medgemma:latest
        parts = model.split("_")
        if len(parts) >= 3:
            candidate = parts[0] + "/" + "_".join(parts[1:-1]) + ":" + parts[-1]
            records = load_all_records(model_filter=candidate)
    records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
    slim = []
    for r in records[:limit]:
        slim.append({k: v for k, v in r.items() if k not in ("input_text", "output_json")})
    return {"runs": slim, "total": len(records)}


@router.get("/runs/detail")
async def get_run_detail(run_id: str):
    """Return full record including input_text and output_json."""
    records = load_all_records()
    for r in records:
        if r.get("run_id") == run_id:
            return r
    return JSONResponse(status_code=404, content={"error": "run not found"})


@router.get("/summary")
async def get_summary():
    """Aggregated statistics per model."""
    records = load_all_records()
    from collections import defaultdict
    buckets: dict[str, list] = defaultdict(list)
    for r in records:
        key = r.get("model", "unknown").replace(":", "_")
        buckets[key].append(r)

    summary = {}
    for model, runs in buckets.items():
        def avg(key: str) -> float:
            vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
            return round(sum(vals) / len(vals), 2) if vals else 0.0

        summary[model] = {
            "total_runs":         len(runs),
            "avg_latency_sec":    avg("latency_sec"),
            "avg_quality_score":  avg("quality_score"),
            "avg_tokens_per_sec": avg("tokens_per_sec"),
            "avg_prompt_tokens":  avg("prompt_tokens"),
            "avg_eval_tokens":    avg("eval_tokens"),
            "avg_total_tokens":   avg("total_tokens"),
            "model_context_size": runs[0].get("model_context_size", 0),
        }
    return {"summary": summary}
