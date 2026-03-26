"""
app.py — Clinical Consultation Extraction Backend (Production v2)
=================================================================

KEY IMPROVEMENTS OVER v1
─────────────────────────
WHISPER-01  Multi-worker Whisper pool (WORKER_COUNT env var).
            Each worker runs in a separate process, load-balanced
            round-robin for /upload and least-loaded for /transcribe WS.

WHISPER-02  Micro-batch streaming: drains up to WORKER_MAX_BATCH_JOBS per
            WORKER_MAX_BATCH_WAIT seconds — coalesces audio chunks per
            client before transcribing, cutting RTT by 30-50%.

WHISPER-03  VAD-gated WS chunks: segments shorter than MIN_CHUNK_SEC are
            dropped before queueing — reduces spurious transcription calls.

WHISPER-04  Configurable beam sizes: STREAM_BEAM=1 (fastest) for live WS,
            FILE_BEAM=5 (quality) for uploads.

WHISPER-05  compute_type=int8_float16 on CUDA by default — halves VRAM
            usage vs float16, nearly same accuracy.

PIPELINE-01 Retraining data pipeline: every /upload call that receives
            a correction (POST /feedback) persists:
              { audio_path, raw_transcript, corrected_transcript,
                whisper_model, latency, quality_score, timestamp }
            to retraining_data/YYYY-MM-DD.jsonl.
            A quality score (0-100) is computed from edit-distance so
            you can filter low-quality pairs later.

PIPELINE-02 POST /retrain triggers fine-tuning via whisper-finetuning
            (if installed) or logs a TODO manifest for offline training.

PIPELINE-03 POST /feedback accepts { upload_id, corrected_text,
            field_corrections } to capture both STT and LLM corrections.
"""

from __future__ import annotations

import os
import sys
import re
import gc
import json
import time
import uuid
import asyncio
import logging
import subprocess
import multiprocessing as mp
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

# Windows event-loop fix
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import aiohttp
import numpy as np
import soundfile as sf
import torch
import webrtcvad
import collections
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI, Form, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from config import settings
from disease_service import router as disease_router
from benchmark_logger import save_benchmark
from benchmark_routes import router as benchmark_router

# =============================================================================
# 0) LOGGING
# =============================================================================

def _configure_logging() -> None:
    log_level = getattr(logging, settings.log_level, logging.INFO)
    if settings.log_format == "json":
        try:
            from pythonjsonlogger import jsonlogger
            handler = logging.StreamHandler()
            handler.setFormatter(
                jsonlogger.JsonFormatter(
                    "%(asctime)s %(levelname)s %(name)s %(filename)s %(message)s"
                )
            )
            logging.root.setLevel(log_level)
            logging.root.handlers = [handler]
            return
        except ImportError:
            pass
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(filename)s: %(message)s",
    )

_configure_logging()
logger = logging.getLogger("app")

_perf_logger = logging.getLogger("performance")
_perf_logger.setLevel(logging.INFO)
_perf_handler = RotatingFileHandler(
    "performance_metrics.jsonl", maxBytes=50 * 1024 * 1024, backupCount=5
)
_perf_handler.setFormatter(logging.Formatter("%(message)s"))
_perf_logger.addHandler(_perf_handler)

# =============================================================================
# 1) KNOBS  (all overridable via env vars)
# =============================================================================

# Whisper
WORKER_COUNT          = int(os.getenv("WORKER_COUNT",          "2"))
MODEL_NAME            = os.getenv("MODEL_NAME",                "small.en")
GPU_ID                = int(os.getenv("GPU_ID",                "0"))
WORKER_MAX_BATCH_JOBS = int(os.getenv("WORKER_MAX_BATCH_JOBS", "16"))
WORKER_MAX_BATCH_WAIT = float(os.getenv("WORKER_MAX_BATCH_WAIT", "0.02"))
MIN_CHUNK_SEC         = float(os.getenv("MIN_CHUNK_SEC",        "0.50"))
STREAM_BEAM           = int(os.getenv("STREAM_BEAM",           "1"))
FILE_BEAM             = int(os.getenv("FILE_BEAM",             "5"))
VAD_MODE              = int(os.getenv("VAD_MODE",              "2"))
MAX_WS_PER_WORKER     = int(os.getenv("MAX_WS_PER_WORKER",     "8"))
MAX_TOTAL_WS          = WORKER_COUNT * MAX_WS_PER_WORKER

# LLM
MODEL           = settings.ollama_model
OLLAMA_API_URL  = settings.ollama_api_url
MAX_QUEUE_SIZE  = settings.max_queue_size
PING_INTERVAL   = settings.ping_interval_sec
LLM_TIMEOUT_SEC = settings.llm_timeout_sec
MAX_RETRIES     = settings.llm_max_retries

# Runtime state
_llm_semaphore:     asyncio.Semaphore | None = None
_queue_lock:        asyncio.Lock | None = None  # created in lifespan (needs event loop)
_active_requests:   int = 0
_queue_length:      int = 0
_active_provider:   str = settings.llm_provider

# ── SSE / dashboard session tracking ─────────────────────────────────────────
# Aggregated stats across all active /stream_plain_text sessions.
# Populated by track_session_start / track_session_end helpers.
_session_stats: dict[str, dict] = {}      # client_id → stats dict
_total_segments:  int = 0
_total_words:     int = 0
_total_audio_secs: float = 0.0
_active_ws_ever:  int = 0                # peak concurrent WS clients
_peak_ws:         int = 0

# Worker pool
whisper_pool:         list[object] = []
worker_client_counts: list[int]    = []
_worker_pump_tasks:   list[asyncio.Task] = []
active_ws_clients:    set[str]     = set()
client_out_queues:    dict[str, asyncio.Queue] = {}
client_worker_map:    dict[str, int] = {}
_gpu_lock:            asyncio.Lock | None = None
_rr_upload: int = 0

# Retraining paths
RETRAIN_DIR  = Path(os.getenv("RETRAIN_DIR",  "retraining_data"))
FEEDBACK_DIR = Path(os.getenv("FEEDBACK_DIR", "feedback_data"))
RETRAIN_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

_upload_registry: dict[str, dict] = {}
_UPLOAD_REGISTRY_TTL_SEC = 3600  # entries expire after 1 hour

def _cleanup_upload_registry() -> None:
    """Remove expired entries from the upload registry to prevent memory growth."""
    global _upload_registry
    now = time.time()
    expired = [k for k, v in _upload_registry.items() if now - v.get("_added_at", 0) > _UPLOAD_REGISTRY_TTL_SEC]
    for k in expired:
        _upload_registry.pop(k, None)
    if expired:
        logger.debug("Cleaned up %d expired upload registry entries", len(expired))

# ── Session tracking helpers (used by SSE + /sessions/ endpoint) ───────────────

def _track_ws_start(client_id: str) -> None:
    """Create a session entry — idempotent so calling twice is safe."""
    global _session_stats, _active_ws_ever, _peak_ws
    if client_id in _session_stats:
        return  # already registered
    now = time.time()
    _session_stats[client_id] = {
        "client_id":          client_id,
        "status":             "connected",
        "session_sec":        0,
        "segments":           0,
        "words":              0,
        "dropped_chunks":     0,
        "min_latency":       9999,
        "max_latency":       0.0,
        "avg_latency":       0.0,
        "latency_history":   [],
        "transcripts":       [],
        "vad_hits":          0,
        "avg_amplitude":      0.0,
        "start_time":         now,
        "last_seen":          now,
        "wpm":                0,
        "worker":             0,
    }
    _active_ws_ever += 1
    _peak_ws = max(_peak_ws, len(_session_stats))


def _track_ws_end(client_id: str) -> None:
    """Mark session as disconnected instead of removing it so the
    dashboard continues showing it with a stale indicator."""
    global _session_stats
    if client_id in _session_stats:
        _session_stats[client_id]["status"] = "disconnected"
        _session_stats[client_id]["last_seen"] = time.time()


def _track_segment(client_id: str, latency: float, text: str, worker: int, field_name: str = "") -> None:
    global _session_stats, _total_segments, _total_words
    now = time.time()
    if client_id not in _session_stats:
        return
    s = _session_stats[client_id]
    s["last_seen"] = now
    s["session_sec"] = round(now - s["start_time"])
    s["segments"]   = s.get("segments", 0) + 1
    word_count = len(text.split())
    s["words"]  = s.get("words", 0) + word_count
    _total_segments += 1
    _total_words += word_count

    lat = float(latency)
    s["min_latency"] = min(s.get("min_latency", 9999), lat)
    s["max_latency"] = max(s.get("max_latency", 0.0), lat)
    s["latency_history"] = (s.get("latency_history") or [])[-59:] + [round(lat, 3)]
    n = s["segments"]
    s["avg_latency"] = round(
        (s.get("avg_latency", 0.0) * (n - 1) + lat) / n, 3
    )
    elapsed = max(1, s["session_sec"])
    s["wpm"] = round(s["words"] / elapsed * 60)
    s["worker"] = worker
    ts = datetime.now().strftime("%H:%M:%S")
    s["transcripts"] = (s.get("transcripts") or [])[-19:] + [
        {"time": ts, "field": field_name, "text": text[:120], "latency": round(lat, 3)}
    ]


def _track_dropped(client_id: str) -> None:
    if client_id in _session_stats:
        _session_stats[client_id]["dropped_chunks"] = (
            _session_stats[client_id].get("dropped_chunks", 0) + 1
        )

# =============================================================================
# 2) HELPERS
# =============================================================================

def get_nvidia_usage() -> dict | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            timeout=2,
        )
        parts = out.decode().strip().split(", ")
        if len(parts) < 5:
            return None
        gpu, mem_used, mem_total, temp, power = parts[:5]
        return {
            "gpu_util_%":       int(gpu),
            "memory_used_MB":   int(mem_used),
            "memory_total_MB":  int(mem_total),
            "temp_c":           int(temp) if temp.isdigit() else None,
            "power_w":          float(power) if power.replace(".", "").isdigit() else None,
        }
    except Exception:
        return None


def _levenshtein(a: str, b: str) -> int:
    a, b = a[:400], b[:400]
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, n + 1):
            dp[j] = min(
                dp[j] + 1, dp[j - 1] + 1,
                prev[j - 1] + (0 if a[i - 1] == b[j - 1] else 1)
            )
    return dp[n]


def _transcription_quality(raw: str, corrected: str) -> int:
    if not raw and not corrected:
        return 100
    if not raw or not corrected:
        return 0
    dist    = _levenshtein(raw.lower().strip(), corrected.lower().strip())
    max_len = max(len(raw), len(corrected))
    return max(0, round(100 * (1 - dist / max_len)))


def _pick_worker_rr_upload():
    global _rr_upload
    if not whisper_pool:
        return None
    for _ in range(len(whisper_pool)):
        m = whisper_pool[_rr_upload % len(whisper_pool)]
        _rr_upload += 1
        if m.is_active():
            return m
    return None


def _pick_worker_ws():
    best_idx, best_load = None, None
    for i, m in enumerate(whisper_pool):
        if not m.is_active():
            continue
        load = worker_client_counts[i]
        if load >= MAX_WS_PER_WORKER:
            continue
        if best_load is None or load < best_load:
            best_load, best_idx = load, i
    if best_idx is None:
        return None, None
    return whisper_pool[best_idx], best_idx


# =============================================================================
# 3) WHISPER WORKER PROCESS
# =============================================================================

def persistent_whisper_worker(task_queue, stream_result_queue, gpu_id: int = 0):
    from faster_whisper import WhisperModel
    from queue import Empty as QueueEmpty

    device       = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = os.getenv(
        "COMPUTE_TYPE",
        "int8_float16" if device == "cuda" else "int8"
    )
    model = None

    if device == "cuda":
        try:
            torch.cuda.set_device(gpu_id)
        except Exception:
            pass

    def load_model():
        nonlocal model
        if model is not None:
            return
        t0 = time.perf_counter()
        try:
            model = WhisperModel(
                MODEL_NAME,
                device=device,
                device_index=gpu_id if device == "cuda" else 0,
                compute_type=compute_type,
                cpu_threads=int(os.getenv("WHISPER_CPU_THREADS", "4")),
                num_workers=1,
                local_files_only=False,
            )
            logger.info(
                "Worker[%d] loaded '%s' on %s in %.2fs",
                gpu_id, MODEL_NAME, device, time.perf_counter() - t0,
            )
        except Exception as e:
            logger.error("Worker[%d] failed to load model: %s", gpu_id, e)

    def unload_model():
        nonlocal model
        if model is None:
            return
        del model
        model = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    load_model()

    while True:
        task_type, data, reply_conn = task_queue.get()

        if task_type == "shutdown":
            unload_model()
            break

        if model is None:
            if reply_conn:
                try:
                    reply_conn.send(("", 0.0))
                    reply_conn.close()
                except Exception:
                    pass
            continue

        # File transcription (high priority, no batching)
        if task_type == "transcribe_file":
            t0 = time.perf_counter()
            try:
                audio = data if data.dtype == np.float32 else data.astype(np.float32)
                segs, _ = model.transcribe(
                    audio,
                    beam_size=FILE_BEAM,
                    vad_filter=True,
                    task="transcribe",
                    language="en",
                    condition_on_previous_text=False,
                    temperature=0,
                )
                text    = " ".join(s.text.strip() for s in segs if s.text.strip())
                latency = time.perf_counter() - t0
                reply_conn.send((text, latency))
            except Exception as e:
                logger.error("Worker[%d] transcribe_file error: %s", gpu_id, e)
                try:
                    reply_conn.send(("", 0.0))
                except Exception:
                    pass
            finally:
                try:
                    reply_conn.close()
                except Exception:
                    pass
            continue

        # Stream micro-batching
        batch = [(task_type, data, reply_conn)]
        deadline = time.perf_counter() + WORKER_MAX_BATCH_WAIT

        while len(batch) < WORKER_MAX_BATCH_JOBS and time.perf_counter() < deadline:
            try:
                batch.append(task_queue.get_nowait())
            except QueueEmpty:
                break

        client_chunks: dict[str, list] = {}
        for ttype, tdata, _ in batch:
            if ttype != "stream" or not isinstance(tdata, dict):
                continue
            cid   = tdata.get("client_id")
            audio = tdata.get("audio")
            if not cid or audio is None:
                continue
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            client_chunks.setdefault(cid, []).append(audio)

        for cid, chunks in client_chunks.items():
            t0 = time.perf_counter()
            try:
                audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
                segs, _ = model.transcribe(
                    audio,
                    beam_size=STREAM_BEAM,
                    vad_filter=True,
                    task="transcribe",
                    language="en",
                    condition_on_previous_text=False,
                    temperature=0,
                )
                text    = " ".join(s.text.strip() for s in segs if s.text.strip())
                latency = time.perf_counter() - t0
                stream_result_queue.put({"client_id": cid, "text": text, "latency": latency})
            except Exception as e:
                logger.error(
                    "Worker[%d] stream error (client=%s): %s", gpu_id, cid, e
                )


# =============================================================================
# 4) WHISPER STATE MANAGER
# =============================================================================

class WhisperStateManager:
    def __init__(self, loop: asyncio.AbstractEventLoop, gpu_id: int = 0):
        self.ctx    = mp.get_context("spawn")
        self.loop   = loop
        self.gpu_id = gpu_id
        self.process = None
        self.task_queue          = None
        self.stream_result_queue = None

    def is_active(self) -> bool:
        return self.process is not None and self.process.is_alive()

    def start(self) -> None:
        if self.is_active():
            return
        self.task_queue          = self.ctx.Queue()
        self.stream_result_queue = self.ctx.Queue()
        self.process = self.ctx.Process(
            target=persistent_whisper_worker,
            args=(self.task_queue, self.stream_result_queue, self.gpu_id),
            daemon=True,
        )
        self.process.start()
        logger.info("WhisperWorker[%d] PID=%d started", self.gpu_id, self.process.pid)

    def shutdown(self) -> None:
        if not self.is_active():
            return
        try:
            self.task_queue.put(("shutdown", None, None))
            self.process.join(10)
        finally:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(5)


# =============================================================================
# 5) WORKER RESULT PUMP
# =============================================================================

async def _pump_worker_results(idx: int, mgr: WhisperStateManager) -> None:
    loop = asyncio.get_running_loop()
    while True:
        try:
            item = await loop.run_in_executor(None, mgr.stream_result_queue.get)
            if not isinstance(item, dict):
                continue
            cid     = item.get("client_id", "")
            text    = item.get("text", "")
            latency = item.get("latency", 0.0)

            q = client_out_queues.get(cid)
            if q is None:
                continue
            try:
                q.put_nowait(text)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                except Exception:
                    pass
                try:
                    q.put_nowait(text)
                except Exception:
                    pass

            gpu = get_nvidia_usage()
            _perf_logger.info(json.dumps({
                "ts":          datetime.now(timezone.utc).isoformat(),
                "worker":      idx,
                "client":      cid,
                "latency_sec": round(latency, 3),
                "gpu_util":    gpu["gpu_util_%"]     if gpu else None,
                "vram_mb":     gpu["memory_used_MB"] if gpu else None,
                "active_ws":   len(active_ws_clients),
            }))

        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("WorkerPump[%d] error: %s", idx, e)
            await asyncio.sleep(0.2)


# =============================================================================
# 6) LLM HELPERS
# =============================================================================

_ARTIFACT_PATTERNS = [
    re.compile(r"\bEmergency use of\s+[A-Z]\d+[\w.]*", re.I),
    re.compile(r"\b[A-Z]\d{2}\.?\d*\b"),
    re.compile(r"\b\d{6,}\b"),
]

def sanitize_consultation_text(text: str) -> str:
    original = text
    for pat in _ARTIFACT_PATTERNS:
        text = pat.sub("", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if text != original:
        logger.warning("Sanitized consultation text (ICD artifacts removed)")
    return text


EXTRACTION_PROMPT = """You are a strict clinical documentation AI. Your ONLY job is to extract information that is EXPLICITLY written in the consultation text. You are NOT a doctor. You do NOT interpret, assume, infer, or complete missing information.

ABSOLUTE ANTI-HALLUCINATION RULES:
RULE 1: Every item you output MUST have a direct, word-for-word source in the text.
RULE 2: Returning [] or "" for a field is the RIGHT answer when the text does not mention it. NEVER add placeholders.
RULE 3: Do NOT use medical knowledge to infer diagnoses, symptoms, or medications.
RULE 4: Copy values as close to the original text as possible. Do NOT rephrase.
RULE 5: Each field has strict boundaries. Data from one field MUST NOT appear in another.

FIELD RULES:
chief_complaints: ALL symptoms presenting AT THIS VISIT with duration. If none -> []
history_of_present_illness: One paragraph on current complaints onset/timeline. Populate if complaints exist.
current_symptoms: Each symptom with descriptor. MUST be non-empty if chief_complaints non-empty.
past_medical_history: Pre-existing diagnoses ONLY. NEVER include hospitalizations or family history.
medication_usage_and_compliance: Currently taken drugs with dose. Compliance tag only if explicitly stated.
hospitalization_and_surgical_history: Past admissions/surgeries with reason and procedure.
physical_examination: Vitals and examination findings recorded by doctor ONLY.
investigations: Tests ordered or results reported. SPLIT compound test names joined by "and".
diagnosis_assessment: Conditions explicitly stated as diagnoses. Include past conditions.
allergies_and_hypersensitivities: Allergies with allergen and reaction. "No known allergies" -> []
lifestyle_and_social_activity: Exercise, diet, smoking, alcohol ONLY if exact words appear.
family_history: Family members with explicitly stated diseases.
gynecological_history: Menstrual/obstetric details ONLY if explicitly stated. If not -> ""
doctor_advice_and_plan: ALL instructions the doctor explicitly gave.
referral_and_redflags: Referrals as "Referral -> Specialty (reason)". Red flags only if text labels them urgent.
brief_medical_history: EXACTLY ONE sentence: age, sex, key diagnoses, complaints. ALWAYS populate.

Output ONLY valid JSON. No markdown, no explanation, no extra text."""

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "chief_complaints":                     {"type": "array",  "items": {"type": "string"}},
        "history_of_present_illness":           {"type": "string"},
        "current_symptoms":                     {"type": "array",  "items": {"type": "string"}},
        "past_medical_history":                 {"type": "array",  "items": {"type": "string"}},
        "medication_usage_and_compliance":      {"type": "array",  "items": {"type": "string"}},
        "hospitalization_and_surgical_history": {"type": "array",  "items": {"type": "string"}},
        "physical_examination":                 {"type": "array",  "items": {"type": "string"}},
        "investigations":                       {"type": "array",  "items": {"type": "string"}},
        "diagnosis_assessment":                 {"type": "array",  "items": {"type": "string"}},
        "allergies_and_hypersensitivities":     {"type": "array",  "items": {"type": "string"}},
        "lifestyle_and_social_activity":        {"type": "array",  "items": {"type": "string"}},
        "family_history":                       {"type": "array",  "items": {"type": "string"}},
        "gynecological_history":                {"type": "string"},
        "doctor_advice_and_plan":               {"type": "array",  "items": {"type": "string"}},
        "referral_and_redflags":                {"type": "array",  "items": {"type": "string"}},
        "brief_medical_history":                {"type": "string"},
    },
    "required": [
        "chief_complaints", "history_of_present_illness", "current_symptoms",
        "past_medical_history", "medication_usage_and_compliance",
        "hospitalization_and_surgical_history", "physical_examination",
        "investigations", "diagnosis_assessment", "allergies_and_hypersensitivities",
        "lifestyle_and_social_activity", "family_history", "gynecological_history",
        "doctor_advice_and_plan", "referral_and_redflags", "brief_medical_history",
    ],
}

_DEFAULTS: dict = {
    "brief_medical_history":      "",
    "history_of_present_illness": "",
    "gynecological_history":      "",
}

def _fix_braces(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r",\s*([}\]])", r"\1", raw)
    raw = raw.rstrip(",")
    raw += "}" * max(0, raw.count("{") - raw.count("}"))
    raw += "]" * max(0, raw.count("[") - raw.count("]"))
    return raw

def _safe_parse(raw: str) -> dict:
    raw = re.sub(r"^```[a-z]*\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw).strip()
    for attempt in (raw, _fix_braces(raw)):
        try:
            return json.loads(attempt)
        except Exception:
            pass
    s, e = raw.find("{"), raw.rfind("}") + 1
    if s != -1 and e > s:
        try:
            return json.loads(raw[s:e])
        except Exception:
            pass
    logger.error("JSON parse failed. RAW (first 2000):\n%s", raw[:2000])
    return {}


_HOSP_WORDS   = re.compile(
    r"^(hospitalized|admitted|underwent|coronary|appendectomy|angioplasty|"
    r"dilation|curettage|surgery|operation|procedure)\b", re.I,
)
_FAMILY_WORDS = re.compile(
    r"\b(mother|father|brother|sister|son|daughter|uncle|aunt|"
    r"maternal|paternal|grandfather|grandmother|grandparent|sibling|parent)\b", re.I,
)
_VITAL_PAT = re.compile(
    r"\b(bp|blood pressure|heart rate|spo2|temperature|mmhg|bpm|"
    r"rbs|random blood sugar|weight|height|respiratory rate)\b", re.I,
)

def _split_investigations(items: list) -> list:
    def clean(s: str) -> str:
        return re.sub(
            r"\s*(,?\s*(also\s+)?(ordered|requested|were ordered)\.?)$",
            "", s.strip(), flags=re.I,
        ).strip()

    expanded: list[str] = []
    for item in items:
        if "," in item:
            expanded.extend(clean(p) for p in item.split(",") if clean(p))
        else:
            expanded.append(item.strip())

    out: list[str] = []
    for item in expanded:
        if _VITAL_PAT.search(item):
            continue
        if " and " in item.lower() and " with " not in item.lower():
            for part in re.split(r"\s+and\s+", item, flags=re.I):
                c = clean(part)
                if c and not _VITAL_PAT.search(c):
                    out.append(c)
        else:
            c = clean(item)
            if c:
                out.append(c)
    return out

def _normalize_hosp_str(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\s*[--]+\s*(underwent|admitted|for \d).*$", "", s)
    s = re.sub(r"\s*(underwent|admitted for).*$", "", s)
    return re.sub(r"\s+", " ", s).strip()

def _postprocess_result(result: dict) -> dict:
    # 1+2. Clean past_medical_history
    pmh  = result.get("past_medical_history", [])
    hosp = list(result.get("hospitalization_and_surgical_history", []))
    existing_hosp_keys = {_normalize_hosp_str(h) for h in hosp}
    clean_pmh = []
    for item in pmh:
        if _HOSP_WORDS.search(item):
            norm = _normalize_hosp_str(item)
            if norm not in existing_hosp_keys:
                hosp.append(item)
                existing_hosp_keys.add(norm)
        elif _FAMILY_WORDS.search(item):
            pass
        else:
            clean_pmh.append(item)
    result["past_medical_history"] = clean_pmh

    hosp_by_key: dict[str, str] = {}
    for entry in hosp:
        key = _normalize_hosp_str(entry)
        if key not in hosp_by_key or len(entry) > len(hosp_by_key[key]):
            hosp_by_key[key] = entry
    result["hospitalization_and_surgical_history"] = list(hosp_by_key.values())

    allg = [a for a in result.get("allergies_and_hypersensitivities", [])
            if not re.search(r"^\s*no\b.*\ballerg", str(a), re.I)]
    split_allg: list[str] = []
    for a in allg:
        a = str(a)
        sep = " - " if " - " in a else (None if " - " not in a else " - ")
        if " - " in a:
            sep = " - "
        if sep and " and " in a.split(sep)[0].lower():
            allergen, reaction = a.split(sep, 1)
            for part in re.split(r"\s+and\s+", allergen, flags=re.I):
                split_allg.append(f"{part.strip()}{sep}{reaction}")
        elif " and " in a.lower() and sep is None:
            split_allg.extend(p.strip() for p in re.split(r"\s+and\s+", a, flags=re.I) if p.strip())
        else:
            split_allg.append(a)
    result["allergies_and_hypersensitivities"] = split_allg

    meds = result.get("medication_usage_and_compliance", [])
    compliant_count    = sum(1 for m in meds if re.search(r"compliant\b", str(m), re.I) and "non-compliant" not in str(m).lower())
    noncompliant_count = sum(1 for m in meds if "non-compliant" in str(m).lower())
    if compliant_count > 0 and noncompliant_count == 0:
        result["medication_usage_and_compliance"] = [
            re.sub(r"\s*[-]+\s*compliant\b", "", str(m), flags=re.I).strip() for m in meds
        ]

    refs = [
        r for r in result.get("referral_and_redflags", [])
        if not re.search(r"no referral mentioned", str(r), re.I)
        and not re.search(r"reason if given", str(r), re.I)
    ]
    _REF_TO    = re.compile(r"^\s*(?:urgent\s+)?referral\s+(?:to|for)\s+(.+)$", re.I)
    _REF_ARROW = re.compile(r"^\s*referral\s*->", re.I)
    normalized: list[str] = []
    for r in refs:
        r = str(r).strip()
        if _REF_ARROW.match(r):
            normalized.append(r)
        elif m2 := _REF_TO.match(r):
            sp = m2.group(1).strip()
            normalized.append(f"Referral -> {sp[0].upper()}{sp[1:]}")
        else:
            normalized.append(r)
    result["referral_and_redflags"] = normalized

    result["hospitalization_and_surgical_history"] = [
        h for h in result["hospitalization_and_surgical_history"]
        if not re.search(r"^\s*no\s+(prior|previous|known)?\s*(hospitalization|admission|surgery)", str(h), re.I)
    ]
    result["family_history"] = [
        f for f in result.get("family_history", [])
        if not re.search(r"^\s*no\s+(known\s+)?(family|familial)", str(f), re.I)
        and not re.search(r"patient\s+has\b", str(f), re.I)
    ]
    result["investigations"] = _split_investigations(result.get("investigations", []))
    result["physical_examination"] = [
        e for e in result.get("physical_examination", [])
        if not re.search(r"\ballerg", str(e), re.I)
        and not re.search(r"^\s*no\b", str(e), re.I)
        and not re.search(r"\bordered\b|\brequested\b", str(e), re.I)
    ]
    result["lifestyle_and_social_activity"] = [
        l for l in result.get("lifestyle_and_social_activity", [])
        if not re.search(r"\ballerg", str(l), re.I)
        and not re.search(r"^\s*no\s+known\b", str(l), re.I)
    ]

    _GYNAEC_EMPTY = re.compile(
        r"^\s*(\[\s*\]|\[\s*empty\s*\]|n/?a|null|none|not mentioned|not applicable"
        r"|not stated|no gynaecological|no gynecological)\s*$", re.I,
    )
    g = result.get("gynecological_history", "")
    if isinstance(g, str) and _GYNAEC_EMPTY.match(g):
        result["gynecological_history"] = ""
    elif isinstance(g, list):
        result["gynecological_history"] = " ".join(g).strip()

    _ADV_PREFIX = re.compile(
        r"^\s*(advised?\s+to\s+|advised?\s+|recommended?\s+to\s+|recommended?\s+"
        r"|instructed?\s+to\s+|plan\s*:\s*|planned\s+to\s+)"
        r"(?=[A-Z])", re.I,
    )
    cleaned_advice = []
    for item in result.get("doctor_advice_and_plan", []):
        stripped = _ADV_PREFIX.sub("", item).strip()
        if stripped:
            stripped = stripped[0].upper() + stripped[1:]
        cleaned_advice.append(stripped or item)
    result["doctor_advice_and_plan"] = cleaned_advice

    diag = result.get("diagnosis_assessment", [])
    diag_lower = {d.lower() for d in diag}
    for pmh_item in result.get("past_medical_history", []):
        condition = re.split(r"\s*[-]+", pmh_item)[0].strip()
        if condition and not any(condition.lower() in dl or dl in condition.lower() for dl in diag_lower):
            diag.append(condition)
            diag_lower.add(condition.lower())
    result["diagnosis_assessment"] = diag

    bmh = result.get("brief_medical_history", "").strip()
    if bmh:
        sentences = re.split(r'(?<=[.!?])\s+', bmh)
        if len(sentences) > 1:
            result["brief_medical_history"] = sentences[0].strip()

    return result


# =============================================================================
# 7) LLM EXTRACTION
# =============================================================================

async def extract_consultation(
    session: aiohttp.ClientSession,
    context: str,
    cancelled: asyncio.Event,
    run_id: str = "",
) -> dict:
    session_sep = f"[SESSION:{run_id or str(uuid.uuid4())[:8]}]"
    prompt = (
        f"{EXTRACTION_PROMPT}\n\n"
        f"{session_sep}\n"
        f"CONSULTATION TEXT:\n{context}\n\n"
        f"Extract all fields now."
    )
    payload = {
        "model":      MODEL,
        "prompt":     prompt,
        "format":     EXTRACTION_SCHEMA,
        "stream":     True,
        "keep_alive": "10m",
        "options": {
            "temperature":    0,
            "top_p":          0.9,
            "repeat_penalty": 1.1,
            "num_predict":    settings.llm_num_predict,
            "num_ctx":        settings.llm_num_ctx,
        },
    }

    for attempt in range(1, MAX_RETRIES + 1):
        if cancelled.is_set():
            return {}
        t0 = time.monotonic()
        try:
            post_coro   = session.post(OLLAMA_API_URL, json=payload, timeout=aiohttp.ClientTimeout(total=LLM_TIMEOUT_SEC))
            llm_task    = asyncio.create_task(post_coro)
            cancel_task = asyncio.create_task(cancelled.wait())
            done, _     = await asyncio.wait([llm_task, cancel_task], return_when=asyncio.FIRST_COMPLETED)
            if cancel_task in done:
                llm_task.cancel()
                return {}
            cancel_task.cancel()

            async with llm_task.result() as resp:
                if resp.status != 200:
                    logger.error("Ollama HTTP %s attempt %d", resp.status, attempt)
                    continue
                full_response, body = "", {}
                async for line in resp.content:
                    if cancelled.is_set():
                        return {}
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        full_response += chunk.get("response", "")
                        if chunk.get("done"):
                            body = chunk
                    except Exception:
                        continue

            latency = time.monotonic() - t0
            raw = full_response.strip()
            if not raw:
                logger.error("LLM empty response attempt %d", attempt)
                continue

            logger.info("LLM done %.1fs (attempt %d)", latency, attempt)
            result = _safe_parse(raw)
            if not result:
                continue

            result = _postprocess_result(result)

            try:
                save_benchmark(
                    model=MODEL, run_id=run_id or str(uuid.uuid4())[:8],
                    input_text=context, output=result,
                    ollama_body=body, latency_sec=latency,
                )
            except Exception as be:
                logger.warning("Benchmark save failed: %s", be)

            return result

        except asyncio.TimeoutError:
            logger.error("LLM timeout attempt %d", attempt)
        except asyncio.CancelledError:
            return {}
        except Exception as e:
            logger.error("LLM error attempt %d: %s", attempt, e)

        if attempt < MAX_RETRIES:
            await asyncio.sleep(2)

    return {}


async def extract_consultation_openai(
    session: aiohttp.ClientSession,
    context: str,
    cancelled: asyncio.Event,
    run_id: str = "",
) -> dict:
    if not settings.openai_configured:
        logger.error("OpenAI provider selected but OPENAI_API_KEY not set")
        return {}

    endpoint = f"{settings.openai_base_url.rstrip('/')}/chat/completions"
    headers  = {"Authorization": f"Bearer {settings.openai_api_key}", "Content-Type": "application/json"}
    user_msg = (
        f"{EXTRACTION_PROMPT}\n\n"
        f"[SESSION:{run_id or str(uuid.uuid4())[:8]}]\n"
        f"CONSULTATION TEXT:\n{context}\n\nExtract all fields now."
    )
    payload = {
        "model":    settings.openai_model,
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": 0,
        "stream":      True,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "clinical_extraction", "schema": EXTRACTION_SCHEMA, "strict": False},
        },
    }

    for attempt in range(1, MAX_RETRIES + 1):
        if cancelled.is_set():
            return {}
        t0 = time.monotonic()
        try:
            post_coro   = session.post(endpoint, json=payload, headers=headers, timeout=aiohttp.ClientTimeout(total=LLM_TIMEOUT_SEC))
            llm_task    = asyncio.create_task(post_coro)
            cancel_task = asyncio.create_task(cancelled.wait())
            done, _     = await asyncio.wait([llm_task, cancel_task], return_when=asyncio.FIRST_COMPLETED)
            if cancel_task in done:
                llm_task.cancel()
                return {}
            cancel_task.cancel()

            async with llm_task.result() as resp:
                if resp.status == 422 and "json_schema" in str(payload.get("response_format", {})):
                    payload["response_format"] = {"type": "json_object"}
                    continue
                if resp.status != 200:
                    logger.error("OpenAI HTTP %s attempt %d", resp.status, attempt)
                    continue
                full_response, prompt_tokens, eval_tokens = "", 0, 0
                async for raw_line in resp.content:
                    if cancelled.is_set():
                        return {}
                    text = raw_line.strip().decode("utf-8", errors="ignore")
                    if not text or text == "data: [DONE]" or text == "[DONE]":
                        continue
                    if text.startswith("data: "):
                        text = text[6:]
                    try:
                        chunk = json.loads(text)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        full_response += delta.get("content", "")
                        usage = chunk.get("usage") or {}
                        if usage:
                            prompt_tokens = usage.get("prompt_tokens", 0)
                            eval_tokens   = usage.get("completion_tokens", 0)
                    except Exception:
                        continue

            latency = time.monotonic() - t0
            raw = full_response.strip()
            if not raw:
                continue

            result = _safe_parse(raw)
            if not result:
                continue

            result = _postprocess_result(result)
            try:
                save_benchmark(
                    model=f"openai/{settings.openai_model}",
                    run_id=run_id or str(uuid.uuid4())[:8],
                    input_text=context, output=result,
                    ollama_body={"prompt_eval_count": prompt_tokens, "eval_count": eval_tokens},
                    latency_sec=latency,
                )
            except Exception as be:
                logger.warning("Benchmark save failed: %s", be)

            return result

        except asyncio.TimeoutError:
            logger.error("OpenAI timeout attempt %d", attempt)
        except asyncio.CancelledError:
            return {}
        except Exception as e:
            logger.error("OpenAI error attempt %d: %s", attempt, e)

        if attempt < MAX_RETRIES:
            await asyncio.sleep(2)

    return {}


def _pick_extractor(session, context, cancelled, run_id):
    if _active_provider == "openai":
        return extract_consultation_openai(session, context, cancelled, run_id)
    return extract_consultation(session, context, cancelled, run_id)


# =============================================================================
# 8) WS EXTRACTION HANDLER
# =============================================================================

async def stream_extraction_to_ws(
    ws: WebSocket,
    session: aiohttp.ClientSession,
    context: str,
    cancelled: asyncio.Event,
    client_id: str = "",
    worker_idx: int = 0,
) -> None:
    global _active_requests, _queue_length
    rid = str(uuid.uuid4())[:8]

    # Atomically check capacity and claim a queue slot to prevent race conditions.
    async with _queue_lock:
        if _queue_length >= MAX_QUEUE_SIZE:
            try:
                await ws.send_json({"error": "Server at capacity. Try again later.", "done": True})
            except Exception:
                pass
            return
        _queue_length += 1
        ahead = _queue_length - 1

    if ahead > 0:
        try:
            await ws.send_json({
                "queued": True, "position": ahead,
                "message": f"{ahead} request(s) ahead. Please wait...",
            })
        except Exception:
            async with _queue_lock:
                _queue_length -= 1
            return

    async def keepalive():
        while not cancelled.is_set():
            await asyncio.sleep(PING_INTERVAL)
            if cancelled.is_set():
                break
            try:
                await ws.send_json({"ping": True})
            except Exception:
                cancelled.set()
                break

    ping_task = asyncio.create_task(keepalive())
    # If the task is cancelled (WS disconnect) before acquiring the semaphore,
    # release the queue slot so it doesn't leak.
    def _release_queue_slot():
        async def _decrement():
            async with _queue_lock:
                _queue_length = max(0, _queue_length - 1)
        asyncio.create_task(_decrement())
    cancelled.callback(_release_queue_slot)
    field_start = time.perf_counter()

    try:
        async with _llm_semaphore:
            # Atomically decrement queue length inside the lock so concurrent WS
            # connections can't race past MAX_QUEUE_SIZE.
            async with _queue_lock:
                _queue_length = max(0, _queue_length - 1)
            if cancelled.is_set():
                return
            _active_requests += 1
            try:
                await ws.send_json({"queued": False, "processing": True})
            except Exception:
                _active_requests -= 1
                return

            # Session is already registered by stream_plain_text WS handler before
            # this task was created. Just broadcast the snapshot so the dashboard
            # immediately sees the new active user.
            if client_id:
                await _broadcast_sse("snapshot", _build_snapshot())

            result = await _pick_extractor(session, context, cancelled, rid)
            _active_requests -= 1

        ping_task.cancel()

        if not result:
            try:
                await ws.send_json({"error": "LLM extraction failed", "done": True})
            except Exception:
                pass
            return

        if cancelled.is_set():
            return

        fields = list(EXTRACTION_SCHEMA["properties"])
        total_field_time = max(0.001, time.perf_counter() - field_start)
        per_field_latency = total_field_time / len(fields)

        for field in fields:
            if cancelled.is_set():
                break
            value = result.get(field, _DEFAULTS.get(field, []))
            try:
                await ws.send_json({"field": field, "data": value})
            except Exception:
                break

            # Track each field as a "segment" for dashboard live stats
            if client_id:
                _track_segment(client_id, per_field_latency, str(value), worker_idx, field)
                _total_audio_secs += per_field_latency

            await asyncio.sleep(0.005)

        # Final broadcast so dashboard gets all final stats before session closes
        if client_id:
            await _broadcast_sse("snapshot", _build_snapshot())

        try:
            await ws.send_json({"done": True})
        except Exception:
            pass

    except Exception as e:
        logger.error("[%s] Handler error: %s", rid, e)
    finally:
        ping_task.cancel()
        try:
            await ping_task
        except asyncio.CancelledError:
            pass


# =============================================================================
# 9) FASTAPI LIFESPAN
# =============================================================================

whisper_manager = None
OLLAMA_PROCESS: subprocess.Popen | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global whisper_pool, worker_client_counts, _worker_pump_tasks
    global _llm_semaphore, _gpu_lock, _queue_lock, whisper_manager, OLLAMA_PROCESS

    loop      = asyncio.get_running_loop()
    _gpu_lock = asyncio.Lock()
    global _queue_lock
    _queue_lock = asyncio.Lock()

    # Whisper worker pool
    whisper_pool = [WhisperStateManager(loop, gpu_id=GPU_ID) for _ in range(WORKER_COUNT)]
    for mgr in whisper_pool:
        mgr.start()
    whisper_manager = whisper_pool[0]
    worker_client_counts = [0] * len(whisper_pool)
    _worker_pump_tasks = [
        asyncio.create_task(_pump_worker_results(i, m))
        for i, m in enumerate(whisper_pool)
    ]
    logger.info(
        "Whisper pool: %d workers | model=%s | STREAM_BEAM=%d | FILE_BEAM=%d | "
        "BATCH=%dx%.2fs | MIN_CHUNK=%.2fs | MAX_WS=%d",
        WORKER_COUNT, MODEL_NAME, STREAM_BEAM, FILE_BEAM,
        WORKER_MAX_BATCH_JOBS, WORKER_MAX_BATCH_WAIT, MIN_CHUNK_SEC, MAX_TOTAL_WS,
    )

    # ── Production auth warning ─────────────────────────────────────────────────
    if not settings.auth_enabled:
        logger.warning(
            "API_KEY is not set — authentication is DISABLED. "
            "All endpoints are open. Set API_KEY in .env for production."
        )

    # LLM semaphore
    ollama_parallel = settings.ollama_num_parallel
    _llm_semaphore  = asyncio.Semaphore(ollama_parallel)
    logger.info("LLM concurrency slots: %d", ollama_parallel)

    # Ollama reachability
    ollama_ok = False
    for ping in range(10):
        try:
            async with aiohttp.ClientSession() as s:
                r = await s.get("http://localhost:11434", timeout=aiohttp.ClientTimeout(total=3))
                if r.status < 500:
                    ollama_ok = True
                    break
        except Exception:
            pass
        logger.info("Ollama not ready (attempt %d/10)...", ping + 1)
        await asyncio.sleep(3)

    if not ollama_ok:
        logger.info("Starting Ollama process...")
        OLLAMA_PROCESS = subprocess.Popen(["ollama", "serve"])
        await asyncio.sleep(8)

    # ── ICD XML validation ─────────────────────────────────────────────────────
    icd_path = Path(settings.icd_xml_path)
    if not icd_path.exists():
        logger.critical(
            "ICD XML file not found at '%s'. "
            "Set ICD_XML_PATH in .env or download the file. "
            "Disease autocomplete will be non-functional.",
            icd_path,
        )
    else:
        # Verify it loaded non-empty (disease_service loads it at import time)
        from disease_service import ICD_DISEASES
        if not ICD_DISEASES:
            logger.warning("ICD diseases list is empty — check XML format at '%s'", icd_path)

    app.state.http = aiohttp.ClientSession(
        headers={"Connection": "keep-alive"},
        connector=aiohttp.TCPConnector(limit=200, keepalive_timeout=120),
    )

    # Model warmup
    warmup_ok = False
    _WARMUP_TIMEOUT = int(os.environ.get("WARMUP_TIMEOUT_SEC", "360"))
    for wa in range(3):
        try:
            logger.info("Warming up model '%s' (attempt %d/3)...", MODEL, wa + 1)
            r = await app.state.http.post(
                OLLAMA_API_URL,
                json={"model": MODEL, "prompt": "[SESSION:warmup] Reply with one word: ready",
                      "stream": False, "options": {"num_predict": 10, "num_ctx": 512}},
                timeout=aiohttp.ClientTimeout(total=_WARMUP_TIMEOUT),
            )
            if r.status == 200:
                warmup_ok = True
                logger.info("Warmup complete.")
                break
        except Exception as e:
            logger.warning("Warmup attempt %d failed: %s", wa + 1, e)
        if wa < 2:
            await asyncio.sleep(5)

    if not warmup_ok:
        logger.warning("Warmup failed. Run: ollama pull %s", MODEL)

    logger.info("App ready.")
    yield

    logger.info("Shutting down...")
    for t in _worker_pump_tasks:
        t.cancel()
    await asyncio.gather(*_worker_pump_tasks, return_exceptions=True)
    for mgr in whisper_pool:
        mgr.shutdown()
    await app.state.http.close()
    if OLLAMA_PROCESS:
        OLLAMA_PROCESS.terminate()
        OLLAMA_PROCESS.wait()
    logger.info("Shutdown complete.")


# =============================================================================
# 10) FASTAPI APP
# =============================================================================

app = FastAPI(lifespan=lifespan, title="Clinical STT + Extraction API v2")

# ── Rate limiter ─────────────────────────────────────────────────────────────────
# Use X-Forwarded-For when available so rate limiting works correctly behind a reverse proxy.
def _real_ip(request: Request) -> str:
    return request.headers.get("X-Forwarded-For", "").split(",")[0].strip() \
        or request.headers.get("X-Real-IP", "").strip() \
        or get_remote_address(request)

limiter = Limiter(key_func=_real_ip, default_limits=["60/minute"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.include_router(disease_router)
app.include_router(benchmark_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_AUTH_EXEMPT = {
    "/health", "/docs", "/openapi.json", "/redoc",
    "/debug", "/events/", "/sessions/", "/model-stats/",
    "/benchmark-dashboard", "/plain_page", "/ui",
}

@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    if not settings.auth_enabled or request.url.path in _AUTH_EXEMPT:
        return await call_next(request)
    if request.headers.get(settings.api_key_header, "") != settings.api_key:
        return JSONResponse(status_code=401, content={"error": "Unauthorised — invalid or missing API key"})
    return await call_next(request)


# =============================================================================
# 11) WHISPER ENDPOINTS
# =============================================================================

@app.post("/upload/", include_in_schema=False)
@limiter.limit("30/minute")
async def upload_audio(request: Request):
    """
    Upload audio file for transcription.
    Returns { upload_id, filename, transcription, latency_sec }.
    Save upload_id and POST to /feedback to submit corrections for retraining.
    Uses Starlette request.form() to avoid Pydantic File(...) schema crash.
    """
    form = await request.form()
    file = form.get("file")
    if not file:
        return JSONResponse(status_code=400, content={"error": "No file field in form data"})

    async with _gpu_lock:
        mgr = _pick_worker_rr_upload()
        if not mgr or not mgr.is_active():
            return JSONResponse(status_code=503, content={"error": "Transcription service unavailable"})

        loop        = asyncio.get_running_loop()
        audio_bytes = await file.read()
        arr, _      = sf.read(BytesIO(audio_bytes))
        audio_np    = arr.astype(np.float32)

        parent_conn, child_conn = mgr.ctx.Pipe(duplex=False)
        mgr.task_queue.put(("transcribe_file", audio_np, child_conn))

        result = await loop.run_in_executor(None, parent_conn.recv)
        parent_conn.close()

    if isinstance(result, tuple):
        text, latency = result
    else:
        text, latency = str(result), 0.0

    upload_id = str(uuid.uuid4())
    filename  = getattr(file, "filename", "unknown")
    _cleanup_upload_registry()  # prevent unbounded growth
    _upload_registry[upload_id] = {
        "filename":      filename,
        "transcription": text,
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "latency_sec":   round(latency, 3),
        "model":         MODEL_NAME,
        "_added_at":     time.time(),  # used for TTL eviction
    }

    return {
        "upload_id":     upload_id,
        "filename":      filename,
        "transcription": text,
        "latency_sec":   round(latency, 3),
    }


@app.post("/transcribe", include_in_schema=False)
@limiter.limit("30/minute")
async def transcribe_audio_post(request: Request):
    """
    POST endpoint for browser microphone recording (MediaRecorder → webm/wav blob).
    Returns { text, transcript, latency_sec } — matches what consultation.html expects.
    Uses Starlette request.form() to avoid Pydantic File(...) schema crash.

    Accepts audio/webm or audio/wav (preferred — soundfile reads it natively).
    """
    form = await request.form()
    file      = form.get("file")
    mime_type = form.get("mime_type", "")  # optional hint from the browser
    if not file:
        return JSONResponse(status_code=400, content={"error": "No file field in form data"})

    async with _gpu_lock:
        mgr = _pick_worker_rr_upload()
        if not mgr or not mgr.is_active():
            return JSONResponse(status_code=503, content={"error": "Transcription service unavailable"})

        loop        = asyncio.get_running_loop()
        audio_bytes = await file.read()

        # Detect format from browser hint, filename extension, or raw bytes header.
        audio_np: np.ndarray
        if mime_type == "audio/wav" or (isinstance(getattr(file, "filename", ""), str) and file.filename.endswith(".wav")):
            arr, _ = sf.read(BytesIO(audio_bytes))
            audio_np = arr.astype(np.float32)
        elif audio_bytes[:4] == b"RIFF":
            # WAV header detected from raw bytes
            arr, _ = sf.read(BytesIO(audio_bytes))
            audio_np = arr.astype(np.float32)
        else:
            # Treat as webm / ogg — convert via pydub (which uses ffmpeg)
            try:
                from pydub import AudioSegment
            except ImportError:
                return JSONResponse(
                    status_code=422,
                    content={
                        "error": (
                            "pydub is not installed. Run: pip install pydub>=0.25.0\n"
                            "Then restart the server. "
                            "Tip: on macOS also run: brew install ffmpeg"
                        )
                    },
                )

            try:
                audio_seg = AudioSegment.from_file(BytesIO(audio_bytes))
                audio_seg = audio_seg.set_frame_rate(16000).set_channels(1)
                audio_np = np.array(audio_seg.get_array_of_samples(), dtype=np.float32) / 32768.0
            except Exception as exc:
                return JSONResponse(
                    status_code=422,
                    content={
                        "error": (
                            f"Audio decode failed: {exc}. "
                            "Ensure ffmpeg is installed: brew install ffmpeg (macOS) or apt install ffmpeg (Linux)"
                        )
                    },
                )

        parent_conn, child_conn = mgr.ctx.Pipe(duplex=False)
        mgr.task_queue.put(("transcribe_file", audio_np, child_conn))

        result = await loop.run_in_executor(None, parent_conn.recv)
        parent_conn.close()

    if isinstance(result, tuple):
        text, latency = result
    else:
        text, latency = str(result), 0.0

    return {
        "text":        text,
        "transcript":  text,
        "latency_sec": round(latency, 3),
    }


@app.post("/feedback")
@limiter.limit("30/minute")
async def submit_feedback(request: Request):
    """
    PIPELINE-01/03 — Submit corrections for a prior /upload/ call.

    Body (JSON):
    {
      "upload_id":         "<from /upload/ response>",
      "corrected_text":    "<human-corrected transcription>",  // optional
      "field_corrections": { "field_name": <corrected_value> } // optional LLM fixes
    }

    STT pairs  -> retraining_data/YYYY-MM-DD.jsonl
    LLM fixes  -> feedback_data/YYYY-MM-DD.jsonl
    """
    data      = await request.json()
    upload_id = data.get("upload_id", "")
    meta      = _upload_registry.get(upload_id)

    if not meta:
        return JSONResponse(status_code=404, content={"error": f"Unknown upload_id: {upload_id}"})

    corrected   = (data.get("corrected_text") or "").strip()
    field_fixes = data.get("field_corrections") or {}
    today       = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if corrected:
        quality    = _transcription_quality(meta["transcription"], corrected)
        stt_record = {
            "upload_id":      upload_id,
            "timestamp":      datetime.now(timezone.utc).isoformat(),
            "filename":       meta["filename"],
            "whisper_model":  meta["model"],
            "raw_transcript": meta["transcription"],
            "corrected_text": corrected,
            "quality_score":  quality,
            "latency_sec":    meta["latency_sec"],
        }
        stt_path = RETRAIN_DIR / f"{today}.jsonl"
        with stt_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(stt_record, ensure_ascii=False) + "\n")
        logger.info("STT feedback saved: upload=%s quality=%d", upload_id, quality)

    if field_fixes:
        llm_record = {
            "upload_id":         upload_id,
            "timestamp":         datetime.now(timezone.utc).isoformat(),
            "raw_transcription": meta["transcription"],
            "field_corrections": field_fixes,
            "llm_model":         MODEL,
        }
        fb_path = FEEDBACK_DIR / f"{today}.jsonl"
        with fb_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(llm_record, ensure_ascii=False) + "\n")
        logger.info("LLM feedback saved: upload=%s fields=%s", upload_id, list(field_fixes.keys()))

    return {"status": "ok", "upload_id": upload_id}


@app.post("/retrain")
async def trigger_retrain(request: Request):
    """
    PIPELINE-02 — Trigger fine-tuning from accumulated feedback.

    Body (JSON, all optional):
    {
      "min_quality": 70,    // only use pairs with quality_score >= this
      "min_samples": 50,    // refuse if fewer samples than this
      "dry_run":     true   // save manifest but do not train (default true)
    }

    Set dry_run=false and install whisper-finetuning + set TRAIN_SCRIPT env var
    to enable actual training.
    """
    try:
        data = await request.json()
    except Exception:
        data = {}

    min_quality = int(data.get("min_quality", 70))
    min_samples = int(data.get("min_samples", 50))
    dry_run     = bool(data.get("dry_run", True))

    pairs: list[dict] = []
    for jsonl in sorted(RETRAIN_DIR.rglob("*.jsonl")):
        if "manifest" in jsonl.name:
            continue
        with jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("quality_score", 0) >= min_quality:
                        pairs.append(rec)
                except Exception:
                    pass

    if len(pairs) < min_samples:
        return JSONResponse(status_code=400, content={
            "error": f"Not enough training samples: {len(pairs)} < {min_samples}",
            "tip":   "Collect more /feedback submissions before retraining.",
        })

    job_id   = str(uuid.uuid4())[:8]
    manifest = RETRAIN_DIR / f"manifest_{job_id}.json"
    with manifest.open("w", encoding="utf-8") as fh:
        json.dump({
            "job_id":       job_id,
            "timestamp":    datetime.now(timezone.utc).isoformat(),
            "sample_count": len(pairs),
            "min_quality":  min_quality,
            "dry_run":      dry_run,
            "pairs":        pairs,
        }, fh, ensure_ascii=False, indent=2)

    logger.info("Retrain job %s: %d samples dry_run=%s", job_id, len(pairs), dry_run)

    if not dry_run:
        script = os.getenv("TRAIN_SCRIPT", "train_whisper.py")
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, script,
                "--manifest", str(manifest),
                "--model",    MODEL_NAME,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            logger.info("Retrain PID=%d started", proc.pid)
        except FileNotFoundError:
            logger.warning("TRAIN_SCRIPT '%s' not found. Manifest saved for offline use.", script)

    return {
        "job_id":        job_id,
        "sample_count":  len(pairs),
        "manifest_path": str(manifest),
        "dry_run":       dry_run,
        "status":        "manifest_saved" if dry_run else "training_started",
    }


@app.get("/retrain/stats")
async def retrain_stats():
    """Statistics about accumulated STT feedback data."""
    total, by_quality, by_day = 0, {}, {}
    for jsonl in sorted(RETRAIN_DIR.rglob("*.jsonl")):
        if "manifest" in jsonl.name:
            continue
        with jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    total += 1
                    q = rec.get("quality_score", 0)
                    bucket = f"{(q // 10) * 10}-{(q // 10) * 10 + 9}"
                    by_quality[bucket] = by_quality.get(bucket, 0) + 1
                    day = rec.get("timestamp", "")[:10]
                    by_day[day] = by_day.get(day, 0) + 1
                except Exception:
                    pass
    return {"total_stt_pairs": total, "by_quality_bucket": by_quality, "by_day": by_day}


@app.websocket("/transcribe/")
async def transcribe_audio(websocket: WebSocket):
    """WebSocket streaming transcription with VAD, micro-batching, and worker pool."""
    await websocket.accept()
    client_id = f"{websocket.client.host}:{websocket.client.port}"

    if len(active_ws_clients) >= MAX_TOTAL_WS:
        await websocket.send_text(f"Server busy: max {MAX_TOTAL_WS} connections.")
        await websocket.close()
        return

    mgr, idx = _pick_worker_ws()
    if mgr is None:
        await websocket.send_text("Server busy: no worker slot.")
        await websocket.close()
        return

    active_ws_clients.add(client_id)
    worker_client_counts[idx] += 1
    client_worker_map[client_id] = idx
    out_q = asyncio.Queue(maxsize=10)
    client_out_queues[client_id] = out_q

    logger.info("[WS CONNECT] %s -> worker=%d | active=%d", client_id, idx, len(active_ws_clients))

    SAMPLE_RATE  = 16000
    FRAME_MS     = 30
    FRAME_BYTES  = int(SAMPLE_RATE * FRAME_MS / 1000) * 2
    min_samples  = int(MIN_CHUNK_SEC * SAMPLE_RATE)
    vad          = webrtcvad.Vad(VAD_MODE)
    ring_buf     = collections.deque(maxlen=int(300 * 1000 / FRAME_MS))  # 300 s of frames
    triggered    = False
    voiced_frames: list[bytes] = []
    audio_buffer = bytearray()

    async def _recv():
        return await websocket.receive_bytes()

    async def _send():
        msg = await out_q.get()
        await websocket.send_text(msg)

    try:
        while True:
            done, pending = await asyncio.wait(
                {asyncio.create_task(_recv()), asyncio.create_task(_send())},
                return_when=asyncio.FIRST_COMPLETED,
                timeout=0.2,
            )
            for p in pending:
                p.cancel()
            if not done:
                continue

            for task in done:
                if task.cancelled():
                    continue
                if exc := task.exception():
                    raise exc
                result = task.result()
                if isinstance(result, (bytes, bytearray)):
                    audio_buffer.extend(result)

            while len(audio_buffer) >= FRAME_BYTES:
                frame = bytes(audio_buffer[:FRAME_BYTES])
                del audio_buffer[:FRAME_BYTES]

                is_speech = vad.is_speech(frame, SAMPLE_RATE)

                if not triggered:
                    ring_buf.append((frame, is_speech))
                    if sum(1 for _, s in ring_buf if s) > 0.8 * ring_buf.maxlen:
                        triggered = True
                        voiced_frames.extend(f for f, _ in ring_buf)
                        ring_buf.clear()
                else:
                    voiced_frames.append(frame)
                    ring_buf.append((frame, is_speech))
                    if sum(1 for _, s in ring_buf if not s) > 0.8 * ring_buf.maxlen:
                        segment = b"".join(voiced_frames)
                        voiced_frames = []
                        ring_buf.clear()
                        triggered = False

                        audio_np = np.frombuffer(segment, dtype=np.int16).astype(np.float32) / 32768.0
                        if audio_np.shape[0] >= min_samples and np.max(np.abs(audio_np)) > 0.001:
                            mgr.task_queue.put(("stream", {"client_id": client_id, "audio": audio_np}, None))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error("WS /transcribe/ error (%s): %s", client_id, e)
    finally:
        active_ws_clients.discard(client_id)
        client_out_queues.pop(client_id, None)
        widx = client_worker_map.pop(client_id, None)
        if widx is not None and 0 <= widx < len(worker_client_counts):
            worker_client_counts[widx] = max(0, worker_client_counts[widx] - 1)
        logger.info("[WS DISCONNECT] %s | active=%d", client_id, len(active_ws_clients))


# =============================================================================
# 12) LLM EXTRACTION WEBSOCKET
# =============================================================================

@app.websocket("/stream_plain_text")
async def stream_plain_text(ws: WebSocket):
    await ws.accept()
    cancelled = asyncio.Event()
    client_id = f"ws-{uuid.uuid4().hex[:8]}"

    _track_ws_start(client_id)

    async def watch_disconnect():
        try:
            while True:
                await ws.receive_text()
        except Exception:
            cancelled.set()

    async def _watch_client():
        """Broadcast periodic heartbeats while the session is active."""
        while not cancelled.is_set():
            try:
                await asyncio.sleep(10)
                if not cancelled.is_set():
                    await _broadcast_sse("heartbeat", _build_snapshot())
            except asyncio.CancelledError:
                break
            except Exception:
                break

    try:
        data = await ws.receive_json()

        if data.get("ping"):
            await ws.send_json({"pong": True})
            return

        context = data.get("text", "").strip()
        if not context:
            await ws.send_json({"done": True})
            return

        if len(context) > settings.max_input_chars:
            await ws.send_json({"error": f"Text exceeds {settings.max_input_chars:,} char limit.", "done": True})
            return

        context = sanitize_consultation_text(context)
        if not context:
            await ws.send_json({"error": "Empty text after sanitization.", "done": True})
            return

        # Pick the least-loaded Whisper worker for dashboard tracking.
        # Note: LLM extraction itself doesn't route through Whisper workers;
        # this is only used to display which worker is "responsible" on the dashboard.
        _, assigned_worker = _pick_worker_ws() if whisper_pool else (None, 0)
        extract_task = asyncio.create_task(stream_extraction_to_ws(ws, app.state.http, context, cancelled, client_id=client_id, worker_idx=assigned_worker))
        watch_task   = asyncio.create_task(watch_disconnect())
        monitor_task = asyncio.create_task(_watch_client())
        await extract_task
        watch_task.cancel()
        monitor_task.cancel()

    except WebSocketDisconnect:
        cancelled.set()
    except Exception as e:
        cancelled.set()
        logger.error("WS /stream_plain_text error: %s", e)
    finally:
        cancelled.set()
        _track_ws_end(client_id)


# =============================================================================
# 12b) SSE + DASHBOARD ENDPOINTS
# =============================================================================

_sse_clients: set[asyncio.Queue] = set()
_sse_lock = asyncio.Lock()


@app.get("/events/")
async def sse_events(request: Request):
    """
    Server-Sent Events stream for the integrated dashboard.
    Broadcasts: snapshot (on connect), heartbeat (every 10s), field (per-item).
    """
    logger.info(f"[SSE] Client connected from {request.client.host if request.client else '?'}")

    async def event_generator():
        q: asyncio.Queue = asyncio.Queue(maxsize=50)
        async with _sse_lock:
            _sse_clients.add(q)

        logger.info(f"[SSE] Client added. Total clients: {len(_sse_clients)}")

        try:
            # Send initial snapshot immediately
            try:
                snap = _build_snapshot()
                logger.info(f"[SSE] Initial snapshot: {snap['users']}")
                yield _sse_pack("snapshot", snap)
            except Exception as e:
                logger.error(f"[SSE] Failed to build initial snapshot: {e}")

            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=25)
                    logger.debug(f"[SSE] Got queued message type={msg.get('type')}")
                    yield _sse_pack(msg["type"], msg.get("data"))
                except asyncio.TimeoutError:
                    try:
                        snap = _build_snapshot()
                        yield _sse_pack("heartbeat", snap)
                    except Exception as e:
                        logger.error(f"[SSE] Heartbeat snapshot failed: {e}")
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            logger.info("[SSE] Client disconnected (CancelledError)")
            pass
        except Exception as e:
            logger.error(f"[SSE] Stream error: {e}")
        finally:
            async with _sse_lock:
                _sse_clients.discard(q)
            logger.info(f"[SSE] Client removed. Remaining clients: {len(_sse_clients)}")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection":   "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _sse_pack(event_type: str, data: dict) -> bytes:
    payload = json.dumps({"type": event_type, "data": data})
    return f"data: {payload}\r\n\r\n".encode()


def _build_snapshot() -> dict:
    gpu = get_nvidia_usage()
    all_sessions = list(_session_stats.values())
    # Active = non-disconnected sessions (for latency stats & count)
    active_sessions = [s for s in all_sessions if s.get("status") != "disconnected"]

    # Latency buckets — only from active sessions
    all_lats = [s["avg_latency"] for s in active_sessions if 0 < s.get("avg_latency", 0) < 9999]
    all_lats_sorted = sorted(all_lats)
    n = len(all_lats_sorted)

    def pct(p: float) -> float | None:
        if not all_lats_sorted:
            return None
        idx = min(int(n * p), n - 1)
        return all_lats_sorted[idx]

    # Rolling WPM history (last 60 data-points) — call to tick the bucket
    wpm_hist = _get_wpm_history()
    lat_hist = all_lats_sorted[-60:] if all_lats_sorted else []

    return {
        "server": {
            "model":          MODEL,
            "device":         "cuda" if torch.cuda.is_available() else "cpu",
            "compute_type":   os.getenv("COMPUTE_TYPE", "int8_float16"),
            "stream_beam":    STREAM_BEAM,
            "file_beam":      FILE_BEAM,
            "min_chunk_sec":  MIN_CHUNK_SEC,
            "uptime_sec":     int(time.time() - _start_time),
        },
        "users": {
            "active": len(active_sessions),
            "peak":   _peak_ws,
        },
        "throughput": {
            "total_segments":    _total_segments,
            "total_words":       _total_words,
            "total_audio_secs":  _total_audio_secs,
            "wpm_history":       wpm_hist[-60:],
        },
        "latency": {
            "avg": pct(0.5),
            "p50": pct(0.50),
            "p75": pct(0.75),
            "p95": pct(0.95),
            "p99": pct(0.99),
            "history":           lat_hist,
        },
        # All sessions (active + recently disconnected) so dashboard shows them
        "sessions": all_sessions,
        "errors": {"total_disconnects": _disconnect_count},
        "worker_counts": _worker_load_counts(active_sessions),
        "gpu": {
            "gpu_util_pct":      gpu.get("gpu_util_%", 0)     if gpu else None,
            "memory_used_mb":    gpu.get("memory_used_MB", 0) if gpu else None,
            "memory_total_mb":   gpu.get("memory_total_MB", 0) if gpu else None,
            "temp_c":            None,
            "power_w":           None,
        } if gpu else None,
    }


_start_time = time.time()
_disconnect_count = 0
_wpm_history: list[float] = []
_wpm_bucket_time: float = 0
_wpm_bucket_words: int = 0


def _worker_load_counts(active_sessions: list) -> list[int]:
    """Return per-worker load counts. Each session maps to its worker index."""
    counts = [0] * WORKER_COUNT
    for s in active_sessions:
        w = s.get("worker", 0)
        if 0 <= w < WORKER_COUNT:
            counts[w] += 1
    return counts


def _get_wpm_history() -> list[float]:
    global _wpm_history, _wpm_bucket_time, _wpm_bucket_words
    now = time.time()
    if now - _wpm_bucket_time >= 10:
        elapsed = now - _wpm_bucket_time
        wpm = (_wpm_bucket_words / elapsed * 60) if elapsed > 0 else 0
        _wpm_history = _wpm_history[-59:] + [round(wpm, 1)]
        _wpm_bucket_time = now
        _wpm_bucket_words = 0
    return _wpm_history


async def _broadcast_sse(event_type: str, data: dict | None = None) -> None:
    msg = {"type": event_type, "data": data or {}}
    logger.info(f"[SSE broadcast] type={event_type} clients={len(_sse_clients)}")
    for q in list(_sse_clients):
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            pass


@app.get("/sessions/")
async def get_sessions():
    """JSON polling fallback for dashboard (used when SSE is unavailable)."""
    return _build_snapshot()


@app.get("/debug")
async def debug_cert():
    """Plaintext 200 — used by dashboard to verify TLS cert acceptance."""
    return Response(content="ok", media_type="text/plain")


@app.get("/model-stats/")
async def model_stats():
    """Returns current model + performance stats for dashboard benchmark tab."""
    session_list = list(_session_stats.values())
    all_lats = [s["avg_latency"] for s in session_list if s.get("avg_latency", 0) < 9999]
    all_lats_sorted = sorted(all_lats)
    n = len(all_lats_sorted)

    def pct(p: float) -> float | None:
        if not all_lats_sorted:
            return None
        idx = min(int(n * p), n - 1)
        return all_lats_sorted[idx]

    elapsed = max(1, time.time() - _start_time)
    total_words = _total_words or sum(s.get("words", 0) for s in session_list)

    return {
        "provider": _active_provider,  # top-level so dashboard reads d.provider directly
        "model": {"name": MODEL, "provider": _active_provider},
        "performance": {
            "avg_latency":        round(sum(all_lats) / len(all_lats), 3) if all_lats else None,
            "p95_latency":        pct(0.95),
            "realtime_factor":    None,
            "total_segments":     _total_segments,
            "avg_words_per_segment": (
                round(_total_words / _total_segments, 1) if _total_segments else 0
            ),
            "words_per_min":     round(total_words / elapsed * 60, 1),
            "total_audio_hours": round(_total_audio_secs / 3600, 4),
            "latency_trend":     all_lats_sorted[-60:],
        },
        "benchmark_results": {},
        "benchmark_running": False,
        "benchmark_progress": 0,
    }


@app.post("/benchmark/run")
async def run_benchmark():
    """
    Placeholder: triggers benchmark run.
    The actual STT benchmarking logic would iterate through configured models
    and record latency/accuracy. Returns accepted.
    """
    logger.info("Benchmark run requested (no-op in this config)")
    return JSONResponse({"status": "accepted", "message": "Benchmark queued"})


# =============================================================================
# 13) MANAGEMENT ENDPOINTS
# =============================================================================

@app.get("/health")
async def health():
    return {
        "status":        "ok",
        "llm_model":     MODEL,
        "whisper_model": MODEL_NAME,
        "workers_alive": sum(1 for m in whisper_pool if m.is_active()),
        "worker_count":  WORKER_COUNT,
    }


@app.get("/status")
async def status():
    active_model = f"openai/{settings.openai_model}" if _active_provider == "openai" else MODEL
    return {
        "active_requests": _active_requests,
        "queued":          _queue_length,
        "slots":           settings.ollama_num_parallel,
        "max_queue":       MAX_QUEUE_SIZE,
        "provider":        _active_provider,
        "model":           active_model,
        "timeout_sec":     LLM_TIMEOUT_SEC,
        "openai_ready":    settings.openai_configured,
        "whisper": {
            "workers":        WORKER_COUNT,
            "model":          MODEL_NAME,
            "max_ws":         MAX_TOTAL_WS,
            "active_ws":      len(active_ws_clients),
            "worker_loads":   worker_client_counts,
            "stream_beam":    STREAM_BEAM,
            "file_beam":      FILE_BEAM,
            "batch_jobs":     WORKER_MAX_BATCH_JOBS,
            "batch_wait_sec": WORKER_MAX_BATCH_WAIT,
            "min_chunk_sec":  MIN_CHUNK_SEC,
        },
    }


@app.get("/metrics")
async def get_metrics():
    gpu = get_nvidia_usage()
    return {
        "gpu": gpu,
        "llm": {
            "model":    MODEL,
            "provider": _active_provider,
            "active":   _active_requests,
            "queued":   _queue_length,
        },
        "whisper": {
            "model":     MODEL_NAME,
            "workers":   [
                {"idx": i, "alive": m.is_active(), "clients": worker_client_counts[i]}
                for i, m in enumerate(whisper_pool)
            ],
            "active_ws": len(active_ws_clients),
        },
    }


@app.post("/update-beam-size/")
async def update_beam_size(request: Request, new_beam_size: int = Form(...)):
    if settings.auth_enabled:
        if request.headers.get(settings.api_key_header, "") != settings.api_key:
            return JSONResponse(status_code=401, content={"error": "Unauthorised"})
    global FILE_BEAM
    FILE_BEAM = int(new_beam_size)
    return JSONResponse({"status": "ok", "file_beam": FILE_BEAM, "stream_beam": STREAM_BEAM})


@app.get("/provider")
async def get_provider():
    return {
        "provider":     _active_provider,
        "ollama_model": MODEL,
        "openai_model": settings.openai_model,
        "openai_ready": settings.openai_configured,
    }


@app.post("/provider")
async def set_provider(request: Request, body: dict):
    # Require auth when API_KEY is set
    if settings.auth_enabled:
        if request.headers.get(settings.api_key_header, "") != settings.api_key:
            return JSONResponse(status_code=401, content={"error": "Unauthorised"})
    global _active_provider, MODEL
    provider = body.get("provider", "").lower()
    if provider not in ("ollama", "openai"):
        return JSONResponse(status_code=400, content={"error": "provider must be 'ollama' or 'openai'"})
    if provider == "openai" and not settings.openai_configured:
        return JSONResponse(status_code=400, content={"error": "OPENAI_API_KEY not set"})
    _active_provider = provider
    if new_model := body.get("model", "").strip():
        if provider == "ollama":
            MODEL = new_model
        else:
            settings.openai_model = new_model
    return {"provider": _active_provider, "ollama_model": MODEL, "openai_model": settings.openai_model}


# =============================================================================
# 13b) REST EXTRACTION API  (UI-agnostic, for external integrations)
# =============================================================================

@app.post("/analyze", tags=["extraction"])
@limiter.limit("20/minute")
async def analyze_clinical_text(request: Request):
    """
    REST endpoint for structured clinical extraction.
    Accepts a free-text consultation note and returns structured medical fields.

    **Request body:**
    ```json
    {
      "text": "Patient presents with chest pain for 2 hours...",
      "model": "gemma3:4b",     // optional — overrides active model
      "provider": "ollama"       // optional — "ollama" or "openai"
    }
    ```

    **Response (200):**
    ```json
    {
      "status": "ok",
      "run_id": "abc123",
      "latency_sec": 3.42,
      "fields": {
        "chief_complaints": [...],
        "history_of_present_illness": "...",
        ...
      }
    }
    ```

    **Error (422/500):**  `{ "status": "error", "error": "..." }`
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Invalid JSON body"})

    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Field 'text' is required and cannot be empty"})
    if len(text) > settings.max_input_chars:
        return JSONResponse(
            status_code=422,
            content={"status": "error", "error": f"Text exceeds {settings.max_input_chars:,} character limit"}
        )

    # Optional per-request model/provider override
    override_provider = body.get("provider", "").lower()
    override_model    = (body.get("model") or "").strip()

    # Build a cancellable event (not cancellable externally, just for the call)
    cancelled = asyncio.Event()

    # Use existing aiohttp session
    session: aiohttp.ClientSession = app.state.http

    # Pick extractor (optionally switching provider/model for this call)
    original_provider = _active_provider
    original_model    = MODEL
    try:
        if override_provider in ("ollama", "openai"):
            if override_provider == "openai" and not settings.openai_configured:
                return JSONResponse(status_code=400, content={"status": "error", "error": "OpenAI provider not configured"})
            # Temporarily switch
            _active_provider = override_provider
            if override_model:
                if override_provider == "ollama":
                    MODEL = override_model
                else:
                    settings.openai_model = override_model

        t0 = time.monotonic()
        result = await _pick_extractor(session, text, cancelled, str(uuid.uuid4())[:8])
        latency = time.monotonic() - t0

        if not result:
            return JSONResponse(
                status_code=500,
                content={"status": "error", "error": "LLM extraction failed — check server logs"}
            )

        # Build response
        return {
            "status":     "ok",
            "run_id":     str(uuid.uuid4())[:8],
            "latency_sec": round(latency, 3),
            "model_used":  MODEL if _active_provider == "ollama" else settings.openai_model,
            "provider":    _active_provider,
            "fields":      result,
        }
    finally:
        # Restore original provider/model
        _active_provider = original_provider
        MODEL            = original_model


@app.get("/models")
async def list_models_endpoint():
    ollama_models: list[str] = []
    try:
        async with aiohttp.ClientSession() as s:
            resp = await s.get("http://localhost:11434/api/tags", timeout=aiohttp.ClientTimeout(total=5))
            if resp.status == 200:
                data = await resp.json()
                ollama_models = [m["name"] for m in data.get("models", [])]
    except Exception:
        pass

    live_openai: list[str] = []
    if settings.openai_configured:
        try:
            headers    = {"Authorization": f"Bearer {settings.openai_api_key}"}
            models_url = f"{settings.openai_base_url.rstrip('/')}/models"
            async with aiohttp.ClientSession() as s:
                resp = await s.get(models_url, headers=headers, timeout=aiohttp.ClientTimeout(total=8))
                body = await resp.json(content_type=None)
                if resp.status == 200:
                    live_openai = [m["id"] for m in body.get("data", []) if isinstance(m.get("id"), str)]
        except Exception:
            pass

    CURATED = [
        "claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-5-20251001",
        "gpt-4o", "gpt-4o-mini", "gpt-4-turbo",
        "llama-3.3-70b-versatile", "mixtral-8x7b-32768",
        "mistral-large-latest", "mistral-small-latest",
    ]
    openai_models = live_openai or CURATED
    if settings.openai_model and settings.openai_model not in openai_models:
        openai_models.insert(0, settings.openai_model)

    return {
        "ollama":          ollama_models,
        "openai":          openai_models,
        "active_provider": _active_provider,
        "active_model":    MODEL if _active_provider == "ollama" else settings.openai_model,
    }


# Static UI
@app.get("/benchmark-dashboard", response_class=HTMLResponse)
async def benchmark_dashboard():
    """Serves the unified dashboard (monitor + benchmarks merged)."""
    path = Path(settings.ui_dir) / "pages" / "dashboard.html"
    return path.read_text(encoding="utf-8") if path.exists() else HTMLResponse("<h1>404</h1>", status_code=404)


@app.get("/plain_page", response_class=HTMLResponse)
async def plain_page():
    path = Path(settings.ui_dir) / "pages" / "consultation.html"
    return path.read_text(encoding="utf-8") if path.exists() else HTMLResponse("<h1>404</h1>", status_code=404)


app.mount("/ui", StaticFiles(directory=settings.ui_dir, html=True), name="ui")


@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
async def dashboard_page():
    """Integrated system dashboard — monitors sessions, GPU, and benchmark results."""
    path = Path(settings.ui_dir) / "pages" / "dashboard.html"
    if path.exists():
        return path.read_text(encoding="utf-8")
    # Fallback: try root-level dashboard.html
    root = Path("dashboard.html")
    if root.exists():
        return root.read_text(encoding="utf-8")
    return HTMLResponse("<h1>Dashboard not found</h1>", status_code=404)


# =============================================================================
# 14) ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    import uvicorn
    uvicorn.run(
        "app:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level=settings.log_level.lower(),
        ssl_certfile=settings.ssl_certfile if settings.tls_enabled else None,
        ssl_keyfile=settings.ssl_keyfile   if settings.tls_enabled else None,
    )
