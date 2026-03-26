# Clinical AI Assistant — Backend + UI

> A production-ready AI-assisted clinical documentation system that accepts unstructured doctor consultation notes and returns 16 structured medical fields using a local LLM (Ollama or OpenAI-compatible API). Designed to embed into any healthcare application via REST API or WebSocket.

[![License: Proprietary](https://img.shields.io/badge/License-Proprietary-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green.svg)](https://fastapi.tiangolo.com)

---

## Table of Contents

1. [What It Does](#1-what-it-does)
2. [Architecture](#2-architecture)
3. [Project Structure](#3-project-structure)
4. [Quick Start](#4-quick-start)
5. [Configuration](#5-configuration)
6. [API Reference](#6-api-reference)
7. [Integration Guide](#7-integration-guide)
8. [UI Reference](#8-ui-reference)
9. [Production Deployment](#9-production-deployment)
10. [Production Checklist](#10-production-checklist)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. What It Does

| Capability | Detail |
|---|---|
| **AI Field Extraction** | Sends consultation text to a local Ollama model (default: `gemma3:4b`) and streams 16 structured clinical fields back in real-time |
| **REST API** | `POST /analyze` — JSON-in, structured JSON-out — embeddable in any external application |
| **ICD-10 Autocomplete** | Matches disease names in real-time as the doctor types; 90,000-entry ICD-10 database loaded at startup |
| **ICD Code Badges** | After AI extraction, every clinical chip is automatically enriched with a clickable ICD code badge showing the full description |
| **SNOMED-CT Lookup** | On ICD selection, fetches the matching SNOMED-CT concept from an external FHIR server |
| **Benchmark System** | Every extraction run is scored (0–100) and persisted to JSONL; aggregate stats viewable in the benchmark dashboard |
| **System Monitor** | Real-time dashboard at `GET /dashboard` showing active sessions, latency, WPM, GPU stats |
| **Voice Input** | Microphone recording in the browser → Whisper transcription → pre-fills the consultation text box |

### Extracted Clinical Fields

```
chief_complaints · history_of_present_illness · current_symptoms
past_medical_history · medication_usage_and_compliance
hospitalization_and_surgical_history · physical_examination · investigations
diagnosis_assessment · allergies_and_hypersensitivities
lifestyle_and_social_activity · family_history · gynecological_history
doctor_advice_and_plan · referral_and_redflags · brief_medical_history
```

---

## 2. Architecture

```
                        External Application
                               │
                          POST /analyze        (REST — JSON in, JSON out)
                               │
                    ┌──────────▼──────────────┐
                    │   FastAPI  (port 6001)  │
                    │  ┌──────────────────┐   │
                    │  │ POST /analyze    │   │
                    │  │ WS /stream_...   │   │
                    │  │ GET /health      │   │
                    │  │ GET /sessions/   │   │
                    │  │ GET /events/(SSE)│   │
                    │  │ GET /dashboard   │   │
                    │  └──────────────────┘   │
                    └────────────┬────────────┘
                                 │
              ┌──────────────────┼─────────────────┐
              │                  │                 │
         ┌────▼────┐      ┌──────▼──────┐   ┌─────▼──────┐
         │ Ollama  │      │  ICD-10 XML │   │  faster-   │
         │localhost│      │ (in-memory) │   │  whisper   │
         │ :11434) │      └─────────────┘   │(subprocess)│
         └─────────┘                        └────────────┘
```

**Key design decisions:**

- Ollama is managed separately from the app. The app polls for it at startup and starts it as a fallback.
- Whisper runs in a `multiprocessing.Process` to avoid blocking the async event loop.
- Requests are serialized via `asyncio.Semaphore`; WebSocket clients receive queue position updates.
- All LLM output passes through a post-processing pipeline (field separation, deduplication, placeholder removal).
- APIs are UI-agnostic — designed for external embedding.

---

## 3. Project Structure

```
stt2/
├── app.py                  FastAPI entry point — all routes, WebSocket handlers, middleware
├── config.py               All settings via environment variables
├── disease_service.py      ICD-10 autocomplete + SNOMED FHIR lookup
├── benchmark_logger.py     Per-run quality scoring + JSONL persistence
├── benchmark_routes.py     REST API for benchmark data
├── requirements.txt        Pinned Python dependencies
├── .env.example            Template — copy to .env and configure
├── .gitignore              Excludes .env, .venv/, __pycache__/, benchmarks/, icd102019en.xml
├── setup.sh                One-time installation (venv, deps, Ollama model)
├── start.sh                Server startup (checks env, starts Ollama, runs uvicorn)
├── LICENSE                 Proprietary license — see file for terms
├── CONTRIBUTING.md         Contribution guidelines
└── ui/
    ├── pages/
    │   ├── consultation.html   Main clinical documentation UI
    │   └── dashboard.html      System monitor (sessions, GPU, throughput)
    ├── css/
    │   ├── styles.css
    │   └── icd_badge_styles.css
    └── js/
        └── app.js             WebSocket client, ICD badge system, voice recording
```

> **Note:** `icd102019en.xml` is excluded from the repository. Download it from the [WHO ICD-10 browser](https://icd.who.int/browse10/2019/en) and place it in the project root.

---

## 4. Quick Start

### Prerequisites

- **Python 3.10+**
- **Ollama** — [ollama.com](https://ollama.com)
- **6+ GB VRAM** recommended for local inference (gemma3:4b); CPU-only works with small models

### One-time Setup

```bash
git clone <repo-url> && cd <repo-name>
chmod +x setup.sh && ./setup.sh
```

`setup.sh` automatically:
- Creates a Python virtual environment (`.venv`)
- Installs all dependencies from `requirements.txt`
- Copies `.env.example` → `.env`
- Pulls the default Ollama model (`gemma3:4b`)

### Start the Server

```bash
./start.sh
```

The browser opens at **http://localhost:6001/plain_page**.

### Switch LLM Model

```bash
ollama pull qwen2.5:14b
# Edit .env → OLLAMA_MODEL=qwen2.5:14b
./start.sh
```

---

## 5. Configuration

Copy `.env.example` to `.env` and configure. All settings are environment variables.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `gemma3:4b` | Ollama model tag |
| `OLLAMA_URL` | `http://localhost:11434/api/generate` | Ollama endpoint |
| `OLLAMA_NUM_PARALLEL` | `1` | Max concurrent LLM slots |
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai` |
| `OPENAI_API_KEY` | *(blank)* | Required if `LLM_PROVIDER=openai` |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `LLM_TIMEOUT_SEC` | `400` | Seconds before LLM call is aborted |
| `LLM_MAX_RETRIES` | `2` | Retry attempts on empty/failed response |
| `LLM_NUM_PREDICT` | `2000` | Max tokens per request |
| `LLM_NUM_CTX` | `6144` | Context window size |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `6001` | Listen port |
| `API_KEY` | *(blank)* | Shared secret — leave blank to disable auth |
| `API_KEY_HEADER` | `X-API-Key` | Header name for API key |
| `ALLOWED_ORIGINS` | `localhost:3000,localhost:6001` | Comma-separated CORS origins |
| `MAX_QUEUE_SIZE` | `200` | Max queued requests before rejection |
| `MAX_INPUT_CHARS` | `20000` | Consultation text hard cap (chars) |
| `WORKER_COUNT` | `2` | Whisper worker processes |
| `MODEL_NAME` | `small.en` | Whisper model |
| `STREAM_BEAM` | `1` | Whisper beam size for streaming |
| `FILE_BEAM` | `5` | Whisper beam size for uploads |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LOG_FORMAT` | `text` | `text` or `json` (for log aggregators) |

**Generate a strong API key:**
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## 6. API Reference

### Public Endpoints (no auth required)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe — always returns `200` |
| `GET` | `/status` | Queue depth, active requests, model config |
| `GET` | `/sessions/` | JSON snapshot of active sessions (polling fallback) |
| `GET` | `/events/` | SSE stream — live snapshots, heartbeats |
| `GET` | `/model-stats/` | Current model + performance metrics |
| `GET` | `/debug` | Plain-text `200` — cert trust verification |
| `GET` | `/plain_page` | Serves the clinical consultation UI |
| `GET` | `/benchmark-dashboard` | Serves the benchmark dashboard |
| `GET` | `/dashboard` | Serves the system monitor |
| `GET` | `/autocomplete_disease?query=<term>` | ICD-10 search (top 100 results) |
| `GET` | `/get_snomed?term=<name>` | SNOMED-CT concept lookup |
| `GET` | `/ui/*` | Static assets (CSS, JS) |

### Authenticated Endpoints (requires `X-API-Key` header when `API_KEY` is set)

| Method | Path | Rate Limit | Description |
|---|---|---|---|
| `POST` | `/analyze` | 20/min | **REST extraction** — JSON in, JSON out |
| `WS` | `/stream_plain_text` | — | Main extraction WebSocket |
| `POST` | `/upload/` | 30/min | Audio file transcription |
| `POST` | `/feedback` | 30/min | Submit corrections for retraining |
| `GET` | `/provider` | — | Get active LLM provider + model |
| `POST` | `/provider` | — | Switch LLM provider/model |
| `GET` | `/models` | — | List available Ollama + OpenAI models |
| `GET` | `/metrics` | — | GPU, LLM, Whisper metrics |
| `GET` | `/benchmarks/models` | — | List benchmarked models |
| `GET` | `/benchmarks/runs` | — | Run history |
| `GET` | `/benchmarks/runs/detail` | — | Full run record |
| `GET` | `/benchmarks/summary` | — | Aggregated stats per model |
| `POST` | `/benchmark/run` | — | Trigger benchmark run |
| `GET` | `/retrain/stats` | — | Retraining data statistics |

---

### `POST /analyze` — REST Extraction

The primary API for external integrations. No WebSocket required.

**Request:**
```bash
curl -X POST http://localhost:6001/analyze \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-key" \
  -d '{"text": "Patient is a 55 year old male presenting with chest pain for 2 hours..."}'
```

**Request body options:**
```json
{
  "text": "Consultation notes...",
  "model": "gemma3:4b",    // optional — overrides active model for this call
  "provider": "ollama"       // optional — "ollama" or "openai"
}
```

**Success response (200):**
```json
{
  "status": "ok",
  "run_id": "abc12345",
  "latency_sec": 3.42,
  "model_used": "gemma3:4b",
  "provider": "ollama",
  "fields": {
    "chief_complaints": ["Chest pain for 2 hours", "Diaphoresis"],
    "history_of_present_illness": "Patient is a 55-year-old male...",
    "diagnosis_assessment": ["Acute coronary syndrome", "Hypertension"],
    "doctor_advice_and_plan": ["ECG urgently", "Troponin level"],
    ...
  }
}
```

**Error responses:**
- `400` — Empty or missing `text` field
- `422` — Text exceeds `MAX_INPUT_CHARS`
- `429` — Rate limit exceeded
- `500` — LLM extraction failed

---

### WebSocket — `/stream_plain_text`

**Client → Server (send immediately on open):**
```json
{ "text": "Patient consultation notes..." }
```

**Server → Client (streaming):**
```json
{ "queued": true, "position": 2 }
{ "ping": true }
{ "queued": false, "processing": true }
{ "field": "chief_complaints",    "data": ["Dizziness for 2 days"] }
{ "field": "history_of_present_illness", "data": "55-year-old male..." }
{ "field": "diagnosis_assessment",  "data": ["Hypertension"] }
...
{ "done": true }
```

---

## 7. Integration Guide

### Embedding in an External Application

Any application (mobile app, existing EMR, other web app) can call the extraction API:

```python
import httpx
import json

def extract_clinical_fields(consultation_text: str, api_key: str) -> dict:
    response = httpx.post(
        "https://your-server:6001/analyze",
        headers={
            "Content-Type": "application/json",
            "X-API-Key": api_key,
        },
        json={"text": consultation_text},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["fields"]
```

### JavaScript Integration

```javascript
async function analyze(text) {
  const res = await fetch('/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-API-Key': 'your-key' },
    body: JSON.stringify({ text }),
  });
  const { fields } = await res.json();
  // fields.chief_complaints, fields.diagnosis_assessment, etc.
  return fields;
}
```

### Embedding the Consultation UI in an iframe

```html
<iframe
  src="https://your-server:6001/plain_page"
  style="width: 100%; height: 100vh; border: none;"
  allow="microphone"
></iframe>
```

---

## 8. UI Reference

| URL | Page | Description |
|---|---|---|
| `/plain_page` | Clinical Consultation Form | Main UI — enter notes, view AI results, export PDF |
| `/dashboard` | System Monitor | Live sessions, GPU, WPM, latency charts |
| `/benchmark-dashboard` | Benchmark Dashboard | Model quality comparison, latency ranking |

### Consultation UI Features

- **AI Assist button** (or `Ctrl+Enter`) — opens input popup
- **Microphone button** — records voice → Whisper transcription → pre-fills text box
- **Accept / Discard** — review AI suggestions before committing
- **ICD code badges** — click to see full ICD description
- **Print / Export PDF** — clean clinical record (`Ctrl+P`)
- **Light / Dark theme** — toggle in top bar

---

## 9. Production Deployment

### Recommended Architecture

```
Internet (HTTPS 443)
       │
   Nginx / Caddy (TLS termination + reverse proxy)
       │  HTTP
       ▼
Uvicorn  app:app  (port 6001, 1 worker)
       │
   Ollama  (localhost:11434, systemd)
   Whisper (subprocess managed by app)
```

### Step 1 — Server Setup (Ubuntu 22.04+)

```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv nginx certbot python3-certbot-nginx
```

### Step 2 — Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
ollama pull gemma3:4b
```

### Step 3 — Deploy Application

```bash
sudo useradd -m -s /bin/bash clinicapp
sudo su - clinicapp
git clone <repo-url> /home/clinicapp/stt2
cd /home/clinicapp/stt2

python3.11 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121  # GPU
pip install -r requirements.txt

cp .env.example .env
# Edit .env with production values (API_KEY, ALLOWED_ORIGINS, etc.)
```

### Step 4 — Systemd Service

Create `/etc/systemd/system/clinicapp.service`:

```ini
[Unit]
Description=Clinical AI Assistant Backend
After=network.target ollama.service
Requires=ollama.service

[Service]
Type=simple
User=clinicapp
WorkingDirectory=/home/clinicapp/stt2
EnvironmentFile=/home/clinicapp/stt2/.env
ExecStart=/home/clinicapp/stt2/.venv/bin/uvicorn app:app --host 127.0.0.1 --port 6001 --workers 1
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now clinicapp
sudo systemctl status clinicapp
```

### Step 5 — Nginx Reverse Proxy

Create `/etc/nginx/sites-available/clinicapp`:

```nginx
server {
    listen 80;
    server_name clinic.yourdomain.com;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl http2;
    server_name clinic.yourdomain.com;

    ssl_certificate     /etc/letsencrypt/live/clinic.yourdomain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/clinic.yourdomain.com/privkey.pem;
    ssl_protocols       TLSv1.2 TLSv1.3;

    # Security headers
    add_header X-Frame-Options        "SAMEORIGIN"   always;
    add_header X-Content-Type-Options "nosniff"      always;
    add_header Referrer-Policy        "strict-origin" always;

    client_max_body_size 50M;

    # WebSocket
    location /stream_plain_text {
        proxy_pass         http://127.0.0.1:6001;
        proxy_http_version 1.1;
        proxy_set_header   Upgrade    $http_upgrade;
        proxy_set_header   Connection "upgrade";
        proxy_set_header   Host       $host;
        proxy_read_timeout 600s;
    }

    location / {
        proxy_pass         http://127.0.0.1:6001;
        proxy_set_header   Host              $host;
        proxy_set_header   X-Real-IP         $remote_addr;
        proxy_set_header   X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header   X-Forwarded-Proto $scheme;
        proxy_read_timeout 600s;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/clinicapp /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d clinic.yourdomain.com
```

### Step 6 — Verify

```bash
curl https://clinic.yourdomain.com/health
curl -H "X-API-Key: <key>" https://clinic.yourdomain.com/status
sudo journalctl -u clinicapp -f
```

---

## 10. Production Checklist

- [ ] `API_KEY` set to a strong random value (min 32 chars)
- [ ] `ALLOWED_ORIGINS` contains only your actual domain(s) — no wildcards
- [ ] `.env` has `chmod 600` permissions
- [ ] `.env` in `.gitignore` — never committed
- [ ] TLS handled by Nginx/Caddy — not by the app
- [ ] Ollama bound to `127.0.0.1:11434` only — not externally exposed
- [ ] `LOG_FORMAT=json` enabled for log aggregation
- [ ] Systemd `Restart=on-failure` configured
- [ ] Firewall allows only ports 80, 443, SSH
- [ ] Rate limiting active (slowapi) on `/analyze`, `/upload`, `/feedback`
- [ ] ICD XML path verified — autocomplete will silently return empty if missing

---

## 11. Troubleshooting

**Ollama not responding**
```bash
ollama list
curl http://localhost:11434
sudo systemctl status ollama
```

**Whisper model download on first run**
The first audio transcription downloads the Whisper model (~3 GB) from Hugging Face. Pre-download:
```python
from faster_whisper import WhisperModel
WhisperModel("small.en", device="cpu", compute_type="int8")
```

**ICD badges not appearing**
Verify `icd102019en.xml` is in the project root. Check startup logs for `Loaded N ICD-10 diseases.`

**Rate limit hit (429)**
Increase limits in `.env` or adjust per-endpoint decorators in `app.py`.

**WebSocket drops immediately in production**
Nginx requires `proxy_read_timeout 600s` and the WebSocket upgrade headers. See the Nginx config in Section 9.

**High latency on CPU-only**
Use a smaller model: `OLLAMA_MODEL=gemma3:1b` or reduce context `LLM_NUM_CTX=4096`.

**Port 6001 already in use**
```bash
lsof -i :6001
kill -9 <PID>
# or change PORT=6002 in .env
```

**Self-signed cert browser warning in dev**
Visit `https://localhost:6001/debug` in a new tab and accept the warning, then reload the app.
