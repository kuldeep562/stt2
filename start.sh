#!/usr/bin/env bash
# =============================================================================
# start.sh — One-command startup for the Clinical Consultation Backend
#
# Usage:
#     ./start.sh              starts on default port (6001)
#     ./start.sh --port 8080  starts on a custom port
#     ./start.sh --dev        starts with --reload (auto-restart on code changes)
#
# This script:
#   1. Verifies .venv and .env exist (guides you to run setup.sh if not)
#   2. Starts Ollama if it isn't already running
#   3. Starts the FastAPI server
#   4. Prints the URL and opens the browser (macOS/Linux)
#   5. On Ctrl+C — shuts down cleanly and stops Ollama if it was started here
# =============================================================================

set -euo pipefail

# ── Colours ────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

info()    { echo -e "${CYAN}[INFO]${RESET}  $*"; }
success() { echo -e "${GREEN}[OK]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*"; exit 1; }

# ── Move to project root ────────────────────────────────────────────────────
cd "$(dirname "$0")"

# ── Parse arguments ─────────────────────────────────────────────────────────
PORT=6001
DEV_MODE=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --dev)  DEV_MODE=true; shift ;;
        *) shift ;;
    esac
done

echo ""
echo -e "${BOLD}=================================================${RESET}"
echo -e "${BOLD}  Clinical Consultation Backend${RESET}"
echo -e "${BOLD}=================================================${RESET}"
echo ""

# ── 1. Check setup was run ──────────────────────────────────────────────────
if [ ! -d ".venv" ]; then
    error ".venv not found. Run setup first:\n\n    chmod +x setup.sh && ./setup.sh\n"
fi

if [ ! -f ".env" ]; then
    error ".env not found. Run setup first:\n\n    chmod +x setup.sh && ./setup.sh\n"
fi

# ── 2. Load .env so we can read PORT / MODEL ────────────────────────────────
set -o allexport
source .env
set +o allexport

# CLI --port overrides .env PORT
PORT="${PORT:-${PORT:-6001}}"
MODEL="${OLLAMA_MODEL:-gemma3:4b}"

# ── 3. Activate virtual environment ─────────────────────────────────────────
source .venv/bin/activate
success "Virtual environment activated"

# ── 4. Start Ollama if not already running ──────────────────────────────────
OLLAMA_STARTED_HERE=false

if ! curl -s --max-time 2 http://localhost:11434 &>/dev/null; then
    info "Ollama not running — starting it..."
    # Bind Ollama to the same GPU that Whisper workers use (GPU_ID from .env)
    if [ -n "${GPU_ID:-}" ]; then
        CUDA_VISIBLE_DEVICES="$GPU_ID" ollama serve &>/dev/null &
    else
        ollama serve &>/dev/null &
    fi
    OLLAMA_PID=$!
    OLLAMA_STARTED_HERE=true

    # Wait up to 15 s for Ollama to become ready
    for i in $(seq 1 15); do
        sleep 1
        if curl -s --max-time 1 http://localhost:11434 &>/dev/null; then
            success "Ollama started (PID $OLLAMA_PID)"
            break
        fi
        if [ "$i" -eq 15 ]; then
            error "Ollama did not start in 15 s. Check 'ollama serve' manually."
        fi
    done
else
    success "Ollama already running"
fi

# ── 5. Build Uvicorn command ─────────────────────────────────────────────────
UVICORN_ARGS=(
    "app:app"
    "--host" "0.0.0.0"
    "--port" "$PORT"
    "--workers" "1"
)
if [ "$DEV_MODE" = true ]; then
    UVICORN_ARGS+=("--reload")
    warn "Dev mode — server will restart on file changes"
fi

# ── 6. Trap Ctrl+C for clean shutdown ────────────────────────────────────────
cleanup() {
    echo ""
    info "Shutting down..."
    if [ "$OLLAMA_STARTED_HERE" = true ] && [ -n "${OLLAMA_PID:-}" ]; then
        kill "$OLLAMA_PID" 2>/dev/null && info "Ollama stopped" || true
    fi
    echo -e "${GREEN}Goodbye.${RESET}"
}
trap cleanup INT TERM

# ── 7. Print startup banner ──────────────────────────────────────────────────
echo ""
echo -e "  ${BOLD}Model   :${RESET} $MODEL"
echo -e "  ${BOLD}Mode    :${RESET} $([ "$DEV_MODE" = true ] && echo 'development (auto-reload)' || echo 'production')"
echo -e "  ${BOLD}UI      :${RESET} ${CYAN}http://localhost:${PORT}/plain_page${RESET}"
echo -e "  ${BOLD}Status  :${RESET} ${CYAN}http://localhost:${PORT}/status${RESET}"
echo -e "  ${BOLD}Benchmarks:${RESET} ${CYAN}http://localhost:${PORT}/benchmark-dashboard${RESET}"
echo ""
echo -e "  Press ${BOLD}Ctrl+C${RESET} to stop."
echo ""

# ── 8. Auto-open browser (best-effort) ──────────────────────────────────────
(
    sleep 3
    URL="http://localhost:${PORT}/plain_page"
    if command -v open &>/dev/null; then        # macOS
        open "$URL"
    elif command -v xdg-open &>/dev/null; then  # Linux
        xdg-open "$URL" &>/dev/null
    fi
) &

# ── 9. Start the server ─────────────────────────────────────────────────────
.venv/bin/uvicorn "${UVICORN_ARGS[@]}"
