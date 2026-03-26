#!/usr/bin/env bash
# =============================================================================
# setup.sh — One-time installation script for the Clinical Consultation Backend
#
# Run ONCE before using start.sh:
#     chmod +x setup.sh && ./setup.sh
#
# What it does:
#   1. Checks Python 3.10+ and Ollama are installed
#   2. Creates a Python virtual environment (.venv)
#   3. Installs all Python dependencies (auto-detects CPU vs GPU)
#   4. Pulls the default Ollama model (gemma3:4b)
#   5. Creates a .env file from .env.example if one doesn't exist
# =============================================================================

set -euo pipefail

# ── Colours ────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

info()    { echo -e "${CYAN}[INFO]${RESET}  $*"; }
success() { echo -e "${GREEN}[OK]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*"; exit 1; }

# ── Move to project root (wherever this script lives) ─────────────────────
cd "$(dirname "$0")"

echo ""
echo -e "${BOLD}=================================================${RESET}"
echo -e "${BOLD}  Clinical Consultation Backend — Setup${RESET}"
echo -e "${BOLD}=================================================${RESET}"
echo ""

# ── 1. Check Python ────────────────────────────────────────────────────────
# PyTorch supports Python 3.10 – 3.12 only (3.13+ not yet supported).
# Prefer an explicit PYTHON env var, then look for versioned binaries 3.12 → 3.10.
info "Checking Python version..."

if [ -n "${PYTHON:-}" ]; then
    # Caller supplied explicit path — use it directly
    :
else
    # Auto-detect: prefer 3.12, fall back down to 3.10
    for _ver in 3.12 3.11 3.10; do
        if command -v "python$_ver" &>/dev/null; then
            PYTHON=$(command -v "python$_ver")
            break
        fi
    done
    # Last resort — whatever 'python3' or 'python' resolves to
    PYTHON="${PYTHON:-$(command -v python3 || command -v python || true)}"
fi

[ -z "$PYTHON" ] && error "Python not found. Install Python 3.12 from https://python.org"

PY_VER=$("$PYTHON" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$("$PYTHON" -c "import sys; print(sys.version_info.major)")
PY_MINOR=$("$PYTHON" -c "import sys; print(sys.version_info.minor)")

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    error "Python 3.10–3.12 required (found $PY_VER).\n\n  Install with:  brew install python@3.12\n  Then re-run:   ./setup.sh"
fi

if [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -gt 12 ]; then
    warn "Python $PY_VER detected — PyTorch does not yet support Python 3.13+."
    echo ""
    echo "  Fix:"
    echo "    brew install python@3.12"
    echo "    rm -rf .venv"
    echo "    PYTHON=\$(brew --prefix python@3.12)/bin/python3.12 ./setup.sh"
    echo ""
    error "Please switch to Python 3.12 and re-run this script."
fi

success "Python $PY_VER found at $PYTHON"

# ── 2. Check Ollama ────────────────────────────────────────────────────────
info "Checking Ollama..."
if ! command -v ollama &>/dev/null; then
    warn "Ollama not found."
    echo ""
    echo "  Install Ollama first:"
    echo "    macOS:  brew install ollama"
    echo "    Linux:  curl -fsSL https://ollama.com/install.sh | sh"
    echo "    Windows: https://ollama.com/download"
    echo ""
    error "Please install Ollama and re-run this script."
fi
success "Ollama found at $(command -v ollama)"

# ── 3. Create virtual environment ─────────────────────────────────────────
if [ -d ".venv" ]; then
    info ".venv already exists — skipping creation"
else
    info "Creating virtual environment (.venv)..."
    "$PYTHON" -m venv .venv
    success "Virtual environment created"
fi

# Activate
source .venv/bin/activate
PIP=".venv/bin/pip"

# Upgrade pip silently
"$PIP" install --upgrade pip --quiet

# ── 4. Detect GPU and install PyTorch ─────────────────────────────────────
info "Detecting hardware for PyTorch..."
GPU_DETECTED=false

if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
    CUDA_VER=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' | head -1 || echo "")
    if [ -n "$CUDA_VER" ]; then
        CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
        GPU_DETECTED=true
        if [ "$CUDA_MAJOR" -ge 12 ]; then
            info "NVIDIA GPU detected (CUDA $CUDA_VER) → installing PyTorch with CUDA 12.1 support"
            "$PIP" install torch --index-url https://download.pytorch.org/whl/cu121 --quiet
        else
            info "NVIDIA GPU detected (CUDA $CUDA_VER) → installing PyTorch with CUDA 11.8 support"
            "$PIP" install torch --index-url https://download.pytorch.org/whl/cu118 --quiet
        fi
    fi
fi

if [ "$GPU_DETECTED" = false ]; then
    info "No NVIDIA GPU detected → installing CPU-only PyTorch"
    "$PIP" install torch --index-url https://download.pytorch.org/whl/cpu --quiet
fi
success "PyTorch installed"

# ── 5. Install remaining dependencies ─────────────────────────────────────
info "Installing Python dependencies from requirements.txt..."
"$PIP" install -r requirements.txt --quiet
success "All dependencies installed"

# ── 6. Create .env if missing ─────────────────────────────────────────────
if [ ! -f ".env" ]; then
    info "Creating .env from .env.example..."
    cp .env.example .env
    success ".env created — edit it to set API_KEY and ALLOWED_ORIGINS for production"
else
    info ".env already exists — skipping"
fi

# ── 7. Pull Ollama model ───────────────────────────────────────────────────
MODEL=$(grep -E '^OLLAMA_MODEL=' .env 2>/dev/null | cut -d= -f2 | tr -d '"' || echo "gemma3:4b")
MODEL="${MODEL:-gemma3:4b}"

info "Pulling Ollama model: $MODEL (this may take a few minutes on first run)..."
if ollama list 2>/dev/null | grep -q "^${MODEL}"; then
    info "Model '$MODEL' already downloaded — skipping"
else
    ollama pull "$MODEL"
fi
success "Model '$MODEL' is ready"

# ── Done ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}=================================================${RESET}"
echo -e "${GREEN}${BOLD}  Setup complete!${RESET}"
echo -e "${BOLD}=================================================${RESET}"
echo ""
echo -e "  Start the server with:  ${CYAN}${BOLD}./start.sh${RESET}"
echo ""
