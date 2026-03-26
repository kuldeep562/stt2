# Contributing to STT2 Clinical AI Assistant

Thank you for your interest in contributing! Here's how to do it correctly.

## Before You Contribute

By submitting a Pull Request, you agree that:
- Your contribution is your original work
- You grant the author (Kuldeep Solanki) a perpetual license to use your contribution
- You have read and accept the project [LICENSE](LICENSE)

## What We Welcome

- 🐛 Bug fixes
- 📊 UI/UX improvements
- 🌐 Translations and localisation
- 📖 Documentation improvements
- ⚡ Performance optimisations
- 🔒 Security improvements
- 🤖 LLM prompt improvements
- 📋 New clinical field additions

## What Requires Discussion First

Open an issue before starting work on:
- New API endpoints or major features
- Changes to the clinical field extraction schema
- Changes to the LLM extraction pipeline
- Changes to the benchmark scoring system
- Changes to the Whisper/STT pipeline

## Setup for Development

```bash
git clone https://github.com/kuldeep562/stt2.git
cd stt2

# One-time setup (creates .venv, installs deps, pulls Ollama model)
chmod +x setup.sh && ./setup.sh

# Start the server
./start.sh
# Or dev mode with auto-reload:
./start.sh --dev

# Open the UI at http://localhost:6001/plain_page
```

**Running without GPU:**
Edit `.env` and set `WORKER_COUNT=1` — the setup script auto-detects CPU vs GPU and installs the appropriate PyTorch build.

## Pull Request Guidelines

1. **One PR per issue** — don't bundle unrelated changes
2. **Test locally** — run the app and verify the feature works end-to-end
3. **No credentials** — never include `.env`, `*.pem`, or `*.key` files
4. **Update README** if you add a feature or API endpoint
5. **Run a benchmark** if you modify the LLM extraction logic

## Code Style

- JavaScript: plain ES6+, no frameworks, no build tools
- Python: PEP 8, type hints encouraged
- CSS: BEM-ish class names, CSS variables for all colors
- No `console.log` in production code (use the app's Toast system)

## Technical Details

- **Backend:** FastAPI on port 6001, WebSocket at `/stream_plain_text`, REST at `POST /analyze`
- **Whisper:** Multi-worker pool via `multiprocessing`, auto-detects GPU/CPU
- **LLM:** Ollama by default, supports OpenAI-compatible API (Groq, Together AI, etc.)
- **Benchmarking:** Quality scores (0–100) computed per run, persisted to `benchmarks/<model>/<date>.jsonl`
- **ICD-10:** Loaded from `icd102019en.xml` at startup (~90K entries, kept in-memory)

## Security

If you find a security vulnerability, **do not open a public issue**.
Email: solanki.kuldeep@icloud.com

---

All contributions are subject to the project [LICENSE](LICENSE).
