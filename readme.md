# 🏦 Zero-Touch BFSI Client Onboarding System

> **Fully local** · **Zero data leakage** · **GDPR / DPDP / RBI compliant**

A production-grade AI onboarding agent for Indian BFSI institutions that processes
KYC documents and audio consent **entirely on-device** — no cloud API is ever called.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard (app.py)              │
│   Sidebar Upload │ Chat Interface │ Decision Panel           │
└────────────────────────┬─────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────────┐
│               Agent Orchestration (agent_core.py)            │
│  Router (Individual/Corporate) │ ReAct Agent │ JSON Parser   │
└──────┬───────────────────────────────────────────┬───────────┘
       │                                           │
       ▼                                           ▼
┌──────────────┐                       ┌──────────────────────┐
│  tools.py    │                       │    rag_setup.py       │
│  ─────────   │                       │  ──────────────────   │
│  OCR Tool    │◄──────────────────────│  bank_policy.txt      │
│  Audio Tool  │                       │  → RecursiveChunker   │
│  RAG Tool    │──► ChromaDB ◄─────────│  → all-MiniLM-L6-v2   │
└──────┬───────┘      (local)          └──────────────────────┘
       │
       ▼
┌──────────────┐
│  Ollama LLM  │  (Phi-3 / Llama-3 running locally)
│  (phi3 /     │
│   llama3)    │
└──────────────┘
```

---

## Quick Start

### 1 — System Prerequisites

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y tesseract-ocr poppler-utils

# macOS
brew install tesseract poppler

# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull your preferred SLM (choose one)
ollama pull phi3        # ~2.4 GB — recommended for low-RAM machines
ollama pull llama3      # ~4.7 GB — better accuracy
```

### 2 — Python Environment

```bash
git clone <repo>
cd bfsi_onboarding

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 3 — Build the Knowledge Base (run once)

```bash
python rag_setup.py
# Or to rebuild from scratch:
python rag_setup.py --reset
```

This reads `bank_policy.txt`, chunks it, embeds it with `all-MiniLM-L6-v2`,
and persists vectors to `./chroma_store/`.

### 4 — Launch the Dashboard

```bash
streamlit run app.py
# Opens at http://localhost:8501
```

---

## Environment Variables (optional `.env`)

| Variable              | Default                    | Description                        |
|-----------------------|----------------------------|------------------------------------|
| `OLLAMA_MODEL`        | `phi3`                     | Ollama model name                  |
| `OLLAMA_BASE_URL`     | `http://localhost:11434`   | Ollama server URL                  |
| `CHROMA_PERSIST_DIR`  | `./chroma_store`           | ChromaDB storage directory         |
| `CHROMA_COLLECTION`   | `bank_policies`            | Collection name                    |
| `EMBED_MODEL`         | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embed model |
| `WHISPER_MODEL_SIZE`  | `base`                     | Whisper model size (tiny/base/small/medium) |
| `AGENT_TIMEOUT_SEC`   | `300`                      | Max seconds for agent to respond   |
| `AGENT_MAX_ITERATIONS`| `15`                       | Max ReAct loop iterations          |

---

## File Structure

```
bfsi_onboarding/
├── tools.py          # Module A – OCR, Audio, RAG LangChain tools
├── rag_setup.py      # Module B – Policy ingestion into ChromaDB
├── agent_core.py     # Module C – Router + ReAct agent orchestration
├── app.py            # Module D – Streamlit dashboard
├── bank_policy.txt   # Sample RBI-compliant bank policy (edit as needed)
├── requirements.txt  # Python dependencies
├── chroma_store/     # Auto-created by rag_setup.py (gitignore this)
└── README.md
```

---

## Decision Output Schema

Every onboarding request returns a structured JSON:

```json
{
  "extracted_data": {
    "name": "Rajesh Kumar",
    "pan": "ABCDE1234F",
    "dob": "15-08-1985",
    "address": "123, MG Road, Bengaluru – 560001"
  },
  "client_type": "individual",
  "decision": "Approved",
  "reasoning": "All mandatory KYC fields present. PAN format valid. Address proof is a utility bill dated within 3 months. No adverse media flags. Complies with RBI KYC Master Directions 2016 Section 1.1.",
  "policy_cited": "bank_policy.txt | chunk_id=2 | Section 1.1 MANDATORY IDENTITY DOCUMENTS"
}
```

**Decision codes:**

| Decision              | Colour | Meaning                                              |
|-----------------------|--------|------------------------------------------------------|
| `Approved`            | 🟢 Green  | All KYC checks passed; account can be opened         |
| `Rejected`            | 🔴 Red    | Hard failure (expired doc, forgery, blacklist match) |
| `Needs Manual Review` | 🟡 Yellow | Soft flag (PEP, missing field, low OCR confidence)   |

---

## Compliance & Security Notes

- **Zero cloud calls**: Ollama, ChromaDB, Whisper, and Tesseract all run on your machine.
- **GDPR/DPDP**: No document data ever leaves the premises.
- **Audit trail**: All intermediate agent steps (Thought/Action/Observation) are stored in session and displayed in the UI.
- **Graceful degradation**: OCR failures route to `Needs Manual Review`; never silently pass.
- **Deterministic decisions**: LLM temperature is set to `0.0` to eliminate hallucinated approvals.

---

## Extending the System

- **Add new document types**: Register a new `@tool` in `tools.py`.
- **Update policies**: Edit `bank_policy.txt` and run `python rag_setup.py --reset`.
- **Switch SLM**: Change `OLLAMA_MODEL` to any Ollama-supported model (mistral, gemma2, etc.).
- **Add database logging**: Hook into `agent_core.py`'s `run_onboarding_agent` return value.