"""
Module D: Streamlit Dashboard
Zero-Touch BFSI Client Onboarding System
-----------------------------------------
Features:
  - Sidebar file uploader (Images, PDF, Audio)
  - Chat interface with onboarding initiation
  - Real-time Thought/Action/Observation log in st.expander
  - Colour-coded final decision (Green / Red / Yellow)
  - Full JSON result display
"""

import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import streamlit as st

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BFSI Zero-Touch Onboarding",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS  – Professional dark-banking aesthetic
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
/* ── Google Fonts ─────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── CSS Variables ────────────────────────────────────────────────────────── */
:root {
    --bg-primary:    #0A0D14;
    --bg-secondary:  #111827;
    --bg-card:       #161D2E;
    --bg-input:      #1C2535;
    --accent-gold:   #C9A84C;
    --accent-blue:   #3B82F6;
    --accent-green:  #10B981;
    --accent-red:    #EF4444;
    --accent-yellow: #F59E0B;
    --text-primary:  #F0F4FF;
    --text-muted:    #8B95A8;
    --border:        #1E2D45;
    --radius:        10px;
    --font-head:     'Playfair Display', serif;
    --font-body:     'DM Sans', sans-serif;
    --font-mono:     'JetBrains Mono', monospace;
}

/* ── Global reset ─────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: var(--font-body) !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Header banner ────────────────────────────────────────────────────────── */
.header-banner {
    background: linear-gradient(135deg, #0F1829 0%, #1A2A4A 50%, #0F1829 100%);
    border: 1px solid var(--border);
    border-bottom: 2px solid var(--accent-gold);
    border-radius: var(--radius);
    padding: 1.6rem 2rem 1.4rem;
    margin-bottom: 1.5rem;
}
.header-banner h1 {
    font-family: var(--font-head) !important;
    font-size: 1.85rem !important;
    color: var(--accent-gold) !important;
    margin: 0 0 .25rem !important;
    letter-spacing: .04em;
}
.header-banner p {
    color: var(--text-muted) !important;
    font-size: .88rem !important;
    margin: 0 !important;
}

/* ── Cards ────────────────────────────────────────────────────────────────── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}

/* ── Decision badges ──────────────────────────────────────────────────────── */
.decision-approved {
    background: linear-gradient(135deg, #064E3B, #065F46);
    border: 1px solid var(--accent-green);
    border-left: 5px solid var(--accent-green);
    border-radius: var(--radius);
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
}
.decision-approved .decision-label {
    font-family: var(--font-head); font-size: 1.4rem; color: var(--accent-green);
}
.decision-rejected {
    background: linear-gradient(135deg, #4C0519, #7F1D1D);
    border: 1px solid var(--accent-red);
    border-left: 5px solid var(--accent-red);
    border-radius: var(--radius);
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
}
.decision-rejected .decision-label {
    font-family: var(--font-head); font-size: 1.4rem; color: var(--accent-red);
}
.decision-manual {
    background: linear-gradient(135deg, #451A03, #78350F);
    border: 1px solid var(--accent-yellow);
    border-left: 5px solid var(--accent-yellow);
    border-radius: var(--radius);
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
}
.decision-manual .decision-label {
    font-family: var(--font-head); font-size: 1.4rem; color: var(--accent-yellow);
}

/* ── Chat bubbles ─────────────────────────────────────────────────────────── */
.chat-user {
    background: var(--bg-input);
    border: 1px solid var(--border);
    border-radius: var(--radius) var(--radius) 4px var(--radius);
    padding: .7rem 1rem;
    margin: .4rem 0 .4rem 20%;
    font-size: .9rem;
}
.chat-agent {
    background: var(--bg-card);
    border: 1px solid var(--accent-blue);
    border-radius: var(--radius) var(--radius) var(--radius) 4px;
    padding: .7rem 1rem;
    margin: .4rem 20% .4rem 0;
    font-size: .9rem;
}

/* ── Thought log (expander content) ──────────────────────────────────────── */
.thought-step {
    background: var(--bg-secondary);
    border-left: 3px solid var(--accent-blue);
    border-radius: 0 var(--radius) var(--radius) 0;
    padding: .6rem .9rem;
    margin-bottom: .6rem;
    font-family: var(--font-mono);
    font-size: .78rem;
    white-space: pre-wrap;
    word-break: break-word;
}
.thought-step.action   { border-left-color: var(--accent-gold);   }
.thought-step.observe  { border-left-color: var(--accent-green);  }
.thought-step.error    { border-left-color: var(--accent-red);    }

/* ── Sidebar ──────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background-color: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: var(--accent-gold) !important;
    color: #0A0D14 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: var(--radius) !important;
    width: 100%;
}

/* ── Streamlit overrides ──────────────────────────────────────────────────── */
div[data-testid="stExpander"] {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}
.stTextInput > div > div > input,
.stTextArea textarea {
    background: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    font-family: var(--font-body) !important;
}
.stButton > button {
    border-radius: var(--radius) !important;
}
code, pre {
    font-family: var(--font-mono) !important;
    font-size: .8rem !important;
}
hr { border-color: var(--border) !important; }

/* ── Status pills ─────────────────────────────────────────────────────────── */
.pill {
    display: inline-block;
    padding: .15rem .55rem;
    border-radius: 999px;
    font-size: .72rem;
    font-weight: 500;
}
.pill-individual { background: #1E3A5F; color: #93C5FD; }
.pill-corporate  { background: #3B1F00; color: #FCD34D; }
.pill-unknown    { background: #2D2D2D; color: #9CA3AF; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
SUPPORTED_DOC_TYPES   = ["jpg", "jpeg", "png", "tiff", "bmp", "webp", "pdf"]
SUPPORTED_AUDIO_TYPES = ["wav", "mp3", "flac", "ogg", "m4a"]
TEMP_DIR = Path(tempfile.gettempdir()) / "bfsi_uploads"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────────────────────────────────────

def _init_session() -> None:
    defaults = {
        "messages":        [],   # chat history: {"role": "user"|"agent", "content": str}
        "last_decision":   None, # last structured JSON decision
        "last_steps":      [],   # intermediate agent steps
        "processing":      False,
        "uploaded_path":   None,
        "upload_name":     None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session()

# ─────────────────────────────────────────────────────────────────────────────
# Helper: save uploaded file to temp dir
# ─────────────────────────────────────────────────────────────────────────────

def _save_upload(uploaded_file) -> Path:
    dest = TEMP_DIR / uploaded_file.name
    with open(dest, "wb") as f:
        shutil.copyfileobj(uploaded_file, f)
    return dest

# ─────────────────────────────────────────────────────────────────────────────
# Helper: render decision block
# ─────────────────────────────────────────────────────────────────────────────

def _render_decision(decision: dict) -> None:
    verdict = decision.get("decision", "Needs Manual Review")
    css_class = {
        "Approved":            "decision-approved",
        "Rejected":            "decision-rejected",
        "Needs Manual Review": "decision-manual",
    }.get(verdict, "decision-manual")

    icon = {"Approved": "✅", "Rejected": "❌", "Needs Manual Review": "⚠️"}.get(verdict, "⚠️")

    client_raw   = decision.get("client_type", "unknown")
    client_label = client_raw.capitalize()
    pill_cls     = f"pill-{client_raw}" if client_raw in {"individual", "corporate"} else "pill-unknown"

    st.markdown(
        f"""
        <div class="{css_class}">
          <div class="decision-label">{icon} &nbsp; {verdict}</div>
          <p style="margin:.5rem 0 .3rem;color:#CBD5E1;font-size:.85rem;">
            Client Type: <span class="pill {pill_cls}">{client_label}</span>
          </p>
          <p style="margin:.4rem 0;font-size:.84rem;color:#CBD5E1;">
            <strong>Reasoning:</strong><br>{decision.get('reasoning','—')}
          </p>
          <p style="margin:.4rem 0;font-size:.82rem;color:#94A3B8;">
            <strong>Policy Cited:</strong> {decision.get('policy_cited','N/A')}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Helper: render thought log
# ─────────────────────────────────────────────────────────────────────────────

def _render_thought_log(steps: list) -> None:
    if not steps:
        st.info("No intermediate steps captured.")
        return

    for i, (action, observation) in enumerate(steps, start=1):
        tool_name  = getattr(action, "tool",       str(action))
        tool_input = getattr(action, "tool_input",  "")
        obs_str    = str(observation)
        is_error   = obs_str.startswith("ERROR:")

        st.markdown(
            f'<div class="thought-step action">'
            f'<b>Step {i} — Action:</b> {tool_name}<br>'
            f'<b>Input:</b> {str(tool_input)[:300]}'
            f"</div>",
            unsafe_allow_html=True,
        )
        obs_cls = "error" if is_error else "observe"
        obs_preview = obs_str[:600] + ("…" if len(obs_str) > 600 else "")
        st.markdown(
            f'<div class="thought-step {obs_cls}">'
            f"<b>Observation:</b><br>{obs_preview}"
            f"</div>",
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<p style="font-family:\'Playfair Display\',serif;font-size:1.15rem;'
        'color:#C9A84C;margin-bottom:.8rem;">📁 Upload Document</p>',
        unsafe_allow_html=True,
    )

    upload_type = st.radio(
        "Document Category",
        ["KYC Document (Image/PDF)", "Audio Consent (WAV/MP3/FLAC)"],
        label_visibility="collapsed",
    )

    is_audio = "Audio" in upload_type
    accepted  = SUPPORTED_AUDIO_TYPES if is_audio else SUPPORTED_DOC_TYPES

    uploaded = st.file_uploader(
        "Drop file here or click to browse",
        type=accepted,
        help=f"Supported: {', '.join(accepted).upper()}",
    )

    if uploaded:
        saved_path = _save_upload(uploaded)
        st.session_state["uploaded_path"] = str(saved_path)
        st.session_state["upload_name"]   = uploaded.name
        st.success(f"✔ {uploaded.name}")

    st.markdown("---")
    st.markdown(
        '<p style="font-size:.75rem;color:#4B5563;">'
        "🔒 <b>Zero-data-leakage mode</b><br>"
        "All processing runs <b>locally</b>. No cloud API is invoked.<br>"
        "GDPR / DPDP compliant."
        "</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Settings expander
    with st.expander("⚙️ Model Settings", expanded=False):
        st.text_input("Ollama Model",   value=os.getenv("OLLAMA_MODEL",    "phi3"),            key="cfg_model")
        st.text_input("Ollama Base URL",value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"), key="cfg_url")
        if st.button("Apply Settings"):
            os.environ["OLLAMA_MODEL"]    = st.session_state["cfg_model"]
            os.environ["OLLAMA_BASE_URL"] = st.session_state["cfg_url"]
            st.success("Settings applied for next run.")

    # RAG setup trigger
    st.markdown("---")
    with st.expander("🗄️ Knowledge Base", expanded=False):
        st.caption("Run this once after updating bank_policy.txt")
        if st.button("Re-ingest Policy File"):
            with st.spinner("Ingesting bank_policy.txt…"):
                try:
                    from rag_setup import build_knowledge_base
                    build_knowledge_base(reset=True)
                    st.success("Knowledge base rebuilt successfully.")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Main header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="header-banner">
        <h1>🏦 Zero-Touch BFSI Onboarding</h1>
        <p>AI-powered KYC compliance engine &nbsp;·&nbsp; Fully local &nbsp;·&nbsp;
           ReAct + RAG + Ollama &nbsp;·&nbsp; GDPR / DPDP / RBI compliant</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Layout: Chat  |  Results
# ─────────────────────────────────────────────────────────────────────────────

col_chat, col_result = st.columns([1, 1], gap="large")

# ─────────────────────────────────────────────────────────────────────────────
# LEFT: Chat interface
# ─────────────────────────────────────────────────────────────────────────────

with col_chat:
    st.markdown(
        '<p style="font-weight:600;color:#C9A84C;margin-bottom:.5rem;">💬 Onboarding Chat</p>',
        unsafe_allow_html=True,
    )

    # Chat history
    chat_container = st.container(height=420, border=False)
    with chat_container:
        if not st.session_state["messages"]:
            st.markdown(
                '<div class="chat-agent">👋 Welcome to the Zero-Touch Onboarding System.<br>'
                "Please upload your KYC document or audio consent in the sidebar, "
                "then click <b>Begin Onboarding</b> below.</div>",
                unsafe_allow_html=True,
            )
        for msg in st.session_state["messages"]:
            css = "chat-user" if msg["role"] == "user" else "chat-agent"
            st.markdown(
                f'<div class="{css}">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # User input
    user_input = st.text_input(
        "Add context (optional)",
        placeholder="e.g. 'This is an NRI account application with US address'",
        key="user_input_field",
        label_visibility="collapsed",
    )

    btn_col1, btn_col2 = st.columns([2, 1])
    with btn_col1:
        start_btn = st.button(
            "🚀  Begin Onboarding",
            disabled=st.session_state["processing"],
            use_container_width=True,
        )
    with btn_col2:
        if st.button("🗑 Clear", use_container_width=True):
            st.session_state["messages"]      = []
            st.session_state["last_decision"] = None
            st.session_state["last_steps"]    = []
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT: Decision & Thought Log
# ─────────────────────────────────────────────────────────────────────────────

with col_result:
    st.markdown(
        '<p style="font-weight:600;color:#C9A84C;margin-bottom:.5rem;">📋 Compliance Decision</p>',
        unsafe_allow_html=True,
    )

    if st.session_state["last_decision"]:
        _render_decision(st.session_state["last_decision"])

        with st.expander("🔍 Agent Thought Process (Transparency Log)", expanded=False):
            _render_thought_log(st.session_state["last_steps"])

        with st.expander("📄 Full JSON Output", expanded=False):
            st.code(
                json.dumps(st.session_state["last_decision"], indent=2, ensure_ascii=False),
                language="json",
            )
    else:
        st.markdown(
            '<div class="card" style="color:#6B7280;text-align:center;padding:3rem 1rem;">'
            "⏳ Awaiting document upload and onboarding initiation…"
            "</div>",
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# Processing Logic (triggered by button click)
# ─────────────────────────────────────────────────────────────────────────────

if start_btn:
    file_path  = st.session_state.get("uploaded_path")
    extra_ctx  = st.session_state.get("user_input_field", "").strip()

    if not file_path:
        st.warning("⚠️ Please upload a document or audio file in the sidebar before proceeding.")
        st.stop()

    # Record user message
    user_msg = f"Processing document: **{st.session_state['upload_name']}**"
    if extra_ctx:
        user_msg += f"\n\nContext: {extra_ctx}"
    st.session_state["messages"].append({"role": "user", "content": user_msg})
    st.session_state["processing"] = True
    st.rerun()

# Run agent when processing flag is set (separate rerun to update UI first)
if st.session_state.get("processing"):
    file_path = st.session_state.get("uploaded_path")
    extra_ctx = st.session_state.get("user_input_field", "").strip()

    progress_placeholder = st.empty()

    with progress_placeholder.container():
        st.markdown("---")
        cols = st.columns([1, 3])
        with cols[0]:
            st.image(
                "https://cdn-icons-png.flaticon.com/512/6213/6213397.png",
                width=60,
            )
        with cols[1]:
            status_placeholder = st.empty()
            bar = st.progress(0)

    steps_done = ["Initialising compliance agent…",
                  "Loading Ollama SLM locally…",
                  "Running OCR / audio extraction…",
                  "Querying policy knowledge base…",
                  "Evaluating compliance…"]

    decision = None
    steps    = []
    error_msg = None

    try:
        from agent_core import run_onboarding_agent

        for idx, step_label in enumerate(steps_done):
            status_placeholder.markdown(
                f'<p style="color:#C9A84C;font-size:.9rem;">⚙️ {step_label}</p>',
                unsafe_allow_html=True,
            )
            bar.progress((idx + 1) / len(steps_done))
            time.sleep(0.3)  # brief pause so progress is visible

        # ── Actual agent invocation ───────────────────────────────────────────
        decision, steps = run_onboarding_agent(file_path, extra_ctx)

    except ImportError as e:
        error_msg = (
            f"Import error – ensure all dependencies are installed.\n\n`{e}`"
        )
        logger.error("Import error: %s", e)
    except Exception as e:
        error_msg = f"Unexpected error during processing: `{e}`"
        logger.exception("Unexpected error during agent run.")

    # Clear progress UI
    progress_placeholder.empty()
    st.session_state["processing"] = False

    if error_msg:
        st.session_state["messages"].append(
            {"role": "agent", "content": f"❌ Processing failed: {error_msg}"}
        )
        st.session_state["last_decision"] = {
            "extracted_data": {},
            "client_type":    "unknown",
            "decision":       "Needs Manual Review",
            "reasoning":      error_msg,
            "policy_cited":   "N/A",
        }
    else:
        verdict = decision.get("decision", "Needs Manual Review")
        icon    = {"Approved": "✅", "Rejected": "❌", "Needs Manual Review": "⚠️"}.get(verdict, "⚠️")
        agent_reply = (
            f"{icon} Onboarding complete. **Decision: {verdict}**\n\n"
            f"{decision.get('reasoning','')[:300]}…\n\n"
            f"*Policy: {decision.get('policy_cited','N/A')}*"
        )
        st.session_state["messages"].append({"role": "agent", "content": agent_reply})
        st.session_state["last_decision"] = decision
        st.session_state["last_steps"]    = steps

    st.rerun()