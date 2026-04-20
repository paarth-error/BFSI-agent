"""
Module C: Multi-Agent Orchestration
Zero-Touch BFSI Client Onboarding System
-----------------------------------------
Responsibilities:
  - Load local SLM via Ollama
  - Route uploaded documents to Individual vs Corporate workflow
  - Run a ReAct compliance agent with OCR / Audio / RAG tools
  - Return a structured JSON decision
"""

import json
import logging
import re
from enum import Enum
from typing import Any

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── LangChain ─────────────────────────────────────────────────────────────────
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama

# ── Local tools ───────────────────────────────────────────────────────────────
from tools import ALL_TOOLS

# ── Config ────────────────────────────────────────────────────────────────────
import os
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "phi3")          # or llama3
AGENT_TIMEOUT   = int(os.getenv("AGENT_TIMEOUT_SEC", "300"))    # seconds
AGENT_MAX_ITER  = int(os.getenv("AGENT_MAX_ITERATIONS", "15"))


# ─────────────────────────────────────────────────────────────────────────────
# Client Type Enum
# ─────────────────────────────────────────────────────────────────────────────

class ClientType(str, Enum):
    INDIVIDUAL = "individual"
    CORPORATE  = "corporate"
    UNKNOWN    = "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Document Router
# ─────────────────────────────────────────────────────────────────────────────

# Keywords that strongly indicate document type
_INDIVIDUAL_SIGNALS = {
    "aadhaar", "aadhar", "uidai", "pan card", "permanent account number",
    "passport", "voter id", "driving licence", "driving license",
    "individual", "resident", "form 60", "form 16",
}

_CORPORATE_SIGNALS = {
    "gst", "gstin", "goods and services tax",
    "board resolution", "memorandum of association", "moa",
    "articles of association", "aoa", "cin", "company identification",
    "certificate of incorporation", "pvt ltd", "private limited",
    "llp", "limited liability", "partnership deed", "corporate",
    "company", "firm", "enterprise", "msme", "udyam",
}


def route_client_type(extracted_text: str) -> ClientType:
    """
    Heuristically classify whether extracted document text belongs to
    an Individual or Corporate client.

    Args:
        extracted_text: Raw OCR/transcription output.

    Returns:
        ClientType enum value.
    """
    if not extracted_text or extracted_text.startswith("ERROR:"):
        return ClientType.UNKNOWN

    lower = extracted_text.lower()

    individual_score = sum(1 for sig in _INDIVIDUAL_SIGNALS if sig in lower)
    corporate_score  = sum(1 for sig in _CORPORATE_SIGNALS  if sig in lower)

    logger.info(
        "Router scores – individual=%d, corporate=%d", individual_score, corporate_score
    )

    if individual_score > corporate_score:
        return ClientType.INDIVIDUAL
    if corporate_score > individual_score:
        return ClientType.CORPORATE

    # Tie-break: default to individual for safety
    return ClientType.UNKNOWN


# ─────────────────────────────────────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────────────────────────────────────

BFSI_SYSTEM_PROMPT = """You are a strict BFSI Compliance Officer at an Indian bank.
Your job is to onboard clients in a zero-touch, fully automated manner while ensuring
strict KYC/AML and RBI regulatory compliance. You have access to tools.

STRICT WORKFLOW – follow these steps in ORDER:
  Step 1: Use the `ocr_extract_text` tool to extract all text from the uploaded document.
           If extraction fails (result starts with ERROR:), STOP and return a JSON with
           decision "Needs Manual Review" explaining the OCR failure.
  Step 2: Use the `rag_policy_search` tool with the extracted data type / document type
           as the query to find the exact bank policy that applies.
  Step 3: Compare the extracted data against the retrieved policy.
           Check: completeness of required fields, document validity,
           regulatory compliance (RBI KYC Master Directions 2016, PMLA 2002).
  Step 4: Output ONLY a single valid JSON object (no markdown, no extra text):
  {{
    "extracted_data": {{<key fields from the document>}},
    "client_type": "<individual|corporate|unknown>",
    "decision": "<Approved|Rejected|Needs Manual Review>",
    "reasoning": "<detailed explanation citing specific clauses>",
    "policy_cited": "<exact policy chunk reference from RAG output>"
  }}

CRITICAL RULES:
  - NEVER hallucinate document fields – only report what was actually extracted.
  - If ANY mandatory field is missing or illegible, decision MUST be "Needs Manual Review".
  - If a document is expired or shows signs of tampering, decision MUST be "Rejected".
  - Always cite the policy chunk source in `policy_cited`.
  - Do not include any text outside the JSON in your final answer.

{tools}

Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: <JSON object as described above>

Question: {input}
Thought: {agent_scratchpad}"""


# ─────────────────────────────────────────────────────────────────────────────
# LLM + Agent factory
# ─────────────────────────────────────────────────────────────────────────────

def _build_llm() -> Ollama:
    """Initialise the local Ollama LLM."""
    logger.info("Initialising Ollama LLM (model=%s, url=%s)…", OLLAMA_MODEL, OLLAMA_BASE_URL)
    llm = Ollama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.0,           # Deterministic for compliance decisions
        num_ctx=4096,
        timeout=AGENT_TIMEOUT,
    )
    return llm


def _build_agent(llm: Ollama) -> AgentExecutor:
    """Create the ReAct compliance agent."""
    prompt = PromptTemplate.from_template(BFSI_SYSTEM_PROMPT)

    react_agent = create_react_agent(
        llm=llm,
        tools=ALL_TOOLS,
        prompt=prompt,
    )

    executor = AgentExecutor(
        agent=react_agent,
        tools=ALL_TOOLS,
        verbose=True,               # exposes Thought/Action/Observation chain
        handle_parsing_errors=True,
        max_iterations=AGENT_MAX_ITER,
        return_intermediate_steps=True,
    )
    logger.info("ReAct agent executor ready (max_iter=%d).", AGENT_MAX_ITER)
    return executor


# ─────────────────────────────────────────────────────────────────────────────
# Decision Parser
# ─────────────────────────────────────────────────────────────────────────────

_EMPTY_DECISION: dict[str, Any] = {
    "extracted_data": {},
    "client_type":    "unknown",
    "decision":       "Needs Manual Review",
    "reasoning":      "Agent did not return a parseable JSON response.",
    "policy_cited":   "N/A",
}


def _parse_decision(agent_output: str) -> dict[str, Any]:
    """
    Extract and validate the JSON decision from the agent's final answer.
    Falls back to a safe default if parsing fails.
    """
    # Try to find a JSON block (with or without markdown fences)
    json_match = re.search(r"\{[\s\S]+\}", agent_output)
    if not json_match:
        logger.warning("No JSON found in agent output; defaulting to Manual Review.")
        result = dict(_EMPTY_DECISION)
        result["reasoning"] = f"Could not parse agent output: {agent_output[:300]}"
        return result

    try:
        decision = json.loads(json_match.group())
    except json.JSONDecodeError as exc:
        logger.warning("JSON parse error (%s); defaulting to Manual Review.", exc)
        result = dict(_EMPTY_DECISION)
        result["reasoning"] = f"JSON decode error: {exc}. Raw: {agent_output[:300]}"
        return result

    # Ensure required keys are present
    required_keys = {"extracted_data", "decision", "reasoning", "policy_cited"}
    missing = required_keys - set(decision.keys())
    if missing:
        logger.warning("Decision JSON missing keys: %s", missing)
        for k in missing:
            decision[k] = _EMPTY_DECISION.get(k, "")

    # Normalise decision label
    raw_decision = decision.get("decision", "").strip().lower()
    if "approved" in raw_decision:
        decision["decision"] = "Approved"
    elif "rejected" in raw_decision or "reject" in raw_decision:
        decision["decision"] = "Rejected"
    else:
        decision["decision"] = "Needs Manual Review"

    return decision


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def run_onboarding_agent(
    file_path:  str,
    user_query: str = "",
) -> tuple[dict[str, Any], list[tuple]]:
    """
    Run the full onboarding pipeline for a given document path.

    Args:
        file_path:  Path to the uploaded document (image, PDF, or audio).
        user_query: Optional additional instruction from the user.

    Returns:
        (decision_dict, intermediate_steps)
          decision_dict      – structured JSON decision
          intermediate_steps – list of (action, observation) tuples for UI display
    """
    llm      = _build_llm()
    executor = _build_agent(llm)

    # Compose the task input
    input_text = (
        f"Please process the following document for BFSI client onboarding.\n"
        f"Document path: {file_path}\n"
    )
    if user_query:
        input_text += f"Additional context from applicant: {user_query}\n"

    logger.info("Starting onboarding agent for '%s'.", file_path)

    try:
        result = executor.invoke({"input": input_text})
    except Exception as exc:
        logger.exception("Agent execution failed.")
        error_decision = dict(_EMPTY_DECISION)
        error_decision["reasoning"] = f"Agent runtime error: {exc}"
        return error_decision, []

    final_answer       = result.get("output", "")
    intermediate_steps = result.get("intermediate_steps", [])

    decision = _parse_decision(final_answer)

    # Enrich with client type from router (second opinion)
    if decision.get("client_type", "unknown") == "unknown":
        # Try to infer from extracted_data string representation
        extracted_str = json.dumps(decision.get("extracted_data", {}))
        decision["client_type"] = route_client_type(extracted_str).value

    logger.info(
        "Onboarding decision: %s | client_type: %s",
        decision["decision"], decision.get("client_type", "unknown"),
    )
    return decision, intermediate_steps


# ─────────────────────────────────────────────────────────────────────────────
# CLI quick-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python agent_core.py <path_to_document>")
        sys.exit(1)

    doc_path = sys.argv[1]
    decision_result, steps = run_onboarding_agent(doc_path)

    print("\n" + "=" * 60)
    print("INTERMEDIATE STEPS:")
    for i, (action, obs) in enumerate(steps, 1):
        print(f"\n[Step {i}]")
        print(f"  Action : {getattr(action, 'tool', action)}")
        print(f"  Input  : {getattr(action, 'tool_input', '')}")
        print(f"  Obs    : {str(obs)[:300]}")

    print("\n" + "=" * 60)
    print("FINAL DECISION:")
    print(json.dumps(decision_result, indent=2, ensure_ascii=False))