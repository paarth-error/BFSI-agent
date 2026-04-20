"""
Module A: Data Ingestion & Tool Creation
Zero-Touch BFSI Client Onboarding System
-----------------------------------------
Provides LangChain tools for:
  - OCR (image / PDF)
  - Audio transcription (local STT via faster-whisper)
  - RAG search against local ChromaDB policy store
"""

import logging
import os
from pathlib import Path
from typing import Optional

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── LangChain tool decorator ──────────────────────────────────────────────────
from langchain.tools import tool

# ── OCR / PDF extraction ──────────────────────────────────────────────────────
try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logger.warning("pytesseract / Pillow not installed – OCR from images unavailable.")

try:
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logger.warning("pdfplumber not installed – PDF text extraction unavailable.")

# ── Audio transcription ───────────────────────────────────────────────────────
try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    logger.warning("faster-whisper not installed – audio transcription unavailable.")

# ── ChromaDB / embeddings ─────────────────────────────────────────────────────
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Constants ─────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
COLLECTION_NAME    = os.getenv("CHROMA_COLLECTION",  "bank_policies")
EMBED_MODEL_NAME   = os.getenv("EMBED_MODEL",        "sentence-transformers/all-MiniLM-L6-v2")
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE",  "base")   # tiny | base | small | medium

# ── Lazy singletons ───────────────────────────────────────────────────────────
_whisper_model: Optional["WhisperModel"] = None
_embeddings:    Optional[HuggingFaceEmbeddings] = None
_chroma_client  = None
_chroma_col     = None


def _get_whisper() -> "WhisperModel":
    global _whisper_model
    if _whisper_model is None:
        if not WHISPER_AVAILABLE:
            raise RuntimeError("faster-whisper is not installed.")
        logger.info("Loading Whisper model '%s' (first run may download weights)…", WHISPER_MODEL_SIZE)
        _whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    return _whisper_model


def _get_chroma_collection():
    global _chroma_client, _chroma_col, _embeddings
    if _chroma_col is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME)
        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        _chroma_col = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_col, _embeddings


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 1 – OCR / PDF Text Extraction
# ─────────────────────────────────────────────────────────────────────────────

@tool
def ocr_extract_text(file_path: str) -> str:
    """
    Extract raw text from an image (JPG/PNG/TIFF) or PDF file.

    Args:
        file_path: Absolute or relative path to the document.

    Returns:
        Extracted text string, or an error message prefixed with 'ERROR:'.
    """
    path = Path(file_path)
    if not path.exists():
        return f"ERROR: File not found at path '{file_path}'. Please re-upload the document."

    suffix = path.suffix.lower()
    logger.info("OCR requested for '%s' (type: %s)", file_path, suffix)

    # ── PDF branch ────────────────────────────────────────────────────────────
    if suffix == ".pdf":
        if not PDF_AVAILABLE:
            return "ERROR: pdfplumber is not installed. Cannot process PDF files."
        try:
            pages_text: list[str] = []
            with pdfplumber.open(str(path)) as pdf:
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        pages_text.append(text.strip())
                    else:
                        logger.warning("Page %d of '%s' yielded no text (scanned?).", i + 1, file_path)

            if not pages_text:
                return (
                    "ERROR: Could not extract any text from the PDF. "
                    "The document may be a scanned image-only PDF. "
                    "Please re-upload a clearer or text-based PDF."
                )
            extracted = "\n\n".join(pages_text)
            logger.info("PDF extraction successful – %d chars extracted.", len(extracted))
            return extracted

        except Exception as exc:
            logger.exception("PDF extraction failed for '%s'.", file_path)
            return (
                f"ERROR: PDF extraction failed ({exc}). "
                "Please re-upload a clearer or uncorrupted document."
            )

    # ── Image branch ──────────────────────────────────────────────────────────
    if suffix in {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}:
        if not TESSERACT_AVAILABLE:
            return "ERROR: pytesseract / Pillow is not installed. Cannot process image files."
        try:
            img = Image.open(str(path))
            # Upscale tiny images for better OCR accuracy
            w, h = img.size
            if w < 1000 or h < 1000:
                scale = max(1000 / w, 1000 / h)
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

            extracted = pytesseract.image_to_string(img, lang="eng")
            extracted = extracted.strip()

            if len(extracted) < 20:
                return (
                    "ERROR: OCR returned very little text (possible blurry/low-quality image). "
                    "Please re-upload a clearer image."
                )
            logger.info("Image OCR successful – %d chars extracted.", len(extracted))
            return extracted

        except pytesseract.TesseractNotFoundError:
            return (
                "ERROR: Tesseract OCR engine is not installed on this machine. "
                "Install it via: sudo apt install tesseract-ocr"
            )
        except Exception as exc:
            logger.exception("Image OCR failed for '%s'.", file_path)
            return (
                f"ERROR: OCR failed ({exc}). "
                "Please re-upload a clearer image."
            )

    return (
        f"ERROR: Unsupported file type '{suffix}'. "
        "Supported types: PDF, JPG, JPEG, PNG, TIFF, BMP, WEBP."
    )


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 2 – Audio Transcription
# ─────────────────────────────────────────────────────────────────────────────

@tool
def transcribe_audio(file_path: str) -> str:
    """
    Transcribe a local audio file (WAV/MP3/FLAC/OGG) to text using faster-whisper.

    Args:
        file_path: Absolute or relative path to the audio file.

    Returns:
        Full transcription string, or an error message prefixed with 'ERROR:'.
    """
    path = Path(file_path)
    if not path.exists():
        return f"ERROR: Audio file not found at '{file_path}'. Please re-upload."

    suffix = path.suffix.lower()
    supported = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"}
    if suffix not in supported:
        return f"ERROR: Unsupported audio format '{suffix}'. Supported: {supported}"

    logger.info("Audio transcription requested for '%s'.", file_path)
    try:
        model = _get_whisper()
        segments, info = model.transcribe(str(path), beam_size=5)
        full_text = " ".join(seg.text.strip() for seg in segments)

        if not full_text.strip():
            return (
                "ERROR: Transcription returned empty text. "
                "Ensure the audio contains clear speech and re-upload."
            )

        logger.info(
            "Transcription complete – lang=%s, duration=%.1fs, chars=%d.",
            info.language, info.duration, len(full_text),
        )
        return full_text.strip()

    except Exception as exc:
        logger.exception("Audio transcription failed for '%s'.", file_path)
        return (
            f"ERROR: Transcription failed ({exc}). "
            "Please re-upload a clear audio file."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 3 – RAG Policy Search
# ─────────────────────────────────────────────────────────────────────────────

@tool
def rag_policy_search(query: str, n_results: int = 4) -> str:
    """
    Search the local ChromaDB vector store for bank onboarding policies
    relevant to the given query.

    Args:
        query:     Natural-language query about an onboarding policy or rule.
        n_results: Number of top policy chunks to return (default 4).

    Returns:
        Concatenated relevant policy excerpts with source metadata,
        or an error message prefixed with 'ERROR:'.
    """
    if not query or not query.strip():
        return "ERROR: Query string is empty. Provide a relevant search term."

    logger.info("RAG policy search – query: '%s'", query[:120])
    try:
        col, embeddings = _get_chroma_collection()

        # Check collection is populated
        if col.count() == 0:
            return (
                "ERROR: Policy knowledge base is empty. "
                "Run `python rag_setup.py` to ingest bank_policy.txt first."
            )

        query_vec = embeddings.embed_query(query)
        results   = col.query(
            query_embeddings=[query_vec],
            n_results=min(n_results, col.count()),
            include=["documents", "metadatas", "distances"],
        )

        docs      = results.get("documents",  [[]])[0]
        metas     = results.get("metadatas",  [[]])[0]
        distances = results.get("distances",  [[]])[0]

        if not docs:
            return "No relevant policies found for the given query."

        chunks: list[str] = []
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
            source   = meta.get("source",   "bank_policy.txt")
            chunk_id = meta.get("chunk_id", i)
            score    = round(1 - dist, 4)          # cosine similarity
            chunks.append(
                f"[Policy Chunk {i} | source={source} | chunk_id={chunk_id} | relevance={score}]\n"
                f"{doc.strip()}"
            )

        output = "\n\n---\n\n".join(chunks)
        logger.info("RAG returned %d chunks for query.", len(chunks))
        return output

    except Exception as exc:
        logger.exception("RAG search failed.")
        return (
            f"ERROR: Policy search failed ({exc}). "
            "Ensure ChromaDB is accessible and bank_policy.txt has been ingested."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Public tool registry (imported by agent_core.py)
# ─────────────────────────────────────────────────────────────────────────────

ALL_TOOLS = [ocr_extract_text, transcribe_audio, rag_policy_search]