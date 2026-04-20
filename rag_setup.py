"""
Module B: Knowledge Base – RAG Setup
Zero-Touch BFSI Client Onboarding System
-----------------------------------------
Run this script ONCE (or whenever bank_policy.txt changes) to:
  1. Read and chunk `bank_policy.txt`
  2. Embed chunks with a local HuggingFace model
  3. Persist embeddings into ChromaDB

Usage:
    python rag_setup.py [--policy-file PATH] [--reset]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Dependencies ──────────────────────────────────────────────────────────────
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except ImportError:
    sys.exit("chromadb is not installed. Run: pip install chromadb")

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    sys.exit("langchain is not installed. Run: pip install langchain")

try:
    from langchain_community.embeddings import HuggingFaceEmbeddings
except ImportError:
    sys.exit(
        "langchain-community is not installed. "
        "Run: pip install langchain-community sentence-transformers"
    )

# ── Constants (mirror tools.py) ───────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
COLLECTION_NAME    = os.getenv("CHROMA_COLLECTION",  "bank_policies")
EMBED_MODEL_NAME   = os.getenv("EMBED_MODEL",        "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_POLICY_FILE = "bank_policy.txt"

# Chunking parameters
CHUNK_SIZE    = 600     # characters per chunk
CHUNK_OVERLAP = 100     # overlap to preserve context at boundaries


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_policy_text(policy_file: str) -> str:
    """Read and validate bank_policy.txt."""
    path = Path(policy_file)
    if not path.exists():
        raise FileNotFoundError(
            f"Policy file '{policy_file}' not found.\n"
            "Create a 'bank_policy.txt' with your bank's onboarding rules."
        )
    text = path.read_text(encoding="utf-8").strip()
    if len(text) < 100:
        raise ValueError(
            f"Policy file '{policy_file}' is too short ({len(text)} chars). "
            "Ensure it contains substantial policy content."
        )
    logger.info("Loaded policy file '%s' – %d characters.", policy_file, len(text))
    return text


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks using RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    logger.info("Text split into %d chunks (size=%d, overlap=%d).", len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)
    return chunks


def get_or_create_collection(reset: bool = False) -> tuple:
    """Initialize ChromaDB client + collection. Optionally wipe existing data."""
    client = chromadb.PersistentClient(
        path=CHROMA_PERSIST_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            logger.info("Existing collection '%s' deleted (--reset flag).", COLLECTION_NAME)
        except Exception:
            pass  # collection may not exist yet

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    existing_count = collection.count()
    logger.info(
        "ChromaDB collection '%s' ready (existing docs: %d).",
        COLLECTION_NAME, existing_count,
    )
    return client, collection


def embed_and_store(
    chunks:     list[str],
    collection,
    source_file: str,
    batch_size:  int = 64,
) -> None:
    """Embed chunks and upsert into ChromaDB in batches."""
    logger.info("Loading embedding model '%s'…", EMBED_MODEL_NAME)
    embeddings_model = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    total = len(chunks)
    logger.info("Embedding %d chunks in batches of %d…", total, batch_size)

    for start in range(0, total, batch_size):
        batch_chunks = chunks[start : start + batch_size]
        batch_ids    = [f"chunk_{start + i}" for i in range(len(batch_chunks))]
        batch_metas  = [
            {"source": source_file, "chunk_id": start + i, "chunk_total": total}
            for i in range(len(batch_chunks))
        ]

        batch_embeddings = embeddings_model.embed_documents(batch_chunks)

        collection.upsert(
            ids=batch_ids,
            documents=batch_chunks,
            embeddings=batch_embeddings,
            metadatas=batch_metas,
        )
        logger.info(
            "  Batch %d–%d upserted (%d remaining).",
            start, start + len(batch_chunks) - 1, max(0, total - start - len(batch_chunks)),
        )

    logger.info(
        "✅  Ingestion complete. Collection '%s' now contains %d documents.",
        COLLECTION_NAME, collection.count(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main entry-point
# ─────────────────────────────────────────────────────────────────────────────

def build_knowledge_base(policy_file: str = DEFAULT_POLICY_FILE, reset: bool = False) -> None:
    """
    Full pipeline: load → chunk → embed → store.

    Args:
        policy_file: Path to the bank policy text file.
        reset:       If True, wipe the existing ChromaDB collection first.
    """
    logger.info("=== BFSI RAG Knowledge Base Setup ===")
    logger.info("Policy file    : %s", policy_file)
    logger.info("ChromaDB dir   : %s", CHROMA_PERSIST_DIR)
    logger.info("Collection     : %s", COLLECTION_NAME)
    logger.info("Embed model    : %s", EMBED_MODEL_NAME)
    logger.info("Reset flag     : %s", reset)
    logger.info("======================================")

    # Step 1 – Load
    text = load_policy_text(policy_file)

    # Step 2 – Chunk
    chunks = chunk_text(text)

    # Step 3 – Init DB
    _, collection = get_or_create_collection(reset=reset)

    # Warn if data already exists and not resetting
    if collection.count() > 0 and not reset:
        logger.warning(
            "Collection already has %d docs. Use --reset to rebuild from scratch. "
            "Upserting will overwrite existing chunk IDs.",
            collection.count(),
        )

    # Step 4 – Embed + store
    embed_and_store(chunks, collection, source_file=Path(policy_file).name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the BFSI RAG Knowledge Base.")
    parser.add_argument(
        "--policy-file",
        default=DEFAULT_POLICY_FILE,
        help=f"Path to bank policy text file (default: {DEFAULT_POLICY_FILE})",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the ChromaDB collection from scratch.",
    )
    args = parser.parse_args()

    try:
        build_knowledge_base(policy_file=args.policy_file, reset=args.reset)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Setup failed: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.exception("Unexpected error during setup: %s", e)
        sys.exit(1)