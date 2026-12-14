"""
This is a complete RAG pipeline over the Sherlock Holmes corpus in this file. 
Pipeline:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence:
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
client = OpenAI()


qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY"),
)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:

    documents = []

    # Find all text files
    files = sorted(corpus_dir.glob("*.txt"))

    print(f"Corpus path: {corpus_dir.resolve()}")
    print(f"Files discovered: {len(files)}")

    for file_path in files:

        # Read file content
        text = file_path.read_text(encoding="utf-8")

        # Extract title
        lines = text.splitlines()

        title = next(
            (line.strip() for line in lines if line.strip()),
            file_path.stem
        )

        # Store document
        documents.append({
            "source": file_path.name,
            "title": title,
            "text": text
        })

        print(f"Loaded: {file_path.name}")

    return documents   

# ─── Step 2: Chunk each document ────────────────────────────────────────

def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into smaller chunks.

    Each chunk contains: source, title, section, text.
    """

    chunks = []

    # Get document details
    source = doc["source"]
    title = doc["title"]
    text = doc["text"]

    # Split document into paragraphs
    paragraphs = [
        p.strip() for p in text.split("\n\n") if p.strip()
    ]

    current_chunk = ""
    current_section = title

    for paragraph in paragraphs:

        # Heuristic section-header detection:
        # Short lines without terminal punctuation are treated as headings
        lines = paragraph.splitlines()

        if len(paragraph) < 100 and not paragraph.endswith((".", "?", "!", ":")):
            current_section = paragraph.strip()

        # Check whether adding the paragraph exceeds the target size
        if len(current_chunk) + len(paragraph) > TARGET_CHUNK_SIZE:

            # Save the existing chunk
            if current_chunk.strip():
                chunks.append({
                    "source": source,
                    "title": title,
                    "section": current_section,
                    "text": current_chunk.strip()
                })

            # Start a new chunk
            current_chunk = paragraph

        else:
            # Add paragraph to current chunk
            if current_chunk:
                current_chunk += "\n\n" + paragraph
            else:
                current_chunk = paragraph

    # Save the final remaining chunk
    if current_chunk.strip():
        chunks.append({
            "source": source,
            "title": title,
            "section": current_section,
            "text": current_chunk.strip()
        })

    return chunks



# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors (same order as inputs).
    """

    # Handle empty input
    if not texts:
        return []

    # Generate embeddings using OpenAI
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    # Extract embedding vectors in the same order as inputs
    embeddings = [item.embedding for item in response.data]

    return embeddings

# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create (or recreate) the Qdrant collection."""

    qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )

    print(f"Qdrant collection '{COLLECTION_NAME}' created successfully.")

# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert into Qdrant."""

    # Handle empty input
    if not chunks:
        print("No chunks available for ingestion.")
        return

    # Extract text from each chunk
    texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings
    embeddings = embed_texts(texts)

    # Build Qdrant PointStruct objects
    points = []

    for chunk, embedding in zip(chunks, embeddings):
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload=chunk
        )
        points.append(point)

    # Upload points into Qdrant
    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"Successfully ingested {len(points)} chunks into Qdrant.")


# ─── Step 6: Retrieve ───────────────────────────────────────────────────



def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve top-k relevant chunks from Qdrant."""

    # Handle empty query
    if not query.strip():
        return []

    # Generate query embedding
    query_vector = embed_texts([query])[0]

    # Search Qdrant using the newer query_points API
    search_results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True
    )

    # Extract payload and similarity score
    retrieved_chunks = []

    for result in search_results.points:

        chunk = result.payload.copy()
        chunk["score"] = result.score

        retrieved_chunks.append(chunk)

    return retrieved_chunks


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""

def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call LLM, return result."""

    # Start measuring response time
    start_time = time.time()

    # Step 1: Retrieve top-k relevant chunks
    retrieved_chunks = retrieve(question, k=k)

    # Step 2: Format retrieved chunks into context
    context_parts = []

    for chunk in retrieved_chunks:
        source_info = (
            f"[Source: {chunk['title']} — {chunk['section']}]"
        )

        context_parts.append(
            f"{source_info}\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    # Step 3: Prepare system prompt
    system_message = SYSTEM_PROMPT

    # Step 4: Prepare user message with context and question
    user_message = f"""
Use the following retrieved context to answer the question.

CONTEXT:
{context}

QUESTION:
{question}

Provide an accurate answer based only on the retrieved context.
If the context does not contain enough information, clearly state
that the answer cannot be determined from the available documents.
"""

    # Step 5: Call OpenAI Chat Completions API
    
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ],
        temperature=0
    )

    # Extract generated answer
    generated_answer = response.choices[0].message.content

    # Step 6: Prepare citations
    citations = [
        {
            "source": chunk["source"],
            "title": chunk["title"],
            "section": chunk["section"],
            "score": chunk["score"]
        }
        for chunk in retrieved_chunks
    ]

    # Step 7: Calculate latency
    latency_ms = (time.time() - start_time) * 1000

    # Step 8: Return complete result
    return {
        "question": question,
        "answer": generated_answer,
        "citations": citations,
        "latency_ms": round(latency_ms, 2)
    }



# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
