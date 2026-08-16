"""RAG knowledge base — Architecture component 3 (`tools/rag.py`).

Chunks and embeds three document sets into a persisted Chroma collection —
species profiles, protected-area descriptions, and SPNL/CABS/news incident
summaries — and exposes `rag_lookup(query)` for the orchestrating agent
(Stage 2), matching the ARCHITECTURE.md Tool 3 interface:
    rag_lookup(query) -> [{chunk, source, score}, ...]

Design notes:
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, run locally via
  Chroma's built-in SentenceTransformerEmbeddingFunction (keeps the whole
  stack free/offline per ARCHITECTURE.md's design decisions).
- `source` in every result is the document's repo-relative file path
  (e.g. `data/raw/species_profiles/aquila_heliaca.md`), so the agent can
  cite exactly which file a claim came from — required by ARCHITECTURE.md
  §1's source-traceability rule.
- Chunking is a simple paragraph-aggregating splitter (see `_chunk_text`),
  not a library (e.g. langchain's splitters), since the document set is
  small (~70 short-to-medium markdown/text files) and a hand-rolled
  splitter keeps the dependency footprint to just chromadb +
  sentence-transformers, matching the project's "hand-rolled over
  framework" preference (see ARCHITECTURE.md §5's ReAct-loop rationale,
  same reasoning applies here).
- Incident-report source text (`data/raw/threat_reports/source_text/*.txt`)
  is scraped HTML-to-text and carries a lot of site chrome (nav menus,
  login forms, share buttons, related-article teasers). `_clean_incident_text`
  strips it with one heuristic — keep only lines >= MIN_CONTENT_LINE_LEN
  characters — verified by hand against samples from every source domain
  in the corpus (spnl.org, CABS, NPR, Gulf News, Mongabay, France24, IFAW,
  EarthIsland, the961): real article paragraphs on these sites are long
  single-line blocks after HTML-to-text conversion, while nav/button/login
  chrome is short line-per-word/phrase. This is "light cleanup" per the
  task brief, not a general-purpose readability extractor — it under-trims
  in a few cases (e.g. related-article teaser paragraphs that happen to be
  long survive), which is an acceptable trade for a one-week project scope.
  Cleanup happens in-memory at ingest time; the original scraped files are
  left untouched as the traceability source of truth.

Usage:
    python tools/rag.py --build            # (re)build the Chroma index
    python tools/rag.py --query "what is the conservation status of the Egyptian vulture"
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

REPO_ROOT = Path(__file__).resolve().parent.parent

SPECIES_PROFILES_DIR = REPO_ROOT / "data" / "raw" / "species_profiles"
PROTECTED_AREA_DESC_DIR = REPO_ROOT / "data" / "raw" / "protected_areas" / "descriptions"
INCIDENT_SOURCE_DIR = REPO_ROOT / "data" / "raw" / "threat_reports" / "source_text"

CHROMA_DIR = REPO_ROOT / "data" / "chroma"
COLLECTION_NAME = "biodiversity_kb"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE_CHARS = 900
CHUNK_OVERLAP_CHARS = 150
MIN_CONTENT_LINE_LEN = 80  # incident-report cleanup threshold, see module docstring

DEFAULT_TOP_K = 5


def _clean_incident_text(text: str) -> str:
    """Drop scraped-site chrome, keeping only long (likely-real-content) lines."""
    lines = [line.strip() for line in text.splitlines()]
    kept = [line for line in lines if len(line) >= MIN_CONTENT_LINE_LEN]
    return "\n".join(kept)


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Split text into paragraphs, then greedily pack paragraphs into ~chunk_size chunks.

    Keeps paragraphs intact where possible (never splits mid-sentence unless a
    single paragraph alone exceeds chunk_size); each chunk after the first
    repeats the tail of the previous one (`overlap` chars) so a fact split
    across a chunk boundary isn't lost from both sides.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size or not current:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}" if tail else para
    if current:
        chunks.append(current)

    # A single paragraph longer than chunk_size passes through above unsplit
    # (better an oversized chunk than a mid-sentence cut); hard-split only if
    # it's egregiously large so embeddings don't choke on it.
    final: list[str] = []
    for chunk in chunks:
        if len(chunk) <= chunk_size * 3:
            final.append(chunk)
        else:
            for i in range(0, len(chunk), chunk_size):
                final.append(chunk[i : i + chunk_size])
    return final


def _iter_documents() -> list[tuple[str, str, str]]:
    """Yield (text, source_path, category) for every document across all three sets."""
    docs: list[tuple[str, str, str]] = []

    for path in sorted(SPECIES_PROFILES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append((text, str(path.relative_to(REPO_ROOT)), "species_profile"))

    for path in sorted(PROTECTED_AREA_DESC_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append((text, str(path.relative_to(REPO_ROOT)), "protected_area"))

    for path in sorted(INCIDENT_SOURCE_DIR.glob("*.txt")):
        text = _clean_incident_text(path.read_text(encoding="utf-8"))
        if text:
            docs.append((text, str(path.relative_to(REPO_ROOT)), "incident_summary"))

    return docs


def _get_embedding_function():
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME)


def build_index(persist_dir: Path = CHROMA_DIR, reset: bool = True) -> chromadb.Collection:
    """Chunk + embed all three document sets into a persisted Chroma collection."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass  # collection didn't exist yet — fine

    collection = client.get_or_create_collection(
        COLLECTION_NAME,
        embedding_function=_get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict] = []
    counts_by_category: dict[str, int] = {}

    for text, source, category in _iter_documents():
        chunks = _chunk_text(text)
        counts_by_category[category] = counts_by_category.get(category, 0) + 1
        for i, chunk in enumerate(chunks):
            ids.append(f"{source}::chunk{i}")
            texts.append(chunk)
            metadatas.append({"source": source, "category": category, "chunk_index": i})

    if ids:
        # Chroma's SentenceTransformer embedding call is happier batched than
        # handed thousands of chunks at once; this corpus is small enough
        # (~70 documents) that one batch of a few hundred chunks is fine.
        collection.add(ids=ids, documents=texts, metadatas=metadatas)

    print(f"Indexed {len(ids)} chunks from {sum(counts_by_category.values())} documents:")
    for category, count in sorted(counts_by_category.items()):
        print(f"  {category}: {count} documents")

    return collection


def _get_collection(persist_dir: Path = CHROMA_DIR) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_collection(COLLECTION_NAME, embedding_function=_get_embedding_function())


def rag_lookup(query: str, k: int = DEFAULT_TOP_K, persist_dir: Path = CHROMA_DIR) -> list[dict]:
    """Retrieve the top-k chunks most relevant to `query`.

    Returns [{chunk, source, score}, ...] per ARCHITECTURE.md Tool 3 —
    `source` is the repo-relative file path the chunk came from, `score` is
    cosine similarity in [-1, 1] (higher = more relevant; the collection is
    built with hnsw:space="cosine", so score = 1 - cosine_distance).
    """
    collection = _get_collection(persist_dir)
    results = collection.query(query_texts=[query], n_results=k)

    if not results["documents"] or not results["documents"][0]:
        return []

    return [
        {"chunk": doc, "source": meta["source"], "score": 1 - dist}
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", action="store_true", help="(Re)build the Chroma index from data/raw/")
    parser.add_argument("--query", default=None, help="Run a single rag_lookup query and print results")
    parser.add_argument("--k", type=int, default=DEFAULT_TOP_K, help="Number of results to return")
    args = parser.parse_args()

    if args.build:
        build_index()

    if args.query:
        for i, result in enumerate(rag_lookup(args.query, k=args.k), start=1):
            print(f"\n[{i}] score={result['score']:.3f} source={result['source']}")
            print(f"    {result['chunk'][:300]}{'...' if len(result['chunk']) > 300 else ''}")

    if not args.build and not args.query:
        parser.print_help()
