from typing import List, Dict

from .config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
from .ingest import load_documents, chunk_documents
from .rag import get_clients, index_chunks, retrieve, format_context, answer, reset_collection


def build_index(embedder, chroma_client):
    print("Loading recipe documents...")
    docs = load_documents(DATA_DIR)
    print(f"Loaded {len(docs)} docs.")

    print("Chunking recipes...")
    chunks = chunk_documents(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Created {len(chunks)} chunks.")

    print("Indexing to Chroma...")
    collection = index_chunks(chunks, embedder, chroma_client)
    return collection


def run_cli():
    llm_client, embedder, chroma_client = get_clients()
    collection = build_index(embedder, chroma_client)

    last_hits: List[Dict] = []

    print("\nKitchen Helper ready.")
    print("Commands:")
    print("  :reindex   -> rescan data dir and index new chunks")
    print("  :reset     -> delete index and rebuild from scratch")
    print("  :sources   -> show sources for last answer")
    print("  exit       -> quit\n")

    while True:
        q = input("> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        if q == ":reindex":
            collection = build_index(embedder, chroma_client)
            continue

        if q == ":reset":
            print("Resetting collection and rebuilding...")
            reset_collection(chroma_client)
            collection = build_index(embedder, chroma_client)
            continue

        if q == ":sources":
            if not last_hits:
                print("No retrieval yet.")
            else:
                for h in last_hits:
                    m = h["meta"]
                    print(f"- {m.get('source')} chunk={m.get('chunk_index')} dist={h['distance']:.4f}")
            continue

        last_hits = retrieve(q, embedder, collection, k=TOP_K)
        context = format_context(last_hits)
        ans = answer(llm_client, context, q)

        print("\n---- Answer ----")
        print(ans)
        print("---------------\n")
