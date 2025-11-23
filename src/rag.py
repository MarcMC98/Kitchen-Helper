from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from .config import (
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL, RAG_MODEL,
    EMBED_MODEL, CHROMA_DIR, TOP_K
)
from .prompts import system_prompt, user_prompt


def get_clients():
    llm_client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=OPENROUTER_API_KEY,
    )
    embedder = SentenceTransformer(EMBED_MODEL)

    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(allow_reset=True)
    )
    return llm_client, embedder, chroma_client


def reset_collection(chroma_client):
    try:
        chroma_client.delete_collection("recipes_collection")
    except Exception:
        pass
    return chroma_client.get_or_create_collection("recipes_collection")


def index_chunks(chunks: List, embedder: SentenceTransformer, chroma_client):
    collection = chroma_client.get_or_create_collection("recipes_collection")

    texts = [c.page_content for c in chunks]
    metas = [c.metadata for c in chunks]

    ids = [f"chunk_{i}" for i in range(len(texts))]

    embeddings = embedder.encode(texts, normalize_embeddings=True).tolist()

    # Always re-add everything after reset; on reindex we skip duplicates
    existing = set()
    try:
        existing = set(collection.get(include=[])["ids"])
    except Exception:
        pass

    add_texts, add_metas, add_ids, add_embs = [], [], [], []
    for t, m, i, e in zip(texts, metas, ids, embeddings):
        if i not in existing and t:
            add_texts.append(t)
            add_metas.append(m)
            add_ids.append(i)
            add_embs.append(e)

    if not add_texts:
        print("No new chunks to index.")
        return collection

    collection.add(
        ids=add_ids,
        documents=add_texts,
        metadatas=add_metas,
        embeddings=add_embs
    )

    print(f"Indexed new vectors: {len(add_ids)} | Total: {collection.count()}")
    return collection


def retrieve(query: str, embedder: SentenceTransformer, collection, k: int = TOP_K):
    q_emb = embedder.encode([query], normalize_embeddings=True)[0].tolist()

    res = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    hits = []
    for doc, meta, dist in zip(docs, metas, dists):
        hits.append({"text": doc, "meta": meta or {}, "distance": float(dist)})

    return hits


def format_context(hits: List[Dict[str, Any]]) -> str:
    lines = []
    for i, h in enumerate(hits, start=1):
        src = h["meta"].get("source", "unknown")
        cidx = h["meta"].get("chunk_index", "?")
        lines.append(f"[{i}] source: {src} (chunk {cidx})\n{h['text']}")
    return "\n\n".join(lines)


def answer(llm_client: OpenAI, context: str, query: str):
    if not context.strip():
        return "I don't know from the provided recipes."

    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": user_prompt(context, query)}
    ]

    res = llm_client.chat.completions.create(
        model=RAG_MODEL,
        messages=messages,
        temperature=0.2
    )
    return res.choices[0].message.content
