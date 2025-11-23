# Kitchen Helper (Simple RAG)

Minimal recipe RAG assistant:
- Loads recipes from `data/`
- Chunks with LangChain splitter
- Stores embeddings in ChromaDB
- Retrieves top_k chunks
- Answers only from context

## Run
```bash
pip install -r requirements.txt
python -m src
