Hybrid Summarization Project (Option C)
This scaffold includes chunking for large documents and Arabic support via multilingual models.

How to run:
- Install Docker & Docker Compose
- From repo root: docker compose up --build
- Open http://localhost:8000

Notes:
- The bert_service uses google/mt5-small for multilingual summarization, which can handle Arabic text.
- The CNN and RNN services use multilingual sentence-transformers models to support Arabic keywords and embeddings.
- For long documents, the bert_service chunks text by ~1000 characters and summarizes each chunk, then produces a final summary.
