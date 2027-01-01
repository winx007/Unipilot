# Local University RAG corpus

This directory is intentionally not versioned with the application source. Add only university documents that you are authorized to process under `rag_documents/`, organized into the category folders configured in `../rag/config.py`. Keep student-specific records and filled forms out of shared repositories.

Build the matching FAISS index with `../pafiast-university-docs-faiss-vector-db-kaggle.ipynb`. The generated index, metadata, and embedding cache belong in `../pafiast_vector_db/` and are also local-only.
