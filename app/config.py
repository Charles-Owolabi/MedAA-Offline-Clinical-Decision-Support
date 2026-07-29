# app/config.py
"""Configuration constants for MedAA application performance and model settings.
Centralizes tunable parameters for model selection, retrieval top‑k, cache size, and parallel execution.
"""

# Model defaults – can be overridden via UI selections.
DEFAULT_PROVIDER = "Local Ollama (Offline)"
DEFAULT_MODEL_NAME = "llama3.2"  # lightweight local model for fast response.
DEFAULT_OLLAMA_URL = "http://localhost:11434"

# Retrieval top‑k per performance mode (reduced values for sub‑second latency).
TOP_K_MAP = {
    "fast": 2,
    "balanced": 3,
    "deep": 5
}

# LRU cache size for hybrid retrieval results.
CACHE_SIZE = 128  # number of (question, filters) combos to cache.

# Parallel execution flag for hybrid search (FAISS + BM25).
USE_PARALLEL = True
