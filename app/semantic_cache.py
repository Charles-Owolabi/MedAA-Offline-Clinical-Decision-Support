import os
import json
import logging
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_PATH = os.path.join(BASE_DIR, "embeddings", "rag_cache.json")

def dot_product(v1, v2):
    return sum(x * y for x, y in zip(v1, v2))

def magnitude(v):
    return sum(x * x for x in v) ** 0.5

def cosine_similarity(v1, v2):
    mag1 = magnitude(v1)
    mag2 = magnitude(v2)
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot_product(v1, v2) / (mag1 * mag2)

def load_cache():
    if not os.path.exists(CACHE_PATH):
        return []
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load semantic cache: {e}")
        return []

def save_cache(cache_data):
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to save semantic cache: {e}")

def get_semantic_cache_response(query, embeddings_model, threshold=0.68):
    """
    Computes query embedding and checks for a semantic match in the cache.
    Returns: (answer_string, list_of_LangChain_Documents) or (None, None)
    """
    cache_entries = load_cache()
    if not cache_entries:
        return None, None

    try:
        # Generate embedding for the new query
        query_vector = embeddings_model.embed_query(query)
    except Exception as e:
        logger.error(f"Failed to embed query for cache check: {e}")
        return None, None

    best_score = -1.0
    best_entry = None

    for entry in cache_entries:
        cached_vector = entry.get("embedding")
        if not cached_vector:
            continue
        score = cosine_similarity(query_vector, cached_vector)
        if score > best_score:
            best_score = score
            best_entry = entry

    if best_score >= threshold and best_entry:
        logger.info(f"🚀 Semantic cache HIT! Similarity: {best_score:.4f} for query: '{query}' matching '{best_entry['query']}'")
        
        # Reconstruct LangChain Document objects from cached sources
        docs = []
        for src_meta in best_entry.get("sources", []):
            docs.append(Document(
                page_content="",
                metadata={
                    "source": src_meta.get("source", "Unknown"),
                    "page": src_meta.get("page", 1) - 1,
                    "disease": src_meta.get("disease", "General")
                }
            ))
        return best_entry["answer"], docs

    logger.info(f"Semantic cache MISS. Best similarity: {best_score:.4f}")
    return None, None

def add_to_semantic_cache(query, embedding, answer, docs):
    """
    Adds a new generation result to the semantic cache.
    """
    cache_entries = load_cache()
    
    # Format sources metadata for saving
    sources_meta = []
    for doc in docs:
        sources_meta.append({
            "source": os.path.basename(doc.metadata.get("source", "Unknown")),
            "page": int(doc.metadata.get("page", 0)) + 1,
            "disease": doc.metadata.get("disease", "General")
        })

    cache_entries.append({
        "query": query,
        "embedding": embedding,
        "answer": answer,
        "sources": sources_meta
    })
    save_cache(cache_entries)
    logger.info(f"Saved new query to semantic cache: '{query}'")
