import logging
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from .config import TOP_K_MAP, CACHE_SIZE, USE_PARALLEL

logger = logging.getLogger(__name__)

def edit_distance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2+1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]

def correct_typos(query):
    if not query:
        return query
    words = query.split()
    corrected_words = []
    clinical_keywords = [
        "malaria", "typhoid", "tuberculosis", "hiv", "aids", "pneumonia", 
        "cholera", "diarrhea", "dehydration", "malnutrition", "measles", 
        "meningitis", "tetanus", "syphilis", "hepatitis", "anemia", 
        "hemorrhage", "resuscitation", "pre-eclampsia", "eclampsia", 
        "pregnancy", "antenatal", "postnatal", "neonatal", "newborn", 
        "infant", "child", "vaccine", "immunization"
    ]
    
    for w in words:
        w_clean = "".join(c for c in w if c.isalnum()).lower()
        if not w_clean or len(w_clean) < 4:
            corrected_words.append(w)
            continue
            
        if w_clean in clinical_keywords:
            corrected_words.append(w)
            continue
            
        best_match = None
        min_dist = 3  # Allow at most 2 edits
        for kw in clinical_keywords:
            dist = edit_distance(w_clean, kw)
            if dist < min_dist:
                min_dist = dist
                best_match = kw
                
        if best_match:
            corrected_words.append(best_match)
            logger.info(f"Typo corrected in query: '{w}' -> '{best_match}'")
        else:
            corrected_words.append(w)
            
    return " ".join(corrected_words)

# Simple LRU cache for hybrid retrieval results
_cache = OrderedDict()

def _cache_key(question, filters, mode):
    filters_tuple = tuple(sorted(filters.items())) if filters else ()
    return (question, filters_tuple, mode)

def _get_cached(key):
    return _cache.get(key)

def _set_cached(key, result):
    _cache[key] = result
    if len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)

def _try_retrieve(obj, query):
    """Call a retriever or vectorstore regardless of whether it uses invoke(), get_relevant_documents(), or similarity_search()."""
    if obj is None:
        return []

    for method_name in ("invoke", "get_relevant_documents", "_get_relevant_documents", "similarity_search"):
        method = getattr(obj, method_name, None)
        if callable(method):
            try:
                return method(query)
            except TypeError:
                try:
                    return method(query, k=4)
                except Exception:
                    return []
            except Exception:
                return []

    vectorstore = getattr(obj, "vectorstore", None)
    if vectorstore is not None:
        return _try_retrieve(vectorstore, query)

    return []


_BM25_CACHE = None
_BM25_SPLITS_LEN = 0


def _get_bm25_documents(query, documents, top_k):
    """Compute BM25 results directly from document text without depending on retriever APIs."""
    global _BM25_CACHE, _BM25_SPLITS_LEN
    if not documents or top_k <= 0:
        return []

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        logger.warning("rank_bm25 is not available; skipping BM25 retrieval")
        return []

    # Cache BM25 Okapi instance based on length of documents
    if _BM25_CACHE is None or _BM25_SPLITS_LEN != len(documents):
        texts = []
        valid_docs = []
        for doc in documents:
            content = str(getattr(doc, "page_content", "") or "").strip()
            if content:
                texts.append(content)
                valid_docs.append(doc)

        if not texts:
            return []

        tokenized_corpus = [text.lower().split() for text in texts]
        _BM25_CACHE = (BM25Okapi(tokenized_corpus), valid_docs)
        _BM25_SPLITS_LEN = len(documents)

    vectorizer, valid_docs = _BM25_CACHE
    query_tokens = query.lower().split()
    scores = vectorizer.get_scores(query_tokens)
    ranked_indices = sorted(range(len(valid_docs)), key=lambda idx: scores[idx], reverse=True)
    return [valid_docs[idx] for idx in ranked_indices[:top_k]]


def filter_documents_by_metadata(documents, filters):
    """
    Filters a list of documents based on a dict of metadata criteria.
    Example filters: {"disease": "Malaria", "source": "WHO"}
    """
    if not filters:
        return documents

    filtered = []
    for doc in documents:
        match = True
        for key, val in filters.items():
            if not val or val == "All":
                continue
            val_norm = str(val).strip().lower()
            doc_val = str(doc.metadata.get(key, "")).strip().lower()

            if doc_val == val_norm or val_norm in doc_val:
                continue

            if key == "country":
                # "africa" and "global" regional/global guidelines match specific country searches
                if doc_val in ("africa", "global") or doc_val == val_norm or val_norm in doc_val:
                    continue

            if key == "disease":
                content = str(getattr(doc, 'page_content', '') or '').lower()
                if val_norm in content:
                    continue

            match = False
            break

        if match:
            filtered.append(doc)

    return filtered


def _matches_filters(doc, active_filters):
    if not active_filters:
        return True
    for key, val in active_filters.items():
        if not val or val == "All":
            continue
        val_norm = str(val).strip().lower()
        doc_val = str(doc.metadata.get(key, "")).strip().lower()
        if doc_val == val_norm or val_norm in doc_val:
            continue
        if key == "country":
            # "africa" and "global" regional/global guidelines match specific country searches
            if doc_val in ("africa", "global") or doc_val == val_norm or val_norm in doc_val:
                continue
        if key == "disease":
            content = str(getattr(doc, 'page_content', '') or '').lower()
            if val_norm in content:
                continue
        return False
    return True


def _dedupe_documents(documents, top_k):
    try:
        top_k_int = int(top_k)
    except (TypeError, ValueError):
        top_k_int = 5

    seen = set()
    unique = []
    for doc in documents:
        content = str(getattr(doc, 'page_content', '') or '').strip()
        if not content or content in seen:
            continue
        seen.add(content)
        unique.append(doc)
        if len(unique) >= top_k_int:
            break
    return unique




def retrieve_hybrid_results(question, vectorstore, all_splits, filters=None, mode="balanced", **kwargs):
    """Hybrid retrieval using FAISS similarity search plus direct BM25 scoring over local chunks.
    Updated to use configurable TOP_K_MAP, optional parallel execution, and caching.
    """
    mode = str(mode or "balanced").strip().lower()
    # Determine k values from config
    semantic_k = TOP_K_MAP.get(mode, TOP_K_MAP.get("balanced")) * 3
    bm25_k = semantic_k
    result_k = TOP_K_MAP.get(mode, TOP_K_MAP.get("balanced"))

    if vectorstore is None:
        logger.warning("No vectorstore provided; returning empty results")
        return []

    # Retrieval: optionally parallel
    if USE_PARALLEL:
        with ThreadPoolExecutor(max_workers=2) as executor:
            faiss_future = executor.submit(_try_retrieve, vectorstore, question)
            bm25_future = executor.submit(_get_bm25_documents, question, all_splits, bm25_k)
            faiss_docs = faiss_future.result() or []
            bm25_docs = bm25_future.result() or []
    else:
        faiss_docs = _try_retrieve(vectorstore, question) or []
        bm25_docs = _get_bm25_documents(question, all_splits, bm25_k) or []

    candidates = faiss_docs + bm25_docs
    active_filters = {k: v for k, v in (filters or {}).items() if v and v != "All"}
    
    # Context-aware filter overrides: bypass disease filter if query targets specific clinical conditions
    q_lower = question.lower()
    clinical_keywords = [
        "malaria", "typhoid", "tyhpoid", "tb", "tuberculosis", "hiv", "aids", 
        "pneumonia", "cholera", "diarrhea", "dehydration", "malnutrition", 
        "sam", "mam", "measles", "meningitis", "tetanus", "syphilis", 
        "hepatitis", "anemia", "hemorrhage", "resuscitation", "pre-eclampsia", 
        "eclampsia", "bleeding", "pregnancy", "antenatal", "postnatal", 
        "neonatal", "newborn", "infant", "child", "vaccin", "bcg", "immunization"
    ]
    if any(kw in q_lower for kw in clinical_keywords):
        active_filters.pop("disease", None)
        
    if active_filters:
        candidates = [doc for doc in candidates if _matches_filters(doc, active_filters)]
        if not candidates:
            logger.warning(f"No documents match metadata filters: {active_filters}")
            return []

    # Deduplicate and limit results
    return _dedupe_documents(candidates, result_k)

