import os
import pickle
import logging
import json

logger = logging.getLogger(__name__)

# Directory Constants
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PDF_DIR = os.path.join(DATA_DIR, "pdfs")
EMBEDDING_DIR = os.path.join(BASE_DIR, "embeddings")
INDEX_PATH = os.path.join(EMBEDDING_DIR, "faiss_index")
DOCS_PATH = os.path.join(EMBEDDING_DIR, "docs.pkl")

# Initialize directories
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(EMBEDDING_DIR, exist_ok=True)

_embeddings = None

def get_huggingface_embeddings():
    """Initializes local BGE-small embeddings running on CPU."""
    global _embeddings
    if _embeddings is None:
        logger.info("Initializing local BGE-small embeddings...")
        from langchain_community.embeddings import HuggingFaceEmbeddings
        _embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    return _embeddings

def parse_filename_metadata(filename):
    """
    Extracts metadata from filename matching convention:
    Source_Disease_Country_Section_Version.pdf
    Example: WHO_Malaria_Nigeria_Diagnosis_2025.pdf
    """
    base = os.path.splitext(filename)[0]
    parts = base.split("_")
    
    metadata = {
        "source": "Unknown",
        "disease": "General",
        "country": "Africa",
        "section": "General Guidance",
        "guideline_version": "2025"
    }
    
    if len(parts) >= 5:
        metadata["source"] = parts[0]
        metadata["disease"] = parts[1]
        metadata["country"] = parts[2]
        metadata["section"] = parts[3]
        metadata["guideline_version"] = parts[4]
    else:
        # Fallback keyword matching for non-standard filenames
        fn_lower = filename.lower()
        
        # 1. Parse Source
        if "who" in fn_lower:
            metadata["source"] = "WHO"
        elif "fmoh" in fn_lower:
            metadata["source"] = "FMOH"
        elif "unicef" in fn_lower:
            metadata["source"] = "UNICEF"
        elif len(parts) >= 1:
            metadata["source"] = parts[0]
            
        # 2. Parse Disease
        if "hiv" in fn_lower:
            metadata["disease"] = "HIV"
        elif "malaria" in fn_lower:
            metadata["disease"] = "Malaria"
        elif "hepatitis" in fn_lower:
            metadata["disease"] = "Hepatitis"
        elif "maternal" in fn_lower or "newborn" in fn_lower or "postnatal" in fn_lower:
            metadata["disease"] = "Maternal Health"
        elif "imci" in fn_lower or "child" in fn_lower or "pediatric" in fn_lower or "neonatal" in fn_lower:
            metadata["disease"] = "Child Health"
        elif "tb" in fn_lower or "tuberculosis" in fn_lower:
            metadata["disease"] = "Tuberculosis"
        elif len(parts) >= 2:
            metadata["disease"] = parts[1]
            
        # 3. Parse Country
        if "nigeria" in fn_lower or "fmoh" in fn_lower:
            metadata["country"] = "Nigeria"
        elif "kenya" in fn_lower:
            metadata["country"] = "Kenya"
        elif "uganda" in fn_lower:
            metadata["country"] = "Uganda"
            
    return metadata

def load_and_chunk_documents():
    """Loads PDF files and chunks them with metadata."""
    logger.info(f"Loading PDFs from {PDF_DIR}...")
    from langchain_community.document_loaders import PyPDFDirectoryLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    loader = PyPDFDirectoryLoader(PDF_DIR)
    documents = loader.load()
    
    if not documents:
        return []
        
    logger.info(f"Loaded {len(documents)} document pages. Chunking...")
    
    # 500 words chunk size (approx 2500 characters) with 100 words overlap (approx 500 characters)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2500,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True
    )
    
    all_splits = []
    for doc in documents:
        source_path = doc.metadata.get("source", "")
        filename = os.path.basename(source_path)
        
        # Heuristic parsing for clinical metadata from filename
        file_metadata = parse_filename_metadata(filename)
        
        # Split document page
        splits = text_splitter.split_documents([doc])
        for split in splits:
            # Merge parsed metadata
            split.metadata.update(file_metadata)
            all_splits.append(split)
            
    logger.info(f"Created {len(all_splits)} chunk(s).")
    return all_splits

def build_index(progress_cb=None):
    """Computes embeddings and builds FAISS index in batches."""
    from langchain_community.vectorstores import FAISS
    all_splits = load_and_chunk_documents()
    if not all_splits:
        raise ValueError("No guidelines PDF found or extracted in data/pdfs/. Please load PDFs first.")
        
    embeddings = get_huggingface_embeddings()
    
    logger.info("Building FAISS index in batches of 10...")
    batch_size = 10
    
    # Initialize FAISS with first document chunk
    vectorstore = FAISS.from_documents(all_splits[:1], embeddings)
    
    total_chunks = len(all_splits)
    for i in range(1, total_chunks, batch_size):
        batch = all_splits[i : i + batch_size]
        if progress_cb:
            progress_cb(i, total_chunks)
        vectorstore.add_documents(batch)
        
    if progress_cb:
        progress_cb(total_chunks, total_chunks)
        
    # Save vector index
    logger.info(f"Saving FAISS index to {INDEX_PATH}...")
    vectorstore.save_local(INDEX_PATH)
    
    # Save splits pickle
    logger.info(f"Saving pickle split cache to {DOCS_PATH}...")
    with open(DOCS_PATH, "wb") as f:
        pickle.dump(all_splits, f)
        
    # Save chunks.json
    chunks_json_path = os.path.join(DATA_DIR, "chunks.json")
    logger.info(f"Saving JSON split cache to {chunks_json_path}...")
    serializable_splits = []
    for idx, split in enumerate(all_splits):
        serializable_splits.append({
            "id": idx,
            "text": split.page_content,
            "metadata": split.metadata
        })
    with open(chunks_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable_splits, f, indent=2, ensure_ascii=False)
        
    return vectorstore, all_splits

def load_index():
    """Loads vectorstore and splits from disk."""
    if not os.path.exists(INDEX_PATH) or not os.path.exists(DOCS_PATH):
        raise FileNotFoundError("Index cache files not found. Please build guidelines index first.")

    embeddings = get_huggingface_embeddings()
    from langchain_community.vectorstores import FAISS
    vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

    with open(DOCS_PATH, "rb") as f:
        try:
            all_splits = pickle.load(f)
        except Exception as e:
            # Corrupted pickle – treat as missing index
            raise FileNotFoundError(f"Corrupted index file: {e}. Rebuild the index.")

    return vectorstore, all_splits
