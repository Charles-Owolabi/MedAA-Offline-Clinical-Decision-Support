# MedAssist Africa (MedAA)
### Offline Clinical Knowledge Retrieval & Decision Support System

An offline AI-powered clinical decision support system (CDSS) designed specifically for healthcare workers in resource-constrained and rural communities across Africa. MedAA runs entirely offline on low-spec hardware (such as an 8GB RAM laptop), using a local vector search engine combined with lightweight LLMs to guide clinical workflows.

---

## 🌟 Key Features

1. **100% Offline Capability**: Uses a local FAISS vector store, local `BAAI/bge-small-en-v1.5` embeddings (SentenceTransformers running on CPU), and a local LLM (e.g. `phi3` or `llama3.2`) via Ollama. No internet connection is needed for queries or indexing.
2. **Hybrid Retrieval (BM25 + Semantic)**: Blends keyword search accuracy (40% weight) with deep semantic understanding (60% weight) to fetch relevant guidelines matching clinical inputs.
3. **Structured Clinical Guidance (CDSS Mode)**: Re-engineered prompts enforce sterile clinical summaries formatted with:
   - 🔴 **Emergency Warning Signs & Triage Exits**
   - 💡 **Guidelines-aligned Differential Diagnoses to Consider**
   - ⚡ **Dosing Recommendations and Drug Administration Protocols**
   - 📖 **Exact Guideline Citations (Document Names & Page Numbers)**
4. **Interactive Clinician Workflow Tabs**:
   - **Symptom Checklist**: Input multiple presenting symptoms to review guidelines sections and alerts.
   - **Emergency Triage**: Determine triage status and immediate exit/referral protocols for pediatric, obstetric, or general emergencies.
   - **SOAP Note Generator**: Enter raw subjective/objective clinician observations and treatment plans to automatically synthesize standardized medical notes.
5. **Local Yoruba / Hausa Support**: Clinical workers can query and receive responses in Hausa or Yoruba. MedAA uses local LLM reasoning to translate queries, execute guideline search, and translate the clinical notes back to the native tongue—all completely offline.
6. **CDSS Evaluation Suite**: A built-in validation tab loading standardized test cases (`evaluation/test_queries.json`) to audit CDSS search accuracy, retrieved citations, and CPU response latency.

---

## 🛠️ Architecture

```
               ┌────────────────────────┐
               │   Medical Guidelines   │
               │ WHO / National Protocols│
               └───────────┬────────────┘
                           │ (500-word splits)
                           ▼
               ┌────────────────────────┐
               │  Metadata Enrichment   │ (Source, Disease, Country,
               │  Filename-based Parser │  Section, Guideline Version)
               └───────────┬────────────┘
                           │
                           ▼
               ┌────────────────────────┐
               │    Local Embedder      │
               │ BGE Small / ST CPU     │
               └───────────┬────────────┘
                           │
                           ▼
               ┌────────────────────────┐
               │   FAISS Vector Store   │
               └───────────┬────────────┘
                           │
                           ▼
User Query ──► Hybrid Search Engine (BM25 + FAISS)
                           │
                           ▼
               ┌────────────────────────┐
               │    Ollama phi3 / llm   │
               └───────────┬────────────┘
                           │
                           ▼
               ┌────────────────────────┐
               │   Safety Guardrails    │ (Diagnostic assertion scrub,
               │   Disclaimers Layer    │  emergency warning injection)
               └───────────┬────────────┘
                           │
                           ▼
                    Clinical Answer
```

---

## 📂 Project Structure

```
medical-assistant/
├── data/
│   ├── pdfs/                 # Store guidelines PDFs here
│   └── chunks.json           # Cached text splits and parsed metadata
├── embeddings/
│   ├── faiss_index/          # Saved FAISS vector database
│   └── docs.pkl              # Pickled document splits
├── app/
│   ├── retrieval.py          # PDF loading, chunking, and ST embeddings
│   ├── hybrid_search.py      # Metadata filtering & BM25 + FAISS search
│   ├── llm.py                # LLM connectors & local translation logic
│   └── safety.py             # Safety guardrails, disclaimers, regex filters
├── ui/
│   └── streamlit_app.py      # Premium clinical CDSS interface
├── evaluation/
│   └── test_queries.json     # Standardized evaluation test cases
└── README.md
```

---

## 🚀 Setup & Execution

### 1. Requirements Installation
Install packages from your virtual environment:
```powershell
pip install -r requirements.txt
```

### 2. Ingesting Guideline Guidelines
MedAA extracts rich metadata based on a strict filename convention. Rename your PDF guidelines using the pattern:
`Source_Disease_Country_Section_Version.pdf`

*Examples:*
* `WHO_Malaria_Nigeria_Diagnosis_2025.pdf`
* `FMOH_Tuberculosis_Nigeria_Treatment_2024.pdf`

Place renamed PDFs into the `data/pdfs/` directory.

### 3. Run Ollama Locally
Make sure Ollama is running and download your selected local models:
```powershell
ollama pull phi3
ollama pull nomic-embed-text
```

### 4. Run the Streamlit Application
Launch the CDSS application:
```powershell
streamlit run ui/streamlit_app.py
```

### 5. Index and Query
1. Open the application in your browser.
2. In the sidebar, click **⚡ Build/Rebuild Guidelines Vector Index**.
3. Once the index status shows `💾 Index: Offline-Ready`, select a preset or type your query in the workspace tabs!
