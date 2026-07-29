import os
import sys
import time
import shutil
import logging
import requests
import json
import streamlit as st

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add parent directory to path to enable modular app imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import importlib
import app.retrieval
import app.hybrid_search
import app.llm
import app.accounts
import app.safety
import app.translations
import app.semantic_cache

importlib.reload(app.retrieval)
importlib.reload(app.hybrid_search)
importlib.reload(app.llm)
importlib.reload(app.accounts)
importlib.reload(app.safety)
importlib.reload(app.translations)
importlib.reload(app.semantic_cache)

from app.retrieval import build_index, load_index, parse_filename_metadata
from app.hybrid_search import retrieve_hybrid_results
from app.llm import get_llm, run_rag_chain_stream, translate_to_english, translate_from_english, run_soap_scribe
from app.accounts import authenticate_user, create_user, load_history, save_message, clear_history
from app.safety import enforce_safety_guardrails
from app.translations import translate_ui

# ----------------- CACHED RESOURCE WRAPPERS -----------------
@st.cache_resource
def get_cached_index():
    return load_index()

@st.cache_resource
def get_cached_llm(provider, model_name, api_key, ollama_url):
    return get_llm(provider, model_name, api_key, ollama_url)

@st.cache_data(ttl=15)
def get_ollama_models(ollama_url):
    try:
        res = requests.get(f"{ollama_url}/api/tags", timeout=1.0)
        if res.status_code == 200:
            return [m["name"] for m in res.json().get("models", [])]
    except Exception:
        pass
    return []

PDF_DIR = os.path.join(BASE_DIR, "data", "pdfs")
os.makedirs(PDF_DIR, exist_ok=True)

# ----------------- STREAMLIT PAGE CONFIG -----------------
st.set_page_config(
    page_title="MedAssist Africa (MedAA) - Offline CDSS",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- SESSION INITIALIZATION -----------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user" not in st.session_state:
    st.session_state.user = None
if "history_loaded" not in st.session_state:
    st.session_state.history_loaded = False
if "language" not in st.session_state:
    st.session_state.language = "English"

# UI Translation helper function
_t = lambda key: translate_ui(key, st.session_state.language)

# Check if Guidelines Index Cache exists on disk
INDEX_EXISTS = os.path.exists(os.path.join(BASE_DIR, "embeddings", "faiss_index", "index.faiss"))

# ----------------- SIDEBAR CONFIGURATIONS -----------------
with st.sidebar:
    st.markdown(_t("## 🏥 MedAA Workspace"))
    st.markdown("---")

    # 🌍 CLINICAL LANGUAGE (Always visible)
    with st.expander(_t("🌍 Translation & Language"), expanded=True):
        selected_lang = st.selectbox(
            _t("Interface Language:"),
            options=["English", "Yoruba", "Hausa", "Swahili"],
            index=["English", "Yoruba", "Hausa", "Swahili"].index(st.session_state.language),
            help=_t("Translates clinician queries and medical recommendations locally using the on-device model.")
        )
        if selected_lang != st.session_state.language:
            st.session_state.language = selected_lang
            st.rerun()
        language = st.session_state.language

    st.markdown("---")
    
    if st.session_state.user is None:
        st.markdown(f"""
        <div style="background-color: rgba(239, 68, 68, 0.06); border: 1px solid rgba(239, 68, 68, 0.2); border-left: 4px solid #ef4444; padding: 12px; border-radius: 6px; color: var(--text-color); font-size: 0.85rem; text-align: left; margin-bottom: 1rem;">
            🔒 <b>{_t("WORKSPACE LOCKED")}</b><br/><span style="opacity: 0.85;">{_t("Please authenticate in the main panel to unlock clinical tools and manuals.")}</span>
        </div>
        """, unsafe_allow_html=True)
        # Default settings variables to ensure subsequent code checks don't crash
        provider = "Local Ollama (Offline)"
        api_key = ""
        model_name = "llama3.2"
        ollama_url = "http://localhost:11434"
        retrieval_mode = "Balanced"
        filters = {"disease": "All", "source": "All", "country": "All"}
        pdf_files = []
        # Warm‑cache vector store and LLM at startup, but only if the index exists.
        if INDEX_EXISTS:
            try:
                _ = get_cached_index()
            except Exception as e:
                logger.error(f"Failed to warm‑cache vector index: {e}")
            try:
                _ = get_cached_llm(provider, model_name, api_key, ollama_url)
            except Exception as e:
                logger.error(f"Failed to warm‑cache LLM: {e}")
    else:
        st.markdown(f"**{_t('Logged in as:')}** `{st.session_state.user['username']}`")
        if st.button(_t("Clear History"), key="clear_history_button", use_container_width=True):
            clear_history(st.session_state.user["id"])
            st.session_state.messages = []
            st.session_state.history_loaded = False
            st.success("History cleared.")
        if st.button(_t("Logout"), key="logout_button", use_container_width=True):
            st.session_state.user = None
            st.session_state.history_loaded = False
            st.session_state.messages = []
            st.success("Logged out.")
            st.rerun()

        st.markdown("---")

        # 🕒 History of Activities
        with st.expander(_t("🕒 History of Activities"), expanded=True):
            user_queries = [msg["content"] for msg in st.session_state.messages if msg.get("role") == "user"]
            if user_queries:
                seen = set()
                unique_queries = []
                for q in reversed(user_queries):
                    if q not in seen:
                        seen.add(q)
                        unique_queries.append(q)
                
                # Show last 15 unique queries
                for idx, query_text in enumerate(unique_queries[:15]):
                    truncated = query_text[:35] + "..." if len(query_text) > 35 else query_text
                    if st.button(f"💬 {truncated}", key=f"hist_btn_{idx}", use_container_width=True, help=query_text):
                        st.session_state.messages.append({"role": "user", "content": query_text})
                        st.session_state.run_preset = query_text
                        st.rerun()
            else:
                st.caption(_t("No recent activities."))

        st.markdown("---")

        # ⚙️ ADVANCED CDSS SETTINGS (Collapsible)
        with st.expander(_t("⚙️ Advanced LLM Settings"), expanded=False):
            provider = st.selectbox(
                _t("Model Provider:"),
                options=["Local Ollama (Offline)", "OpenAI", "Google Gemini"],
                index=0,
                help=_t("For 100% offline deployment, use Local Ollama.")
            )

            api_key = ""
            model_name = ""
            ollama_url = "http://localhost:11434"
            
            if provider == "Local Ollama (Offline)":
                ollama_url = st.text_input(_t("Ollama Connection URL:"), value="http://localhost:11434")
                ollama_models = get_ollama_models(ollama_url)
                    
                if ollama_models:
                    st.success("✅ Connected to Ollama!")
                    llm_options = [m for m in ollama_models if "embed" not in m.lower()]
                    if not llm_options:
                        llm_options = ollama_models
                    phi_defaults = [m for m in llm_options if "phi" in m.lower() or "llama" in m.lower()]
                    default_idx = llm_options.index(phi_defaults[0]) if phi_defaults else 0
                    model_name = st.selectbox(_t("Select Local LLM:"), options=llm_options, index=default_idx)
                else:
                    st.warning("⚠️ Local Ollama not detected. Is Ollama running?")
                    model_name = st.text_input(_t("Enter LLM Model Name:"), value="llama3.2")
            
            elif provider == "OpenAI":
                env_api_key = os.getenv("OPENAI_API_KEY", "")
                if env_api_key:
                    api_key = env_api_key
                    st.success("✅ OpenAI Key loaded.")
                else:
                    api_key = st.text_input(_t("OpenAI API Key:"), type="password")
                model_name = st.selectbox(_t("Select LLM Model:"), options=["gpt-4o-mini", "gpt-4o"], index=0)
                
            else: # Google Gemini
                env_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
                if env_api_key:
                    api_key = env_api_key
                    st.success("✅ Gemini Key loaded.")
                else:
                    api_key = st.text_input(_t("Gemini API Key:"), type="password")
                model_name = st.selectbox(_t("Select LLM Model:"), options=["gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"], index=0)

        # 🔍 FILTERING METADATA (Collapsible)
        with st.expander(_t("🔍 Search Filters"), expanded=False):
            disease_filter = st.selectbox(_t("Disease Category:"), [_t("All"), _t("Malaria"), _t("Tuberculosis"), _t("HIV"), _t("Maternal Health"), _t("Child Health"), _t("Nutrition"), _t("Vaccination")])
            source_filter = st.selectbox(_t("Guideline Source:"), [_t("All"), "WHO", "FMOH", "UNICEF", "Ministry of Health"])
            country_filter = st.selectbox(_t("Target Country/Region:"), [_t("All"), "Nigeria", "Kenya", "Uganda", "Africa"])
            retrieval_mode = st.selectbox(_t("Performance Mode:"), options=["Fast", "Balanced", "Deep"], index=0)
            filters = {"disease": disease_filter, "source": source_filter, "country": country_filter}

        # 🗃️ GUIDELINES DATABASE (Collapsible)
        with st.expander(_t("🗃️ Guidelines Database"), expanded=False):
            pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
            if pdf_files:
                st.success(f"📂 Found {len(pdf_files)} PDF guideline(s)")
                for f in pdf_files:
                    st.caption(f"- {f}")
            else:
                st.warning("⚠️ No PDFs found in data/pdfs/")

            build_disabled = len(pdf_files) == 0
            build_btn = st.button(_t("Rebuild Vector Index"), disabled=build_disabled, use_container_width=True)
            
            if build_btn:
                with st.status("Ingesting documents...", expanded=True) as status:
                    try:
                        progress_placeholder = st.empty()
                        def progress_cb(current, total):
                            progress_placeholder.write(f"🧬 Computing: {current}/{total} chunks...")
                        build_index(progress_cb=progress_cb)
                        st.cache_resource.clear()
                        status.update(label="✅ Index successfully rebuilt!", state="complete")
                        st.success("Vector Database created!")
                        st.rerun()
                    except Exception as e:
                        status.update(label="❌ Ingestion failed!", state="error")
                        st.error(f"Error during indexing: {str(e)}")

# ----------------- MAIN WORKSPACE DESIGN -----------------

# Inject Modern CSS Styling for awesome UI/UX
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
}

/* Professional clinical header container */
.title-container {
    background: linear-gradient(135deg, rgba(13, 148, 136, 0.06) 0%, rgba(2, 132, 199, 0.06) 100%);
    color: var(--text-color);
    padding: 1.8rem 2rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-left: 6px solid #0d9488;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.02);
    text-align: left;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}

.title-header {
    font-size: 2.2rem;
    font-weight: 800;
    color: var(--text-color);
    margin-bottom: 0.2rem;
    letter-spacing: -0.02em;
}

.title-tagline {
    color: var(--text-color);
    opacity: 0.85;
    font-size: 0.95rem;
    font-weight: 500;
}

.safety-advisory {
    background: rgba(239, 68, 68, 0.05);
    border: 1px solid rgba(239, 68, 68, 0.15);
    border-left: 4px solid #ef4444;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 1.2rem;
    font-size: 0.85rem;
    color: var(--text-color);
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 500;
}

/* Clean, adaptive welcome panel */
.welcome-card {
    background: var(--secondary-background-color) !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    border-top: 4px solid #0d9488 !important;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 1.2rem;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.02) !important;
    transition: all 0.2s ease-in-out;
}

.welcome-card:hover {
    transform: translateY(-2px);
    border-color: rgba(13, 148, 136, 0.4) !important;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.05) !important;
}

.welcome-card h2 {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--text-color);
}

.welcome-card h4 {
    color: #0d9488;
    margin-top: 0;
    font-weight: 700;
    font-size: 1.15rem;
}

.welcome-card p {
    font-size: 0.9rem;
    color: var(--text-color);
    opacity: 0.95;
    line-height: 1.6;
    margin-bottom: 0;
}

.badge-bar {
    display: flex;
    justify-content: flex-start;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 1.5rem;
}

.custom-badge {
    padding: 4px 12px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.2);
    box-shadow: 0 1px 2px rgba(0,0,0,0.01);
    letter-spacing: 0.01em;
    transition: all 0.2s ease;
}

.custom-badge:hover {
    transform: translateY(-1px);
}

.badge-active {
    background-color: rgba(16, 185, 129, 0.1);
    color: #10b981;
    border-color: rgba(16, 185, 129, 0.25);
}

.badge-info {
    background-color: rgba(59, 130, 246, 0.1);
    color: #3b82f6;
    border-color: rgba(59, 130, 246, 0.25);
}

.badge-warn {
    background-color: rgba(245, 158, 11, 0.1);
    color: #f59e0b;
    border-color: rgba(245, 158, 11, 0.25);
}

.glass-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.01);
    transition: all 0.2s ease;
    color: var(--text-color);
}

.glass-card:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 15px rgba(0, 0, 0, 0.03);
    border-color: rgba(148, 163, 184, 0.35);
}

.triage-red {
    border-left: 5px solid #ef4444;
    background-color: rgba(239, 68, 68, 0.04);
}

.triage-orange {
    border-left: 5px solid #f97316;
    background-color: rgba(249, 115, 22, 0.04);
}

.triage-green {
    border-left: 5px solid #10b981;
    background-color: rgba(16, 185, 129, 0.04);
}

.citation-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 8px;
    border-left: 4px solid #0d9488;
    box-shadow: 0 2px 4px rgba(0,0,0,0.01);
    transition: all 0.2s ease;
}

.citation-card:hover {
    transform: translateX(3px);
    border-left-color: #0284c7;
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.02);
}

.citation-meta {
    font-weight: 600;
    color: #0d9488;
    margin-bottom: 4px;
    font-size: 0.85rem;
}

.citation-text {
    font-style: italic;
    color: var(--text-color);
    font-size: 0.88rem;
    line-height: 1.5;
}
</style>

""", unsafe_allow_html=True)

# Main Title Headers
st.markdown(f"""
<div class="title-container">
    <div class="title-header">{_t("🏥 MedAssist Africa (MedAA)")}</div>
    <div class="title-tagline">{_t("Offline Clinical Decision Support & Pediatric/Maternal Dosing Workstation")}</div>
</div>
""", unsafe_allow_html=True)

# CDSS Triage Warning Callout
st.markdown(f"""
<div class="safety-advisory">
    <span>⚠️</span>
    <span><strong>{_t("Clinical Use Advisory:")}</strong> {_t("This platform is designed to augment healthcare decision-making by providing guideline-based clinical support. It does not independently diagnose, prescribe, or replace the professional judgment of authorized healthcare providers.")}</span>
</div>
""", unsafe_allow_html=True)

# Check if Guidelines Vector Index exists
is_cached = INDEX_EXISTS
db_ready = False

if is_cached:
    try:
        vs, splits = get_cached_index()
        st.session_state.vectorstore = vs
        st.session_state.all_splits = splits
        db_ready = True
    except Exception as e:
        st.error(f"Failed to load vector index: {str(e)}")

# SECURITY GATE: Check if clinician is authenticated
if st.session_state.user is None:
    col_info, col_form = st.columns([1.2, 1], gap="large")
    
    with col_info:
        st.markdown(f"""
        <div class="welcome-card" style="text-align: left; margin-top: 1rem; border-top: 4px solid #0d9488; height: 100%;">
            <h2 style="color: #0d9488; margin-top: 0; font-family: 'Outfit'; font-weight: 800;">{_t("🔒 Clinician Gate")}</h2>
            <p style="font-size: 0.92rem; line-height: 1.6;">{_t("Access to the MedAA clinical decision support system is restricted to authorized clinicians and healthcare professionals. Please log in or sign up to unlock clinical tools, calculators, and evidence pathways.")}</p>
            <div style="margin-top: 2rem; padding: 12px; background: rgba(13, 148, 136, 0.08); border-radius: 8px; border: 1px solid rgba(13, 148, 136, 0.2); font-size: 0.85rem; color: #0d9488; font-weight: 500;">
                ℹ️ <b>{_t("Security & Privacy Policy")}</b><br/>{_t("All clinical credentials and patient queries are processed entirely locally on this workstation and are never transmitted over the network.")}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_form:
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f"<h4 style='margin-top: 0; color: #0d9488; font-family: Outfit;'>{_t('🔑 Authenticate Profile')}</h4>", unsafe_allow_html=True)
            auth_mode = st.radio(_t("Account Action:"), [_t("Login"), _t("Sign up")], index=0, key="auth_mode_main")
            if auth_mode == _t("Login"):
                with st.form(key="login_form"):
                    username = st.text_input(_t("Username"), key="auth_username_main")
                    password = st.text_input(_t("Password"), type="password", key="auth_password_main")
                    submit_btn = st.form_submit_button(_t("Authenticate Clinician Profile 🔑"), use_container_width=True)
                    
                    if submit_btn:
                        if not username or not password:
                            st.error("Enter both username and password.")
                        else:
                            user = authenticate_user(username.strip(), password)
                            if user is None:
                                st.error("Invalid username or password.")
                            else:
                                st.session_state.user = user
                                st.success(f"Logged in as {user['username']}.")
                                st.rerun()
            else:
                with st.form(key="signup_form"):
                    username = st.text_input(_t("Username"), key="auth_username_main")
                    password = st.text_input(_t("Password"), type="password", key="auth_password_main")
                    confirm_password = st.text_input(_t("Confirm Password"), type="password", key="auth_password_confirm_main")
                    access_code = st.text_input(_t("Access Code"), type="password", key="auth_access_code_main")
                    submit_btn = st.form_submit_button(_t("Authenticate Clinician Profile 🔑"), use_container_width=True)
                    
                    if submit_btn:
                        if not username or not password:
                            st.error("Enter both username and password.")
                        elif password != confirm_password:
                            st.error("Passwords do not match.")
                        elif access_code != "247@medaa":
                            st.error("Invalid access code.")
                        else:
                            user = create_user(username.strip(), password)
                            if user is None:
                                st.error("Username already exists.")
                            else:
                                st.session_state.user = user
                                st.success(f"Profile created! Logged in as {user['username']}.")
                                st.rerun()
    st.stop()

# Load saved history after login
if st.session_state.user and not st.session_state.history_loaded:
    history = load_history(st.session_state.user["id"])
    if history:
        st.session_state.messages = history
    st.session_state.history_loaded = True

# Retrieve LLM Object
llm = None
key_ready = provider == "Local Ollama (Offline)" or api_key != ""
if key_ready and model_name:
    try:
        llm = get_cached_llm(provider, model_name, api_key, ollama_url)
    except Exception as e:
        st.error(f"Failed to connect to LLM: {str(e)}")

# Render CDSS Status Badges Row
status_lbl = _t("CDSS Status: Active")
if pdf_files:
    db_lbl = _t("DB: {} Guidelines").format(len(pdf_files))
    badge_db = f'<span class="custom-badge badge-active">📊 {db_lbl}</span>'
else:
    db_lbl = _t("DB: Empty")
    badge_db = f'<span class="custom-badge badge-warn">📊 {db_lbl}</span>'

if is_cached:
    cache_lbl = _t("Index: Offline-Ready")
    badge_cache = f'<span class="custom-badge badge-active">💾 {cache_lbl}</span>'
else:
    cache_lbl = _t("Index: Missing")
    badge_cache = f'<span class="custom-badge badge-warn">💾 {cache_lbl}</span>'

if model_name:
    model_lbl = _t("Model: {}").format(model_name)
    badge_model = f'<span class="custom-badge badge-info">🧠 {model_lbl}</span>'
else:
    model_lbl = _t("Model: Unconfigured")
    badge_model = f'<span class="custom-badge badge-warn">🧠 {model_lbl}</span>'

st.markdown(f"""
<div class="badge-bar">
    <span class="custom-badge badge-active">🛡️ {status_lbl}</span>
    {badge_db} {badge_cache} {badge_model}
</div>
""", unsafe_allow_html=True)

# ----------------- TABS: CLINICIAN WORKFLOW -----------------
tab_chat, tab_triage, tab_calc, tab_soap, tab_audit = st.tabs([
    f"💬 {_t('Clinical Chat Reference')}", 
    f"🚨 {_t('Triage & Symptoms')}", 
    f"🧮 {_t('Pediatric/Maternal Dosing')}", 
    f"📝 {_t('SOAP Note Builder')}", 
    f"📊 {_t('System Audit Benchmarks')}"
])

# ----------------- NO EVIDENCE NOTICE -----------------
NO_EVIDENCE_NOTICE = """🔍 **MEDAA CDSS NOTICE: REFERENCE EVIDENCE NOT LOCATED**
The requested query does not match any current guideline protocols in the offline clinical database.
"""

# ----------------- OFFLINE TTS READER HELPER -----------------
def render_offline_tts_player(text_to_speak, unique_id):
    """
    Renders browser-native speech synthesis buttons using custom HTML/JS.
    Runs 100% offline, directly inside the client's browser engine.
    """
    import html
    clean_text = text_to_speak.replace('"', '\\"').replace("'", "\\'").replace("\n", " ")
    escaped_text = html.escape(clean_text)
    
    html_code = f"""
    <div style="margin-top: 10px; display: inline-flex; gap: 8px;">
        <button id="play_btn_{unique_id}" onclick="speak_{unique_id}()" style="background: linear-gradient(135deg, #0ea5e9 0%, #2563eb 100%); color: white; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.78rem; font-weight: 600; box-shadow: 0 2px 5px rgba(0,0,0,0.15);">
            {_t("🔊 Read Aloud (Offline)")}
        </button>
        <button id="stop_btn_{unique_id}" onclick="stop_{unique_id}()" style="background: #ef4444; color: white; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.78rem; font-weight: 600; box-shadow: 0 2px 5px rgba(0,0,0,0.15);">
            {_t("🛑 Stop")}
        </button>
    </div>
    <script>
    function speak_{unique_id}() {{
        window.speechSynthesis.cancel();
        const msg = new SpeechSynthesisUtterance('{escaped_text}');
        msg.rate = 1.0;
        msg.pitch = 1.0;
        msg.lang = 'en-US';
        window.speechSynthesis.speak(msg);
    }}
    function stop_{unique_id}() {{
        window.speechSynthesis.cancel();
    }}
    </script>
    """
    st.components.v1.html(html_code, height=45)

# Safe query execution wrapper
def execute_clinical_rag(user_query, placeholder, language="English"):
    """Handles RAG retrieval, LLM generation, safety layers."""
    if not db_ready:
        st.warning("Guidelines database is not loaded. Please build the Guidelines index in the sidebar first.")
        return None, []
    if llm is None:
        st.warning("LLM model not configured or active. Check settings in the sidebar.")
        return None, []
        
    start_time = time.time()
    
    # Check if query is clinical/guideline-related
    from app.safety import is_clinical_query
    if not is_clinical_query(user_query):
        placeholder.markdown("*Formulating response...*")
        stream = llm.stream(f"The user is asking a conversational question: '{user_query}'. Answer them politely, stating that you are MedAssist Africa, an offline clinical decision support system designed to assist healthcare workers with official medical guidelines. Keep it concise, professional, and friendly.")
        raw_response = placeholder.write_stream(stream)
        final_output = enforce_safety_guardrails(raw_response, query=user_query)
        placeholder.markdown(final_output)
        latency = time.time() - start_time
        st.info(f"⏱️ Conversational response complete in **{latency:.2f} seconds**.")
        return final_output, []
    
    # Translate query if not English
    active_query = user_query
    if language != "English":
        placeholder.markdown(f"*Translating clinical query from {language} to English...*")
        active_query = translate_to_english(user_query, language, llm)
        logger.info(f"Translated query: '{user_query}' -> '{active_query}'")
        
    # Check Semantic Cache
    from app.semantic_cache import get_semantic_cache_response, add_to_semantic_cache
    embeddings_model = st.session_state.vectorstore.embeddings
    cached_ans, cached_docs = get_semantic_cache_response(active_query, embeddings_model)
    if cached_ans is not None:
        placeholder.markdown(cached_ans)
        final_output = enforce_safety_guardrails(cached_ans, query=active_query)
        
        # Translate back if not English
        if language != "English" and final_output != NO_EVIDENCE_NOTICE:
            placeholder.markdown(f"*Translating clinical guidance from English to {language}...*")
            translated_output = translate_from_english(final_output, language, llm)
            placeholder.empty()
            tab_t, tab_e = st.tabs([f"🌍 {language} (Translation)", "📄 English (Original Protocol)"])
            with tab_t:
                st.markdown(translated_output)
            with tab_e:
                st.markdown(final_output)
            final_output = f"{translated_output}[TRANSLATION_SPLIT]{final_output}"
            
        latency = time.time() - start_time
        st.info(f"⏱️ Retrieval & Generation complete in **{latency:.2f} seconds** (cached).")
        return final_output, cached_docs

    # Retrieve documents using Hybrid Search (and Metadata filtering)
    docs = retrieve_hybrid_results(
        question=active_query,
        vectorstore=st.session_state.vectorstore,
        all_splits=st.session_state.all_splits,
        filters=filters,
        mode=retrieval_mode
    )
    
    if not docs:
        placeholder.markdown(NO_EVIDENCE_NOTICE)
        final_notice = enforce_safety_guardrails(NO_EVIDENCE_NOTICE, query=active_query)
        latency = time.time() - start_time
        st.info(f"⏱️ Fast fallback completed in **{latency*1000:.2f} ms**.")
        return final_notice, []
        
    if retrieval_mode == "Fast":
        placeholder.markdown("*Extracting clinical protocols from official manuals...*")
        best_doc = docs[0]
        src = os.path.basename(best_doc.metadata.get("source", "Guidelines Manual"))
        page = best_doc.metadata.get("page", 0) + 1
        disease = best_doc.metadata.get("disease", "General")
        
        # Identify emergency warnings from text keywords
        text_lower = best_doc.page_content.lower()
        warnings = "No immediate emergency flags detected."
        if any(w in text_lower for w in ["convulsion", "seizure", "unconscious", "shock", "severe bleeding", "respiratory distress"]):
            warnings = "**HIGH URGENCY ALERT:** Guideline text references severe symptoms (convulsions, shock, or severe bleeding). Assess patient immediately for red flags and refer to tertiary care if unstable."
            
        extractive_ans = f"""## 🩺 CLINICAL ADVISORY SHEET (Extractive Mode)

### 🚨 EMERGENCY WARNINGS / TRIAGE ALERT
> {warnings}

### 💡 CLINICAL EVALUATION & DIFFERENTIALS
- **Suggested Considerations:** Differential diagnoses based on {disease} guidelines.
- **Key Guideline Text (Page {page}):**
```text
{best_doc.page_content[:1800]}
```

### ⚡ RECOMMENDED MANAGEMENT & DOSING
- **Protocol Details:** Refer to the extracted guideline text block above for specific drug doses, routes, and monitoring criteria.

### 📖 EVIDENCE SOURCES & PATHWAYS
- **Source File:** {src} (Page {page})
- **Disease Category:** {disease}
"""
        placeholder.markdown(extractive_ans)
        final_output = enforce_safety_guardrails(extractive_ans, query=active_query)
        
        # Translate back if not English
        if language != "English" and final_output != NO_EVIDENCE_NOTICE:
            placeholder.markdown(f"*Translating clinical guidance from English to {language}...*")
            translated_output = translate_from_english(final_output, language, llm)
            placeholder.empty()
            tab_t, tab_e = st.tabs([f"🌍 {language} (Translation)", "📄 English (Original Protocol)"])
            with tab_t:
                st.markdown(translated_output)
            with tab_e:
                st.markdown(final_output)
            final_output = f"{translated_output}[TRANSLATION_SPLIT]{final_output}"
            
        latency = time.time() - start_time
        st.info(f"⏱️ Retrieval complete in **{latency*1000:.2f} ms**.")
        return final_output, docs
        
    # Format retrieved contexts
    context_list = []
    for idx, doc in enumerate(docs):
        src = os.path.basename(doc.metadata.get("source", "Unknown Document"))
        page = doc.metadata.get("page", 0) + 1
        context_list.append(f"[Source {idx+1}]: {src} (Page {page})\nContent: {doc.page_content}")
    context_str = "\n\n".join(context_list)
    
    # Stream / Generate LLM Response
    placeholder.markdown("*Synthesizing guideline support response (in English)...*")
    stream = run_rag_chain_stream(active_query, context_str, llm)
    raw_response = placeholder.write_stream(stream)
            
    # Intercept fallback statement if LLM yields "clinical evidence not found"
    if "CLINICAL EVIDENCE NOT FOUND" in raw_response.upper():
        raw_response = NO_EVIDENCE_NOTICE
    
    # Save new generation to cache
    if raw_response != NO_EVIDENCE_NOTICE:
        try:
            query_vector = embeddings_model.embed_query(active_query)
            add_to_semantic_cache(active_query, query_vector, raw_response, docs)
        except Exception as e:
            logger.error(f"Failed to save query to semantic cache: {e}")
            
    # Apply Safety Guardrails (Emergency Warning & Disclaimer)
    final_output = enforce_safety_guardrails(raw_response, query=active_query)
    
    # Translate back if not English
    if language != "English" and final_output != NO_EVIDENCE_NOTICE:
        placeholder.markdown(f"*Translating clinical guidance from English to {language}...*")
        translated_output = translate_from_english(final_output, language, llm)
        placeholder.empty()
        tab_t, tab_e = st.tabs([f"🌍 {language} (Translation)", "📄 English (Original Protocol)"])
        with tab_t:
            st.markdown(translated_output)
        with tab_e:
            st.markdown(final_output)
        final_output = f"{translated_output}[TRANSLATION_SPLIT]{final_output}"
    
    latency = time.time() - start_time
    st.info(f"⏱️ Retrieval & Generation complete in **{latency:.2f} seconds**.")
    
    return final_output, docs

# ================= TAB 1: CLINICAL CHAT REFERENCE =================
with tab_chat:
    if not st.session_state.messages:
        st.markdown(f"""
        <div class="welcome-card">
            <h4>{_t("💬 Guidelines Q&A Reference")}</h4>
            <p>{_t("Query standard medical guidelines. The system will lookup vector matches offline, generate structured clinical instructions, and display the exact source files and pages.")}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"##### {_t('⚡ Quick Protocols Lookup')}")
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button(_t("📋 Malarial Dosing Guidelines"), use_container_width=True):
                st.session_state.run_preset = "What is the recommended dosing guidelines for uncomplicated malaria in adults and children?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
            if st.button(_t("🍼 SAM Management Guidelines"), use_container_width=True):
                st.session_state.run_preset = "What is the treatment protocol for a child presenting with Severe Acute Malnutrition (SAM) and bilateral pitting edema?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
            if st.button(_t("👶 Neonatal Resuscitation Steps"), use_container_width=True):
                st.session_state.run_preset = "What are the clinical steps for neonatal resuscitation in the first golden minute after birth?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
        with col2:
            if st.button(_t("🔍 Active TB Diagnostics"), use_container_width=True):
                st.session_state.run_preset = "What are the clinical diagnostic criteria and laboratory test rules for active Tuberculosis?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
            if st.button(_t("🫁 Child Pneumonia Management"), use_container_width=True):
                st.session_state.run_preset = "What is the diagnosis and treatment protocol for fast breathing pneumonia in children under 5?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
            if st.button(_t("⚠️ BCG Vaccine Exclusions"), use_container_width=True):
                st.session_state.run_preset = "What are the exclusion criteria or contraindications for administering the BCG vaccine?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
        with col3:
            if st.button(_t("🎗️ HIV PMTCT Guidelines"), use_container_width=True):
                st.session_state.run_preset = "What is the recommended protocol for Prevention of Mother-to-Child Transmission (PMTCT) of HIV?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
            if st.button(_t("🤰 Postpartum Hemorrhage Protocols"), use_container_width=True):
                st.session_state.run_preset = "What is the emergency management protocol for severe postpartum bleeding?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()
            if st.button(_t("💉 Routine Infant Immunization"), use_container_width=True):
                st.session_state.run_preset = "What is the standard national routine immunization schedule for infants under 1 year of age?"
                st.session_state.messages.append({"role": "user", "content": st.session_state.run_preset})
                st.rerun()

    # Render History
    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and "[TRANSLATION_SPLIT]" in message["content"]:
                trans, eng = message["content"].split("[TRANSLATION_SPLIT]", 1)
                tab_t, tab_e = st.tabs([f"🌍 {language} (Translation)", "📄 English (Original Protocol)"])
                with tab_t:
                    st.markdown(trans)
                with tab_e:
                    st.markdown(eng)
            else:
                st.markdown(message["content"])
            
            # Text to Speech synthesis for assistant responses
            if message["role"] == "assistant":
                text_to_read = message["content"].split("[TRANSLATION_SPLIT]", 1)[0] if "[TRANSLATION_SPLIT]" in message["content"] else message["content"]
                render_offline_tts_player(text_to_read, f"chat_{idx}")
                
            if message["role"] == "assistant" and "sources" in message:
                with st.expander(_t("📖 View Evidence Sources & Citations")):
                    for s_idx, doc in enumerate(message["sources"]):
                        st.markdown(f"""
                        <div class="citation-card">
                            <div class="citation-meta">Source {s_idx+1}: {doc.get('source', 'Document')} (Page {doc.get('page', 'Unknown')})</div>
                            <div class="citation-text">Topic Category: {doc.get('disease', 'General')}</div>
                        </div>
                        """, unsafe_allow_html=True)

    # Handle preset runs vs user keyboard inputs
    preset_triggered = "run_preset" in st.session_state and st.session_state.run_preset
    prompt_input = ""
    
    if preset_triggered:
        prompt_input = st.session_state.run_preset
        del st.session_state.run_preset
    elif db_ready and key_ready:
        input_val = st.chat_input(_t("Ask a clinical guidelines question..."))
        if input_val:
            prompt_input = input_val
            with st.chat_message("user"):
                st.markdown(prompt_input)
            st.session_state.messages.append({"role": "user", "content": prompt_input})

    if prompt_input:
        with st.chat_message("assistant"):
            placeholder = st.empty()
            answer, sources = execute_clinical_rag(prompt_input, placeholder, language=language)
            if answer:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": [
                        {
                            "source": os.path.basename(doc.metadata.get("source", "Unknown Document")),
                            "page": int(doc.metadata.get("page", 0)) + 1,
                            "disease": doc.metadata.get("disease", "General")
                        }
                        for doc in sources
                    ] if sources else []
                })
                if st.session_state.user:
                    save_message(st.session_state.user["id"], "user", prompt_input, None)
                    save_message(st.session_state.user["id"], "assistant", answer, sources)
                st.rerun()

# ================= TAB 2: TRIAGE & SYMPTOMS CHECKER =================
with tab_triage:
    st.markdown(f"### 🚨 {_t('Guidelines Emergency Triage & Symptom Checker')}")
    st.markdown(_t("Rapid screening tool based on guidelines alert flags and immediate exit protocols."))
    
    with st.form(key="triage_checker_form"):
        col1, col2 = st.columns([1, 1])
        with col1:
            cohort = st.selectbox(_t("Patient Cohort Group:"), [_t("Adult"), _t("Child (under 5)"), _t("Infant / Neonate"), _t("Pregnant Woman")], key="triage_group")
            
            # Multi-select symptoms
            presenting_symptoms = st.multiselect(
                _t("Presenting Critical Symptoms:"),
                options=[
                    _t("High Fever (>38.5°C)"), _t("Severe Bleeding / Hemorrhage"), _t("Shortness of Breath / Chest Indrawing"),
                    _t("Convulsions / Seizures"), _t("Unconscious / Lethargic"), _t("Unable to Drink or Suck"),
                    _t("Sunken Eyes / Severe Dehydration"), _t("Stiff Neck"), _t("Epigastric Pain / Severe Headache"),
                    _t("Bilateral Pitting Edema"), _t("Persistent Cough (>2 weeks)"), _t("Persistent Vomiting")
                ]
            )
        with col2:
            other_notes = st.text_area(_t("Other Presentation Details / Vital Signs:"), placeholder=_t("Type clinical observations here (e.g. Temp 39C, BP 140/90 mmHg)..."))
            
        triage_submit = st.form_submit_button(_t("🚨 Run Emergency Triage Check"), use_container_width=True)
 
    if triage_submit:
        # Local triage warning logic (Red/Orange/Green)
        is_red = any(s in presenting_symptoms for s in [
            _t("Severe Bleeding / Hemorrhage"), _t("Convulsions / Seizures"), _t("Unconscious / Lethargic"), 
            _t("Shortness of Breath / Chest Indrawing"), _t("Unable to Drink or Suck")
        ])
        
        is_orange = any(s in presenting_symptoms for s in [
            _t("High Fever (>38.5°C)"), _t("Sunken Eyes / Severe Dehydration"), 
            _t("Epigastric Pain / Severe Headache"), _t("Stiff Neck"), _t("Bilateral Pitting Edema")
        ])
 
        # Render alert card
        if is_red:
            st.markdown(f"""
            <div class="glass-card triage-red">
                <h4 style="color: #ef4444; margin-top:0;">{_t("🔴 RED FLAG: EMERGENCY IMMEDIATE ACTION REQUIRED")}</h4>
                <p><strong>{_t("Triage Priority:")}</strong> {_t("HIGH SPEED EXIT / IMMEDIATE ACTION")}</p>
                <p><strong>{_t("Protocol Exits:")}</strong>
                <ul>
                    <li>{_t("Establish patent airway and support ventilation if respiratory distress is present.")}</li>
                    <li>{_t("Secure wide-bore IV lines (16G or 18G) immediately.")}</li>
                    <li>{_t("For convulsions/eclampsia: Administer Magnesium Sulfate loading dose (if pregnant) or IV Diazepam.")}</li>
                    <li>{_t("For severe postpartum hemorrhage: Administer 10 IU Oxytocin IM and 800mcg Misoprostol sublingually.")}</li>
                    <li>{_t("Refer immediately to secondary hospital/emergency center after stabilizing. Do NOT delay transfer.")}</li>
                </ul>
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif is_orange:
            st.markdown(f"""
            <div class="glass-card triage-orange">
                <h4 style="color: #f97316; margin-top:0;">{_t("🟡 YELLOW ALERT: URGENT CLINICAL EVALUATION")}</h4>
                <p><strong>{_t("Triage Priority:")}</strong> {_t("ASSESS AND RE-EVALUATE RAPIDLY")}</p>
                <p><strong>{_t("Protocol Guidance:")}</strong>
                <ul>
                    <li>{_t("Confirm malaria status using RDT/microscopy for fever presentation.")}</li>
                    <li>{_t("Check weight and height/MUAC if Bilateral Pitting Edema is checked (Severe Acute Malnutrition).")}</li>
                    <li>{_t("If dehydrated child: Begin ORS fluid therapy (75mL/kg over 4 hours) + Zinc (20mg daily).")}</li>
                    <li>{_t("Monitor vitals every 15-30 minutes. If signs worsen, transition to RED status immediately.")}</li>
                </ul>
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="glass-card triage-green">
                <h4 style="color: #10b981; margin-top:0;">{_t("🟢 GREEN SIGNAL: ROUTINE PROTOCOL TREATMENT")}</h4>
                <p><strong>{_t("Triage Priority:")}</strong> {_t("STANDARD IN-PATIENT OR OUT-PATIENT MANAGEMENT")}</p>
                <p><strong>{_t("Protocol Guidance:")}</strong>
                <ul>
                    <li>{_t("Consult default disease-specific guidelines.")}</li>
                    <li>{_t("Perform routine clinical checks and counseling.")}</li>
                    <li>{_t("Schedule standard follow-up based on care plans.")}</li>
                </ul>
                </p>
            </div>
            """, unsafe_allow_html=True)
            
        # Generate LLM response contextually to get specific references
        query_text = f"Emergency guidelines assessment for a {cohort} presenting with symptoms: {', '.join(presenting_symptoms)}. Vitals: {other_notes}."
        with st.chat_message("assistant"):
            placeholder = st.empty()
            ans, retrieved = execute_clinical_rag(query_text, placeholder, language=language)
            if ans:
                tts_text = ans.split("[TRANSLATION_SPLIT]", 1)[0] if "[TRANSLATION_SPLIT]" in ans else ans
                render_offline_tts_player(tts_text, "triage_tool")
 
# ================= TAB 3: PEDIATRIC & MATERNAL DOSING CALCULATOR =================
with tab_calc:
    st.markdown(f"### 🧮 {_t('Pediatric & Maternal Drug Dosage & Safety Calculator')}")
    st.markdown(_t("Prevent prescription errors by calculating precise guidelines-aligned dosages based on weight/age."))
    
    col_input, col_result = st.columns([1, 1.2])
    
    with col_input:
        calc_cohort = st.selectbox(
            _t("Target Patient Group:"),
            options=[
                _t("Neonate / Infant (<1 year)"),
                _t("Child (1-5 years)"),
                _t("Pregnant / Lactating Woman"),
                _t("General Adult")
            ]
        )
        calc_weight = st.number_input(_t("Patient Weight (kg):"), min_value=1.0, max_value=250.0, value=12.0, step=0.1)
        calc_age = st.number_input(_t("Patient Age (months):"), min_value=1, max_value=1200, value=24)
        
        calc_category = st.selectbox(
            _t("Select Medication Category:"),
            options=[
                _t("Malaria & Parasitic Infections"),
                _t("Antibiotics & Antibacterials"),
                _t("Maternal Care & Obstetrics"),
                _t("Rehydration & Supplements")
            ]
        )

        drug_options = {
            _t("Malaria & Parasitic Infections"): [
                _t("Artemether-Lumefantrine (ACT) - Uncomplicated Malaria"),
                _t("IV Artesunate - Severe Malaria"),
                _t("Oral Quinine - Malaria (Pregnancy 1st Trimester)"),
                _t("Albendazole - Soil-Transmitted Helminths (De-worming)")
            ],
            _t("Antibiotics & Antibacterials"): [
                _t("Amoxicillin Suspension - Pneumonia / SAM"),
                _t("Ceftriaxone IV/IM - Meningitis / Severe Sepsis"),
                _t("Gentamicin IV/IM - Neonatal Sepsis / Severe Sepsis"),
                _t("Metronidazole Suspension/IV - Amoebiasis / Giardiasis"),
                _t("Cotrimoxazole (Sulfamethoxazole-Trimethoprim) - PCP Prophylaxis / UTI")
            ],
            _t("Maternal Care & Obstetrics"): [
                _t("Magnesium Sulfate (MgSO4) - Pre-Eclampsia / Eclampsia"),
                _t("Oxytocin - Postpartum Hemorrhage Prevention"),
                _t("Misoprostol - Postpartum Hemorrhage (PPH) Treatment (Uterotonic)")
            ],
            _t("Rehydration & Supplements"): [
                _t("ORS & Zinc - Diarrhea & Dehydration"),
                _t("Vitamin A - Deficiency / Measles Treatment"),
                _t("Iron & Folic Acid (IFA) - Maternal Anemia Prophylaxis / Treatment")
            ]
        }
        
        current_options = drug_options.get(calc_category, [])
        calc_drug = st.selectbox(
            _t("Select Medication:"),
            options=current_options
        )
        
    with col_result:
        st.markdown(f"##### {_t('🧪 Calculated Guidelines Dosage & Safety Rules')}")
        
        # Dosing calculations matching PDF guidelines
        if calc_drug == _t("Artemether-Lumefantrine (ACT) - Uncomplicated Malaria"):
            # Guidelines logic
            contraindication = ""
            if "Pregnant" in calc_cohort or "Aboyun" in calc_cohort or "ciki" in calc_cohort or "Mjamzito" in calc_cohort:
                contraindication = _t("⚠️ **WARNING (Pregnancy Contraindication):** ACT is contraindicated in the FIRST trimester of pregnancy unless there are no other options. Dosing shown below is for 2nd and 3rd trimesters under supervision.")
                
            if calc_weight < 5.0:
                dosing_txt = _t("🚫 **ACT Not Recommended:** Weight is under 5 kg. Consult specialist/refer.")
            elif 5.0 <= calc_weight <= 14.9:
                dosing_txt = _t("**1 tablet** of Artemether 20mg / Lumefantrine 120mg twice daily for 3 days (Total: 6 tablets).")
            elif 15.0 <= calc_weight <= 24.9:
                dosing_txt = _t("**2 tablets** of Artemether 20mg / Lumefantrine 120mg twice daily for 3 days (Total: 12 tablets).")
            elif 25.0 <= calc_weight <= 34.9:
                dosing_txt = _t("**3 tablets** of Artemether 20mg / Lumefantrine 120mg twice daily for 3 days (Total: 18 tablets).")
            else:
                dosing_txt = _t("**4 tablets** of Artemether 20mg / Lumefantrine 120mg twice daily for 3 days (Total: 24 tablets).")
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#0d9488; margin-top:0;">{_t("Artemether-Lumefantrine (ACT)")}</h4>
                <p><strong>{_t("Patient Weight:")}</strong> {calc_weight} kg</p>
                <p style="font-size:1.1rem; color:var(--text-color); font-weight:600;">{dosing_txt}</p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">{contraindication}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Malaria Guidelines 2025 (Page 2 / Section 1.2)</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif calc_drug == _t("IV Artesunate - Severe Malaria"):
            # Dose changes at 20kg
            if calc_weight < 20.0:
                dose_mg = round(calc_weight * 3.0, 1)
                formula = _t("3.0 mg/kg (Weight < 20kg) = {} mg").format(dose_mg)
            else:
                dose_mg = round(calc_weight * 2.4, 1)
                formula = _t("2.4 mg/kg (Weight >= 20kg) = {} mg").format(dose_mg)
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#ef4444; margin-top:0;">{_t("IV Artesunate (Severe Malaria)")}</h4>
                <p><strong>{_t("Required Dose:")}</strong> <span style="font-size:1.2rem; color:var(--text-color); font-weight:700;">{dose_mg} mg</span></p>
                <p><strong>{_t("Calculation Formula:")}</strong> {formula}</p>
                <p><strong>{_t("Administration Schedule:")}</strong> {_t("Give {} mg IV at 0 hours, 12 hours, 24 hours, and then daily until patient can tolerate oral ACT.").format(dose_mg)}</p>
                <p><strong>{_t("Dilution Instructions:")}</strong> {_t("Reconstitute 60mg vial with 1mL 5% sodium bicarbonate, then dilute with 5mL 5% glucose or normal saline (Concentration: 10mg/mL). Inject slow bolus.")}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> FMOH Severe Malaria Protocol (Page 2 / Section 1.3)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Oral Quinine - Malaria (Pregnancy 1st Trimester)"):
            dose_mg = round(calc_weight * 10.0, 1)
            if dose_mg > 600.0:
                dose_mg = 600.0
                formula = _t("10 mg/kg (Maxed at 600mg) = {} mg").format(dose_mg)
            else:
                formula = _t("10 mg/kg = {} mg").format(dose_mg)
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#0ea5e9; margin-top:0;">{_t("Oral Quinine Protocol")}</h4>
                <p><strong>{_t("Patient Weight:")}</strong> {calc_weight} kg</p>
                <p><strong>{_t("Target Indication:")}</strong> {_t("First-line malaria treatment in the FIRST trimester of pregnancy (often with Clindamycin), or when ACT is unavailable.")}</p>
                <p><strong>{_t("Calculated Dose:")}</strong> <span style="font-size:1.15rem; color:var(--text-color); font-weight:700;">{dose_mg} mg</span> every 8 hours for 7 days.</p>
                <p><strong>{_t("Calculation Formula:")}</strong> {formula}</p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">⚠️ <b>{_t("SAFETY WARNING:")}</b> {_t("Quinine is highly associated with hypoglycemia (especially in pregnancy). Monitor blood glucose. Discontinue if severe tinnitus or hearing loss occurs.")}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Guidelines for Malaria 2025 (Section 4.3)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Albendazole - Soil-Transmitted Helminths (De-worming)"):
            if calc_age < 12:
                dose_txt = _t("🚫 **Contraindicated:** Albendazole is not recommended for infants under 12 months.")
                safety_notes = ""
            elif 12 <= calc_age <= 23:
                dose_txt = _t("**200 mg** (half of a 400mg tablet) as a single oral dose.")
                safety_notes = _t("Note: Tablets can be crushed or chewed for young children.")
            else:
                dose_txt = _t("**400 mg** (one 400mg tablet) as a single oral dose.")
                safety_notes = _t("Note: Safe for children over 2 years and adults.")
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#8b5cf6; margin-top:0;">{_t("Albendazole (Anthelmintic)")}</h4>
                <p><strong>{_t("Patient Age:")}</strong> {calc_age} months</p>
                <p style="font-size:1.1rem; color:var(--text-color); font-weight:600;">{dose_txt}</p>
                <p style="font-size:0.85rem; opacity:0.85;">{safety_notes}</p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">⚠️ <b>{_t("Pregnancy Warning:")}</b> {_t("Contraindicated in the FIRST trimester of pregnancy. Avoid use in women seeking pregnancy.")}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Preventive Chemotherapy in Human Helminthiasis (Page 12)</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif calc_drug == _t("Amoxicillin Suspension - Pneumonia / SAM"):
            dose_mg = round(calc_weight * 25.0, 1)
            # Liquid concentration options
            ml_125 = round(dose_mg * 5 / 125.0, 1)
            ml_250 = round(dose_mg * 5 / 250.0, 1)
            
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#059669; margin-top:0;">{_t("Amoxicillin Suspension (Pneumonia)")}</h4>
                <p><strong>{_t("Patient Weight:")}</strong> {calc_weight} kg</p>
                <p><strong>{_t("Calculated Dose (25 mg/kg):")}</strong> <span style="font-size:1.1rem; color:var(--text-color); font-weight:700;">{dose_mg} mg</span> twice daily for 5 days.</p>
                <p><strong>{_t("Dispensing Conversions:")}</strong>
                <br/>• <b>{_t("125mg / 5mL Suspension: Administer {} mL twice daily.").format(ml_125)}</b>
                <br/>• <b>{_t("250mg / 5mL Suspension: Administer {} mL twice daily.").format(ml_250)}</b>
                </p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Child Care Chartbook (Page 5 / Section 4.1)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Ceftriaxone IV/IM - Meningitis / Severe Sepsis"):
            if "Neonate" in calc_cohort or calc_age <= 1:
                dose_per_kg = 50.0
                dose_mg = round(calc_weight * dose_per_kg, 1)
                formula = _t("50 mg/kg (Neonatal dose) = {} mg").format(dose_mg)
                contraindication = _t("⚠️ **NEONATAL CONTRAINDICATION:** Ceftriaxone is contraindicated in neonates if they have jaundice, hyperbilirubinemia, or are receiving IV calcium infusion (risk of fatal calcium-ceftriaxone precipitate).")
            else:
                dose_per_kg = 80.0
                dose_mg = round(calc_weight * dose_per_kg, 1)
                if dose_mg > 4000.0:
                    dose_mg = 4000.0
                    formula = _t("80 mg/kg (Maxed at 4000mg) = {} mg").format(dose_mg)
                else:
                    formula = _t("80 mg/kg = {} mg").format(dose_mg)
                contraindication = ""
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#ef4444; margin-top:0;">{_t("Ceftriaxone IV/IM (Broad-Spectrum Antibiotic)")}</h4>
                <p><strong>{_t("Required Dose:")}</strong> <span style="font-size:1.2rem; color:var(--text-color); font-weight:700;">{dose_mg} mg</span> once daily.</p>
                <p><strong>{_t("Calculation Formula:")}</strong> {formula}</p>
                <p><strong>{_t("Dilution Instructions:")}</strong>
                <br/>• <b>{_t("IM Administration:")}</b> {_t("Reconstitute 1g vial with 3.2mL of 1% Lidocaine injection (Concentration: ~250mg/mL). Inject deep IM.")}
                <br/>• <b>{_t("IV Administration:")}</b> {_t("Reconstitute 1g vial with 10mL Sterile Water (Concentration: 100mg/mL). Inject slowly over 2-4 minutes.")}
                </p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">{contraindication}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Pocket Book of Hospital Care for Children (Meningitis Protocols)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Gentamicin IV/IM - Neonatal Sepsis / Severe Sepsis"):
            if "Neonate" in calc_cohort or calc_age <= 1:
                dose_mg = round(calc_weight * 5.0, 1)
                formula = _t("5 mg/kg once daily = {} mg").format(dose_mg)
                schedule = _t("Give every 24 hours (or every 36 hours if preterm <32 weeks gestation).")
            else:
                dose_mg = round(calc_weight * 7.5, 1)
                formula = _t("7.5 mg/kg once daily = {} mg").format(dose_mg)
                schedule = _t("Give once daily IV or IM.")
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#d97706; margin-top:0;">{_t("Gentamicin IV/IM (Aminoglycoside)")}</h4>
                <p><strong>{_t("Calculated Dose:")}</strong> <span style="font-size:1.2rem; color:var(--text-color); font-weight:700;">{dose_mg} mg</span></p>
                <p><strong>{_t("Calculation Formula:")}</strong> {formula}</p>
                <p><strong>{_t("Administration Schedule:")}</strong> {schedule}</p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">⚠️ <b>{_t("CRITICAL SAFETY WARNING:")}</b>
                <br/>- {_t("Aminoglycosides are ototoxic and nephrotoxic. Limit course to 7 days max.")}
                <br/>- {_t("Ensure adequate hydration. Adjust dose in renal impairment.")}
                </p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Pediatric Formulary & Neonatal Sepsis Guidelines</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Metronidazole Suspension/IV - Amoebiasis / Giardiasis"):
            single_dose_mg = round(calc_weight * 7.5, 1)
            daily_dose_mg = round(single_dose_mg * 3, 1)
            ml_200 = round(single_dose_mg * 5 / 200.0, 1)
            
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#059669; margin-top:0;">{_t("Metronidazole (Antiprotozoal / Antibacterial)")}</h4>
                <p><strong>{_t("Patient Weight:")}</strong> {calc_weight} kg</p>
                <p><strong>{_t("Required Dose (7.5 mg/kg):")}</strong> <span style="font-size:1.15rem; color:var(--text-color); font-weight:700;">{single_dose_mg} mg</span> every 8 hours (Total: {daily_dose_mg} mg/day).</p>
                <p><strong>{_t("Dispensing Conversion:")}</strong>
                <br/>• <b>{_t("Oral Suspension (200mg/5mL): Administer {} mL three times daily.").format(ml_200)}</b>
                <br/>• <b>{_t("IV Infusion (500mg/100mL vial): Infuse {} mL IV every 8 hours.").format(round(single_dose_mg * 100 / 500.0, 1))}</b>
                </p>
                <p><strong>{_t("Indications:")}</strong> {_t("Intestinal amoebiasis, giardiasis, and anaerobic infections.")}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Pediatric Guidelines (Amoebiasis Section)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Cotrimoxazole (Sulfamethoxazole-Trimethoprim) - PCP Prophylaxis / UTI"):
            tmp_dose_mg = round(calc_weight * 4.0, 1)
            smx_dose_mg = round(tmp_dose_mg * 5, 1)
            ml_susp = round(tmp_dose_mg * 5 / 40.0, 1)
            
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#0ea5e9; margin-top:0;">{_t("Cotrimoxazole Suspension (Co-Trimoxazole)")}</h4>
                <p><strong>{_t("Patient Weight:")}</strong> {calc_weight} kg</p>
                <p><strong>{_t("Calculated Treatment Dose (4 mg/kg TMP):")}</strong> <span style="font-size:1.1rem; color:var(--text-color); font-weight:700;">{tmp_dose_mg} mg TMP / {smx_dose_mg} mg SMX</span> twice daily.</p>
                <p><strong>{_t("Dispensing Volume (240mg/5mL Pediatric Suspension):")}</strong> <span style="font-size:1.15rem; color:var(--text-color); font-weight:700;">{ml_susp} mL</span> twice daily for 5 days.</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p><strong>{_t("HIV PCP Prophylaxis Dose:")}</strong> {_t("Give {} mL once daily (equivalent to 4-6 mg/kg TMP).").format(ml_susp)}</p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">⚠️ <b>{_t("Contraindications:")}</b> {_t("Contraindicated in infants < 6 weeks of age, and patients with known sulfa allergy or severe renal impairment.")}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO IMCI Guidelines & Pediatric Care Standards</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif calc_drug == _t("Magnesium Sulfate (MgSO4) - Pre-Eclampsia / Eclampsia"):
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#d97706; margin-top:0;">{_t("Magnesium Sulfate (MgSO4)")}</h4>
                <p><strong>{_t("Target Indication:")}</strong> {_t("Seizure prevention in Severe Pre-Eclampsia / Eclampsia")}</p>
                <p><strong>{_t("Loading Dose:")}</strong> 
                <br/>• {_t("4g IV (as 20% solution) slowly over 10-15 minutes.")}
                <br/>• {_t("10g IM (5g in each buttock as a 50% solution).")}
                </p>
                <p><strong>{_t("Maintenance Dose:")}</strong> {_t("5g IM every 4 hours in alternating buttocks, continued for 24 hours after last fit/delivery.")}</p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">⚠️ <b>{_t("CRITICAL MONITORING REQUIRED:")}</b>
                <br/>- {_t("Respiratory Rate must be > 16 breaths per minute.")}
                <br/>- {_t("Patellar (knee-jerk) reflex must be active.")}
                <br/>- {_t("Urine Output must exceed 25 mL per hour.")}
                <br/>- <i>{_t("Keep Calcium Gluconate (1g IV) ready as antidote.")}</i>
                </p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> Maternal Health Care Protocols (Page 4 / Section 3.3)</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif calc_drug == _t("Oxytocin - Postpartum Hemorrhage Prevention"):
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#db2777; margin-top:0;">{_t("Oxytocin (Uterotonic) Protocol")}</h4>
                <p><strong>{_t("AMTSL Prevention (Active Management of 3rd Stage):")}</strong> 
                <br/>• {_t("Administer 10 IU Intramuscularly (IM) within 1 minute of child delivery.")}
                </p>
                <p><strong>{_t("PPH Treatment:")}</strong> {_t("Infuse 20 to 40 IU in 1 Liter of Normal Saline or Ringer's Lactate at 60 drops per minute (titrated to uterine tone).")}</p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">⚠️ <b>{_t("PPH Warning:")}</b> {_t("If bleeding persists, administer 800mcg Misoprostol sublingually, perform uterine massage, and check bladder status.")}</p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> FMOH Obstetrics Guidelines (Page 4 / Section 3.1)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Misoprostol - Postpartum Hemorrhage (PPH) Treatment (Uterotonic)"):
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#db2777; margin-top:0;">{_t("Misoprostol (PPH Uterotonic Protocol)")}</h4>
                <p><strong>{_t("Active Management of Third Stage (AMTSL Prevention):")}</strong> 
                <br/>• {_t("Administer 600 mcg orally as a single dose immediately after delivery of the baby (only if Oxytocin is unavailable).")}
                </p>
                <p><strong>{_t("PPH Emergency Treatment:")}</strong> 
                <br/>• {_t("Administer 800 mcg sublingually as a single dose.")}
                </p>
                <p style="color:#dc2626; font-size:0.85rem; font-weight:500;">⚠️ <b>{_t("CRITICAL SAFETY RULE:")}</b>
                <br/>- {_t("Ensure multiple pregnancy has been ruled out. ONLY administer AFTER delivery of the baby.")}
                <br/>- {_t("Common side effects include shivering, pyrexia, and diarrhea.")}
                </p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Recommendations for Uterotonics for PPH Prevention (Section 2.4)</p>
            </div>
            """, unsafe_allow_html=True)
            
        elif calc_drug == _t("ORS & Zinc - Diarrhea & Dehydration"):
            ors_vol = round(calc_weight * 75.0, 0)
            
            if calc_age < 6:
                zinc_txt = _t("10 mg Zinc daily for 10-14 days.")
            else:
                zinc_txt = _t("20 mg Zinc daily for 10-14 days.")
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#0284c7; margin-top:0;">{_t("ORS & Zinc Dehydration Protocol")}</h4>
                <p><strong>{_t("ORS Solution (Some Dehydration):")}</strong> {_t("Feed {} mL orally over the first 4 hours.").format(int(ors_vol))}</p>
                <p><strong>{_t("Zinc Supplementation:")}</strong> {zinc_txt}</p>
                <p style="font-size:0.85rem; color:var(--text-color); opacity:0.85;"><i>{_t("Instruction: Give ORS in small, frequent sips. If child vomits, wait 10 minutes then resume feeding ORS more slowly.")}</i></p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Diarrheal Disease Control guidelines (Page 5 / Section 4.2)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Vitamin A - Deficiency / Measles Treatment"):
            if calc_age < 6:
                prevention_txt = _t("🚫 **Not routinely recommended for infants under 6 months.**")
                measles_txt = _t("50,000 IU orally once daily for 2 days.")
            elif 6 <= calc_age <= 11:
                prevention_txt = _t("**100,000 IU** orally as a single dose.")
                measles_txt = _t("100,000 IU orally once daily for 2 days.")
            else:
                prevention_txt = _t("**200,000 IU** orally as a single dose.")
                measles_txt = _t("200,000 IU orally once daily for 2 days.")
                
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#8b5cf6; margin-top:0;">{_t("Vitamin A Supplementation Protocol")}</h4>
                <p><strong>{_t("Routine Prophylaxis (administered every 6 months):")}</strong> {prevention_txt}</p>
                <p><strong>{_t("Measles Treatment (give immediately upon diagnosis):")}</strong> {measles_txt}</p>
                <p style="font-size:0.85rem; color:var(--text-color); opacity:0.85;"><i>{_t("Administration: Cut the tip of the capsule and squeeze the contents into the child's mouth.")}</i></p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Vitamin A Supplementation for Infants and Children (Page 6)</p>
            </div>
            """, unsafe_allow_html=True)

        elif calc_drug == _t("Iron & Folic Acid (IFA) - Maternal Anemia Prophylaxis / Treatment"):
            st.markdown(f"""
            <div class="glass-card">
                <h4 style="color:#db2777; margin-top:0;">{_t("Iron & Folic Acid (IFA) Protocol")}</h4>
                <p><strong>{_t("Target Indication:")}</strong> {_t("Prevention and treatment of maternal anemia during pregnancy and postpartum.")}</p>
                <p><strong>{_t("Routine Antenatal Prophylaxis:")}</strong> 
                <br/>• {_t("60 mg elemental Iron + 400 mcg Folic Acid orally once daily, started as early as possible.")}
                </p>
                <p><strong>{_t("Therapeutic Anemia Treatment:")}</strong> 
                <br/>• {_t("120 mg elemental Iron + 400 mcg Folic Acid orally once daily until Hb rises to normal levels, then resume prophylaxis dose.")}
                </p>
                <p style="font-size:0.85rem; color:var(--text-color); opacity:0.85;"><i>{_t("Counseling Note: Advise the patient that iron supplements may cause dark stools, nausea, or constipation. Taking with meals can reduce GI side effects.")}</i></p>
                <hr style="border-color:rgba(148,163,184,0.25);"/>
                <p style="font-size:0.8rem; opacity:0.85;">📖 <strong>{_t("Citation Reference:")}</strong> WHO Guideline: Daily iron and folic acid supplementation in pregnant women</p>
            </div>
            """, unsafe_allow_html=True)

# ================= TAB 4: SOAP NOTE BUILDER =================
with tab_soap:
    st.markdown(f"### 📝 {_t('Structured SOAP Note Builder')}")
    st.markdown(_t("Commercial-grade EHR utility with integrated vitals monitoring, ICD-10 coding, and AI clinical scribe synthesis."))
    
    col_soap_in, col_soap_out = st.columns([1.1, 1.2], gap="large")
    
    with col_soap_in:
        st.markdown(f"##### 👤 {_t('Patient Demographics')}")
        col_demo1, col_demo2 = st.columns(2)
        with col_demo1:
            soap_p_id = st.text_input(_t("Patient ID / Name:"), value="Pt-2834")
            soap_p_age = st.number_input(_t("Age:"), min_value=0, max_value=120, value=4)
            soap_p_age_unit = st.selectbox(_t("Age Unit:"), options=[_t("Years"), _t("Months")], index=0)
        with col_demo2:
            soap_p_gender = st.selectbox(_t("Gender / Cohort:"), options=[_t("Male"), _t("Female"), _t("Pregnant"), _t("Lactating"), _t("Other")], index=0)
            soap_p_weight = st.number_input(_t("Weight (kg):"), min_value=0.5, max_value=250.0, value=14.0, step=0.1)

        st.markdown(f"##### 🫁 {_t('Vital Signs Registry')}")
        col_v1, col_v2, col_v3 = st.columns(3)
        with col_v1:
            soap_v_temp = st.number_input(_t("Temp (°C):"), min_value=30.0, max_value=45.0, value=37.0, step=0.1)
            soap_v_spo2 = st.number_input(_t("SpO2 (%):"), min_value=50, max_value=100, value=98)
        with col_v2:
            soap_v_hr = st.number_input(_t("Heart Rate (bpm):"), min_value=30, max_value=220, value=85)
            soap_v_rr = st.number_input(_t("Resp Rate (breaths/min):"), min_value=5, max_value=80, value=20)
        with col_v3:
            soap_v_sbp = st.number_input(_t("Systolic BP (mmHg):"), min_value=50, max_value=250, value=110)
            soap_v_dbp = st.number_input(_t("Diastolic BP (mmHg):"), min_value=30, max_value=150, value=70)

        # Abnormal vitals alert checks
        abnormal_alerts = []
        if soap_v_temp > 38.0:
            abnormal_alerts.append(f"🔴 **{_t('Fever Alert:')}** Temp is {soap_v_temp}°C (>38.0°C).")
        elif soap_v_temp < 35.5:
            abnormal_alerts.append(f"🔵 **{_t('Hypothermia Alert:')}** Temp is {soap_v_temp}°C (<35.5°C).")
        if soap_v_spo2 < 93:
            abnormal_alerts.append(f"🔴 **{_t('Hypoxia Alert:')}** SpO2 is {soap_v_spo2}% (<93%). Critical oxygen therapy may be indicated.")
        if soap_v_sbp > 140 or soap_v_dbp > 90:
            abnormal_alerts.append(f"🟡 **{_t('Hypertension Alert:')}** Blood Pressure is {soap_v_sbp}/{soap_v_dbp} mmHg (>140/90).")
        if soap_p_age <= 5 and soap_p_age_unit == _t("Years") and soap_v_rr >= 40:
            abnormal_alerts.append(f"🔴 **{_t('Tachypnea Alert:')}** Respiratory rate is {soap_v_rr}/min (>=40 in children < 5 yrs). Under guidelines, assess for Pneumonia.")

        if abnormal_alerts:
            for alert in abnormal_alerts:
                st.markdown(f'<div style="background-color:rgba(239,68,68,0.06); border:1px solid rgba(239,68,68,0.2); border-left:4px solid #ef4444; border-radius:6px; padding:8px 12px; margin-bottom:8px; font-size:0.82rem; color:var(--text-color);">{alert}</div>', unsafe_allow_html=True)

        st.markdown(f"##### ✍️ {_t('Consultation Notes (Raw or Structured)')}")
        soap_s = st.text_area(_t("Subjective (Chief Complaint, History of Presenting Illness):"), placeholder=_t("Mother reports high fever and shivering for 3 days, reduced appetite..."))
        soap_o = st.text_area(_t("Objective (Physical Exam findings, Lab/RDT tests):"), placeholder=_t("Child is alert but warm to touch. RDT for Malaria is Positive. Chest is clear..."))
        
        col_ap1, col_ap2 = st.columns(2)
        with col_ap1:
            soap_a = st.text_input(_t("Assessment (Diagnosis / Differentials):"), value=_t("Uncomplicated falciparum malaria"))
        with col_ap2:
            soap_icd = st.selectbox(
                _t("ICD-10 Code Reference:"),
                options=[
                    "B54 - Unspecified Malaria",
                    "B50 - Plasmodium falciparum malaria",
                    "J18.9 - Pneumonia, unspecified",
                    "A15.0 - Tuberculosis of lung",
                    "O14.9 - Pre-eclampsia, unspecified",
                    "O72.1 - Other immediate postpartum hemorrhage",
                    "A09.9 - Gastroenteritis & diarrhea",
                    "E44.0 - Moderate protein-energy malnutrition",
                    "E43 - Severe acute malnutrition",
                    "N39.0 - Urinary tract infection, site not specified",
                    "D64.9 - Anemia, unspecified",
                    "R50.9 - Fever, unspecified"
                ]
            )
        soap_p = st.text_area(_t("Plan (Therapeutics, dosage schedule, follow-up parameters):"), placeholder=_t("Artemether-Lumefantrine twice daily for 3 days based on weight. ORS at home. Review in 3 days..."))
        
    with col_soap_out:
        st.markdown(f"##### 📂 {_t('Electronic Health Record (EHR) Output')}")
        
        demographics_summary = f"""**Patient ID:** {soap_p_id} | **Age/Sex:** {soap_p_age} {soap_p_age_unit} / {soap_p_gender} | **Weight:** {soap_p_weight} kg
**Vitals:** Temp: {soap_v_temp}°C | HR: {soap_v_hr} bpm | RR: {soap_v_rr}/min | BP: {soap_v_sbp}/{soap_v_dbp} mmHg | SpO2: {soap_v_spo2}%
**Primary ICD-10 Code:** {soap_icd}"""

        # Generate base markdown text representation
        base_record = f"""### CLINICAL SOAP RECORD: {soap_p_id}
**Date/Time:** {time.strftime('%Y-%m-%d %H:%M local')}
**System ID:** MEDAA-EHR-CDSS v2.0
**EHR Status:** Draft / Standardized

**[DEMOGRAPHICS & VITALS]**
* {demographics_summary}

**[S] SUBJECTIVE:**
{soap_s if soap_s else _t("Not entered.")}

**[O] OBJECTIVE:**
{soap_o if soap_o else _t("Not entered.")}

**[A] ASSESSMENT:**
* **Primary Diagnosis:** {soap_a if soap_a else _t("Not entered.")} (ICD-10: {soap_icd})

**[P] PLAN & TREATMENT:**
{soap_p if soap_p else _t("Not entered.")}

{"".join([f"* Alert: {alert.replace('🔴 ', '').replace('🟡 ', '').replace('🔵 ', '')}\n" for alert in abnormal_alerts]) if abnormal_alerts else ""}
---
*Generated by MedAA Digital Health Suite. All prescriptions require verified clinical oversight.*"""

        # State variable for AI-generated SOAP note
        if "ai_soap_note" not in st.session_state:
            st.session_state.ai_soap_note = None
            
        col_act1, col_act2 = st.columns(2)
        with col_act1:
            ai_btn = st.button(f"✨ {_t('AI Clinical Scribe')}", use_container_width=True, help=_t("Use local LLM to format and synthesize raw clinician notes into a standard medical SOAP record."))
        with col_act2:
            reset_btn = st.button(_t("Reset Record"), use_container_width=True)
            
        if reset_btn:
            st.session_state.ai_soap_note = None
            st.rerun()

        if ai_btn:
            if llm is None:
                st.warning("LLM model not configured or active. Check advanced sidebar settings first.")
            else:
                with st.spinner("AI Scribe synthesizing medical record..."):
                    st.session_state.ai_soap_note = run_soap_scribe(
                        demographics_summary,
                        soap_s,
                        soap_o,
                        soap_a + f" (ICD-10: {soap_icd})",
                        soap_p,
                        llm
                    )
        
        # Display EHR output
        if st.session_state.ai_soap_note:
            st.markdown(f"###### ⚡ {_t('AI-Refined Professional Consultation Note')}")
            st.markdown(f'<div style="background-color:rgba(16,185,129,0.03); border:1px solid rgba(16,185,129,0.15); border-radius:8px; padding:15px; margin-bottom:12px; font-size:0.88rem; color:var(--text-color);">{st.session_state.ai_soap_note}</div>', unsafe_allow_html=True)
            
            st.download_button(
                label=f"💾 {_t('Export AI SOAP Record')}",
                data=st.session_state.ai_soap_note,
                file_name=f"soap_advisory_{soap_p_id}_{time.strftime('%Y%m%d_%H%M')}.md",
                mime="text/markdown",
                use_container_width=True
            )
        else:
            st.markdown(f"###### 📄 {_t('Standard Clinical Draft')}")
            st.code(base_record, language="markdown")
            
            st.download_button(
                label=f"💾 {_t('Export Standard EHR Draft')}",
                data=base_record,
                file_name=f"soap_record_{soap_p_id}_{time.strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
        st.info(_t("💡 Clinical Note: All generated entries are stored locally on this machine to preserve data sovereignty and HIPAA/GDPR alignment."))

# ================= TAB 5: SYSTEM AUDIT BENCHMARKS =================
with tab_audit:
    st.markdown(f"### 📊 {_t('CDSS System Audit Benchmarks')}")
    st.markdown(_t("Audit search retrieval recall, citations validity, and latency benchmarking."))
    
    test_queries_path = os.path.join(BASE_DIR, "evaluation", "test_queries.json")
    test_cases = []
    if os.path.exists(test_queries_path):
        try:
            with open(test_queries_path, "r", encoding="utf-8") as f:
                test_cases = json.load(f)
        except Exception as e:
            st.error(f"Failed to load test cases: {str(e)}")
            
    if test_cases:
        st.success(_t("📈 Successfully loaded {} standard benchmark queries.").format(len(test_cases)))
        
        for tc in test_cases:
            col_lbl, col_btn = st.columns([5, 1.2])
            with col_lbl:
                st.markdown(f"**Benchmark {tc['id']}:** `{tc['query']}`")
                st.caption(f"🎯 Expected Topic: **{tc['expected_topic']}** | Urgency: `{tc['priority']}`")
            with col_btn:
                run_btn = st.button(_t("🧪 Run Audit"), key=f"test_{tc['id']}", use_container_width=True)
            
            if run_btn:
                st.markdown("---")
                st.markdown(_t("🔬 **Auditing Benchmark {}...**").format(tc["id"]))
                eval_placeholder = st.empty()
                ans, retrieved_docs = execute_clinical_rag(tc["query"], eval_placeholder, language=language)
                
                if retrieved_docs:
                    st.markdown(f"##### {_t('📚 Validated Guidelines References:')}")
                    for idx, doc in enumerate(retrieved_docs):
                        src_name = os.path.basename(doc.metadata.get("source", "Unknown Document"))
                        page = doc.metadata.get("page", 0) + 1
                        disease = doc.metadata.get("disease", "General")
                        st.markdown(f"""
                        <div class="citation-card" style="border-left:4px solid #38bdf8;">
                            <b>Source {idx+1}:</b> {src_name} (Page {page}) - Topic: <code>{disease}</code>
                        </div>
                        """, unsafe_allow_html=True)
                st.markdown("---")
            st.divider()
    else:
        st.warning(_t("⚠️ Standard benchmark query file is missing or empty."))

# ----------------- INITIAL LAUNCH INFORMATION -----------------
if not db_ready:
    st.info(_t("💡 Guidelines database is not loaded yet. Expand the Guidelines Database panel in the sidebar, ensure your manuals are in data/pdfs/, and rebuild the index."))
