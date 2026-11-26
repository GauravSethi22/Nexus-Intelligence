"""
Streamlit UI for AI Query System
Quick chat interface with lineage visibility
"""

import streamlit as st
import sys
import json
import os
import threading
import time
from pathlib import Path
import base64

sys.path.insert(0, str(Path(__file__).parent))

from main_pipeline import AIQuerySystem
from layers.layer6_storyteller import QueryResponse, LineageTrace
from document_processor import classify_file
from datetime import datetime, timezone
import tempfile

from dotenv import load_dotenv
load_dotenv()

import pymongo
import bcrypt

# Must be the first Streamlit command. get_db() uses st.cache_resource.
st.set_page_config(
    page_title="Nexus Intelligence",
    page_icon=":material/database:",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def get_db():
    mongo_uri = os.environ.get("MONGO_URI")
    client = pymongo.MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
    return client["nexus_intelligence"]

db = get_db()
users_collection = db["users"]
chats_collection = db["chat_histories"]

def save_chat_sessions():
    """Serialize, OPTIMIZE, and save chat sessions to MongoDB."""
    user_email = st.session_state.get("user_email")
    if not user_email:
        return

    MAX_SESSIONS = 10
    try:
        session_keys = list(st.session_state.chat_sessions.keys())
        if len(session_keys) > MAX_SESSIONS:
            for old_key in session_keys[:-MAX_SESSIONS]:
                del st.session_state.chat_sessions[old_key]

        serializable_sessions = {}
        for session_id, messages in st.session_state.chat_sessions.items():
            serializable_messages = []
            for msg in messages:
                ser_msg = {"role": msg["role"], "content": msg["content"]}
                if "feedback" in msg:
                    ser_msg["feedback"] = msg["feedback"]
                if "raw_docs" in msg and msg["raw_docs"]:
                    slim_docs = []
                    for doc in msg["raw_docs"][:8]:
                        meta = doc.get("metadata") or {}
                        slim_docs.append({
                            "id": doc.get("id", ""),
                            "content": (doc.get("content") or "")[:400],
                            "metadata": {
                                "file_name": meta.get("file_name", ""),
                                "chunk_index": str(meta.get("chunk_index", "")),
                                "total_chunks": str(meta.get("total_chunks", "")),
                            },
                        })
                    ser_msg["raw_docs"] = slim_docs
                if msg.get("raw_results"):
                    slim_rows = []
                    for row in list(msg["raw_results"])[:80]:
                        slim_rows.append({
                            str(key): (
                                value.isoformat() if hasattr(value, "isoformat")
                                else float(value) if hasattr(value, "as_tuple")
                                else value
                            )
                            for key, value in row.items()
                        })
                    ser_msg["raw_results"] = slim_rows
                if "lineage" in msg and msg["lineage"]:
                    lin = msg["lineage"]
                    if hasattr(lin, 'to_dict'): lin_dict = lin.to_dict()
                    else: lin_dict = lin
                    ser_msg["lineage"] = {
                        "query": lin_dict.get("query", ""),
                        "route": lin_dict.get("route", ""),
                        "sql_run": lin_dict.get("sql_run", ""),
                        "tables_used": lin_dict.get("tables_used") or [],
                        "schemas_retrieved": lin_dict.get("schemas_retrieved") or [],
                        "documents_retrieved": lin_dict.get("documents_retrieved") or [],
                        "cache_hit": lin_dict.get("cache_hit", False),
                        "execution_time_ms": lin_dict.get("execution_time_ms", 0),
                        "trace_id": lin_dict.get("trace_id", ""),
                    }
                if msg.get("trace_id"):
                    ser_msg["trace_id"] = msg["trace_id"]
                serializable_messages.append(ser_msg)
            serializable_sessions[session_id] = serializable_messages

        chats_collection.update_one(
            {"email": user_email},
            {"$set": {
                "chat_sessions": serializable_sessions,
                "session_counter": st.session_state.session_counter
            }},
            upsert=True
        )
    except Exception as e:
        st.error(f"Background Save failed: {e}")

def load_chat_sessions():
    user_email = st.session_state.get("user_email")
    if not user_email:
        _reset_local_session()
        return

    try:
        user_data = chats_collection.find_one({"email": user_email})
        if user_data and "chat_sessions" in user_data:
            sessions = user_data["chat_sessions"]
            st.session_state.session_counter = user_data.get("session_counter", 1)

            for session_id, messages in sessions.items():
                for msg in messages:
                    if "lineage" in msg and msg["lineage"]:
                        lin_data = msg["lineage"]
                        msg["lineage"] = LineageTrace(
                            query=lin_data.get("query", ""),
                            route=lin_data.get("route", ""),
                            sql_run=lin_data.get("sql_run", None),
                            tables_used=lin_data.get("tables_used") or [],
                            schemas_retrieved=lin_data.get("schemas_retrieved") or [],
                            documents_retrieved=lin_data.get("documents_retrieved") or [],
                            cache_hit=lin_data.get("cache_hit", False),
                            cache_similarity=None,
                            execution_time_ms=lin_data.get("execution_time_ms", 0),
                            timestamp="",
                            trace_id=lin_data.get("trace_id", "") or msg.get("trace_id", ""),
                        )
                        msg["trace_id"] = lin_data.get("trace_id", "") or msg.get("trace_id", "")

            st.session_state.chat_sessions = sessions
            if sessions:
                st.session_state.current_session_id = list(sessions.keys())[-1]
            else:
                _reset_local_session()
        else:
            _reset_local_session()
    except Exception as e:
        st.error(f"Failed to load chat sessions: {e}")
        _reset_local_session()

def _reset_local_session():
    st.session_state.chat_sessions = {"Session 1": []}
    st.session_state.current_session_id = "Session 1"
    st.session_state.session_counter = 1


def inject_custom_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* --- NEW ANIMATIONS FOR WELCOME SCREEN --- */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes float {
    0% { transform: translateY(0px); }
    50% { transform: translateY(-8px); }
    100% { transform: translateY(0px); }
}
@keyframes gradientFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* --- BASE APP STYLES --- */
.stApp { background: #f8fafc !important; color: #0f172a !important; }
[data-testid="stHeader"], header[data-testid="stHeader"] { background-color: #f8fafc !important; }
.stApp p, .stApp label, .stMarkdown p, .stTextInput label, .stTextArea label, h1, h2, h3, h4, h5, h6 { font-family: 'Inter', system-ui, sans-serif !important; }
.block-container { padding-top: 1.5rem !important; padding-bottom: 4rem !important; max-width: 860px !important; }

/* --- SIDEBAR CSS --- */
[data-testid="stSidebar"] { background: #f1f5f9 !important; border-right: 1px solid #e2e8f0 !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] header { color: #0f172a !important; -webkit-text-fill-color: #0f172a !important; background: none !important; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label { color: #475569 !important; font-size: 0.85rem !important; }
[data-testid="stSidebar"] button[kind="tertiary"] { justify-content: flex-start !important; padding: 0.45rem 0.6rem !important; font-size: 0.84rem !important; color: #475569 !important; border-radius: 8px !important; transition: all 0.2s ease !important; border: none !important; }
[data-testid="stSidebar"] button[kind="tertiary"]:hover { color: #0f172a !important; background: rgba(15,23,42,0.07) !important; transform: translateX(2px) !important; }
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] button[kind="primary"] p, [data-testid="stSidebar"] button[kind="primary"] span { background: #0f172a !important; border: none !important; color: #f8fafc !important; -webkit-text-fill-color: #f8fafc !important; font-weight: 600 !important; border-radius: 10px !important; font-size: 0.88rem !important; }
[data-testid="stSidebar"] button[kind="primary"]:hover { background: #1e293b !important; box-shadow: 0 4px 12px rgba(15,23,42,0.2) !important; }

/* Pin Settings to Bottom */
[data-testid="stSidebar"] .stVerticalBlock:first-of-type { display: flex !important; flex-direction: column !important; height: calc(100vh - 4rem) !important; }
[data-testid="stSidebar"] .stVerticalBlock:first-of-type > div:last-child { margin-top: auto !important; padding-bottom: 1rem !important; }

/* --- CHAT MESSAGES --- */
[data-testid="stChatMessage"] { background: #ffffff !important; border: 1px solid #e2e8f0 !important; border-radius: 16px !important; padding: 1rem 1.25rem !important; margin-bottom: 0.6rem !important; animation: fadeInUp 0.3s ease-out !important; box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important; transition: box-shadow 0.2s ease !important; }
[data-testid="stChatMessage"]:hover { box-shadow: 0 3px 10px rgba(0,0,0,0.07) !important; }
[data-testid="stChatMessage"] p { color: #1e293b !important; font-size: 0.94rem !important; line-height: 1.8 !important; }

.nx-answer-meta { display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; margin: 0 0 0.7rem 0; }
.nx-pill { color: #ffffff; font-size: 0.72rem; font-weight: 650; letter-spacing: 0.02em; padding: 0.18rem 0.55rem; border-radius: 999px; line-height: 1.4; }
.nx-meta { color: #64748b; font-size: 0.75rem; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 999px; padding: 0.16rem 0.55rem; }
.nx-section { margin-bottom: 0.4rem; }
.nx-source-name { margin: 0.6rem 0 0.3rem 0; font-size: 0.8rem; font-weight: 650; color: #334155; }
.nx-source { margin: 0 0 0.4rem 0; padding: 0.75rem 0.9rem; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; color: #334155; font-size: 0.86rem; line-height: 1.55; white-space: pre-wrap; }

/* --- CHAT INPUT CORE STYLES --- */
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="textarea"] > div,
[data-testid="stChatInput"] textarea {
    background-color: transparent !important;
}

/* Chat input box border */
[data-testid="stChatInput"] > div:first-of-type {
    border: 1px solid #cbd5e1 !important;
    border-radius: 12px !important;
    box-shadow: none !important;
    background: #ffffff !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    display: flex !important;
    align-items: center !important;
}

[data-testid="stChatInput"] > div:first-of-type:focus-within {
    border-color: #334155 !important;
    box-shadow: 0 0 0 3px rgba(51,65,85,0.08) !important;
}

/* Flex-center the textarea wrapper so placeholder appears vertically centered */
[data-testid="stChatInput"] div[data-baseweb="textarea"] {
    display: flex !important;
    align-items: center !important;
    flex: 1 !important;
}

/* Textarea: left padding clears the + button; vertically centered */
[data-testid="stChatInput"] textarea {
    color: #0f172a !important;
    font-size: 0.93rem !important;
    padding-left: 50px !important;
    padding-top: 0 !important;
    padding-bottom: 0 !important;
    line-height: normal !important;
    display: flex !important;
    align-items: center !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8 !important;
    font-size: 0.93rem !important;
}

/* --- AI DISCLAIMER: sits below the entire input row, full width, centered --- */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPopover"]) {
    position: relative !important;
    margin-bottom: 28px !important;
    align-items: flex-end !important;
    gap: 0 !important;
}

div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPopover"])::after {
    content: "Nexus Intelligence is an AI and can make mistakes. Please verify important information.";
    position: absolute;
    top: calc(100% + 6px);
    left: 0;
    right: 0;
    text-align: center;
    font-size: 0.72rem;
    color: #94a3b8;
    font-family: 'Inter', sans-serif;
    letter-spacing: 0.2px;
    pointer-events: none;
    white-space: nowrap;
}

/* Hide the left column (popover column) entirely — button floats over input via absolute */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPopover"]) > div:first-child {
    position: absolute !important;
    left: 6px !important;
    bottom: 6px !important;
    z-index: 10 !important;
    width: auto !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    flex: none !important;
}

/* Right column (chat input) takes full width */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPopover"]) > div:last-child {
    flex: 1 !important;
    width: 100% !important;
    min-width: 0 !important;
}

/* --- + POPOVER BUTTON: small round button floating inside the input --- */
div[data-testid="stPopover"] > button {
    border-radius: 8px !important;
    border: none !important;
    background-color: transparent !important;
    box-shadow: none !important;
    height: 32px !important;
    width: 32px !important;
    min-width: 32px !important;
    max-width: 32px !important;
    padding: 0 !important;
    color: #94a3b8 !important;
    transition: all 0.15s ease !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 1.25rem !important;
    font-weight: 400 !important;
    font-family: 'Inter', sans-serif !important;
    line-height: 1 !important;
}
div[data-testid="stPopover"] > button:hover {
    background-color: #f1f5f9 !important;
    color: #334155 !important;
}
/* Hide the default chevron Streamlit appends to popover buttons */
div[data-testid="stPopover"] > button svg:last-of-type,
div[data-testid="stPopover"] > button div > svg { display: none !important; }

/* --- UNIFORM MULTI-LINE CARDS FOR RECENT QUERIES --- */
div:has(> #recent-chips-target) + div[data-testid="stHorizontalBlock"] .stButton > button {
    border-radius: 12px !important;
    padding: 1rem !important;
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    color: #334155 !important;
    font-size: 0.88rem !important;
    min-height: 85px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 2px 5px rgba(0,0,0,0.02) !important;
    transition: all 0.2s ease !important;
}
div:has(> #recent-chips-target) + div[data-testid="stHorizontalBlock"] .stButton > button p {
    white-space: normal !important;
    line-height: 1.4 !important;
    margin: 0 !important;
}
div:has(> #recent-chips-target) + div[data-testid="stHorizontalBlock"] .stButton > button:hover {
    border-color: #94a3b8 !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.06) !important;
    transform: translateY(-2px) !important;
    background: #f8fafc !important;
}
[data-testid="stForm"] { animation: fadeInUp 0.4s ease-out !important; }

/* --- MULTI-SELECT CONTEXT CHIPS (White & Slate) --- */
span[data-baseweb="tag"] {
    background-color: #ffffff !important;
    color: #475569 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    margin: 4px 4px 0 0 !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05) !important;
}
span[data-baseweb="tag"] span[title] {
    color: #475569 !important;
    font-size: 0.85rem !important;
    padding-left: 4px !important;
}
span[data-baseweb="tag"] svg {
    fill: #64748b !important;
    transition: fill 0.2s ease !important;
}
span[data-baseweb="tag"] div[role="button"]:hover svg {
    fill: #0f172a !important;
}
span[data-baseweb="tag"] div[role="button"]:hover {
    background-color: #f1f5f9 !important;
    border-radius: 50% !important;
}

/* --- RESPONSIVE TABLE FIX --- */
[data-testid="stChatMessage"] .stMarkdown table {
    display: block !important;
    max-width: 100% !important;
    overflow-x: auto !important;
    white-space: nowrap !important;
    border-collapse: collapse !important;
    margin-bottom: 0.5rem !important;
}
[data-testid="stChatMessage"] .stMarkdown table::-webkit-scrollbar { height: 6px; }
[data-testid="stChatMessage"] .stMarkdown table::-webkit-scrollbar-track { background: transparent; }
[data-testid="stChatMessage"] .stMarkdown table::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 10px; }
[data-testid="stChatMessage"] .stMarkdown table::-webkit-scrollbar-thumb:hover { background: #94a3b8; }

</style>
""", unsafe_allow_html=True)

def chunk_text(text: str, chunk_size: int = 300) -> list:
    words = text.split()
    return [' '.join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

def render_loading_screen():

    loading_html = """
<div style="position: fixed; top: 0; left: 0; right: 0; bottom: 0; width: 100%; height: 100%; z-index: 999999; background: #f8fafc; display: flex; flex-direction: column; align-items: center; justify-content: center; font-family: 'Inter', sans-serif;">
<div style="position: relative; z-index: 1; display: flex; flex-direction: column; align-items: center; padding: 4.5rem 5rem; background: #ffffff; border-radius: 24px; border: 1px solid #e2e8f0; box-shadow: 0 20px 40px rgba(15, 23, 42, 0.06); animation: fadeInUp 0.5s ease-out;">
<h2 style="font-size: 2.2rem; font-weight: 800; letter-spacing: -0.5px; margin-bottom: 0.5rem; line-height: 1.2; background: linear-gradient(270deg, #0f172a, #3b82f6, #0f172a); background-size: 200% 200%; -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: gradientFlow 4s ease infinite;">Nexus Intelligence</h2>
<p style="color: #475569; font-size: 1rem; font-weight: 500; margin-bottom: 2.5rem;">Initializing AI Query Engine</p>
<div style="width: 260px; height: 6px; background: #f1f5f9; border-radius: 8px; overflow: hidden; box-shadow: inset 0 1px 2px rgba(0,0,0,0.05);">
<div style="width: 100%; height: 100%; background: linear-gradient(90deg, transparent, #3b82f6, transparent); background-size: 200% 100%; animation: shimmer 1.5s infinite;"></div>
</div>
<p style="color: #64748b; font-size: 0.85rem; margin-top: 1.5rem; letter-spacing: 0.2px; font-weight: 500;">Connecting to databases, loading models & cache layers...</p>
</div>
</div>
<style>
@keyframes shimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }
@keyframes gradientFlow { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
@keyframes fadeInUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
</style>
"""
    st.markdown(loading_html, unsafe_allow_html=True)


def initialize_session_state():
    if "query_system" not in st.session_state:
        loading_placeholder = st.empty()
        with loading_placeholder.container():
            render_loading_screen()
        try:
            st.session_state.query_system = AIQuerySystem(load_sample_schemas=False)
        except Exception as e:
            st.error(f"Initialization failed: {str(e)}")
            st.session_state.query_system = None
        loading_placeholder.empty()

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if "chat_sessions" not in st.session_state:
        load_chat_sessions()
        st.session_state.active_filters = [st.session_state.current_session_id]

    if "target_sources" not in st.session_state:
        st.session_state.target_sources = []

    st.session_state.messages = st.session_state.chat_sessions[st.session_state.current_session_id]


def _files_for_sessions(user_docs, session_ids):
    """File names ingested in these chats. Older records without a session stay hidden."""
    wanted = set(session_ids or [])
    names = []
    for item in user_docs or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("file_name", "")).strip()
        if item.get("session_id") in wanted and name and name != "unknown" and name not in names:
            names.append(name)
    return names


def _doc_title(doc, index):
    meta = doc.get("metadata") or {}
    name = str(meta.get("file_name") or "").strip()
    if not name:
        raw = str(doc.get("id") or "")
        name = "Uploaded note" if "_chunk_" in raw else (raw or f"Source {index + 1}")
    try:
        part = int(meta.get("chunk_index")) + 1
        total = int(meta.get("total_chunks") or 0)
    except (TypeError, ValueError):
        return name
    if total > 1:
        return f"{name} · part {part} of {total}"
    return name


def _lineage_value(lineage, key, default=None):
    if lineage is None:
        return default
    if isinstance(lineage, dict):
        return lineage.get(key, default)
    return getattr(lineage, key, default)


def _source_cards(lineage, raw_docs, raw_results=None, answer=""):
    """Cards for what this answer actually used: SQL tables, then cited notes."""
    tables = [str(name) for name in (_lineage_value(lineage, "tables_used") or []) if name]
    if not tables and _lineage_value(lineage, "sql_run"):
        tables = [str(name) for name in (_lineage_value(lineage, "schemas_retrieved") or []) if name]
    route = str(_lineage_value(lineage, "route") or "").lower()
    rows = list(raw_results or [])
    columns = list(rows[0].keys()) if rows and isinstance(rows[0], dict) else []
    answer_text = (answer or "").lower()

    docs = [
        doc for doc in (raw_docs or [])
        if (doc.get("content") or "").strip() not in {"", "..."}
        and "Context hidden" not in str(doc.get("id") or "")
    ]
    cited = []
    for doc in docs:
        name = _doc_title(doc, 0).split(" · ")[0].lower()
        if name and name in answer_text:
            cited.append(doc)
    if cited:
        shown_docs = cited
    elif route == "rag" or not tables:
        shown_docs = docs
    else:
        shown_docs = []

    cards = []
    column_text = ", ".join(str(column) for column in columns[:8])
    if len(columns) > 8:
        column_text += f", +{len(columns) - 8} more"
    for table in tables:
        lines = [f"Read from the uploaded file {table}.csv."]
        if rows:
            lines.append(f"The result has {len(rows)} row{'s' if len(rows) != 1 else ''}.")
        if column_text:
            lines.append(f"Columns returned: {column_text}.")
        cards.append({"title": table, "kind": "Table", "body": " ".join(lines)})
    for index, doc in enumerate(shown_docs):
        excerpt = _plain_excerpt(doc.get("content") or "")
        cards.append({
            "title": _doc_title(doc, index),
            "kind": "Document",
            "body": excerpt or "No excerpt stored.",
        })
    return cards


def render_answer_meta(lineage, raw_docs):
    if not lineage:
        return
    labels = {
        "sql": ("Tables", "#0f766e"),
        "rag": ("Documents", "#1d4ed8"),
        "both": ("Tables and documents", "#6d28d9"),
        "cache": ("Cache", "#b45309"),
    }
    route = str(_lineage_value(lineage, "route") or "")
    label, color = labels.get(route.lower(), (route.upper() or "Answer", "#475569"))
    bits = [f'<span class="nx-pill" style="background:{color}">{label}</span>']
    if _lineage_value(lineage, "execution_time_ms"):
        bits.append(f'<span class="nx-meta">{float(_lineage_value(lineage, "execution_time_ms")):.0f} ms</span>')
    if _lineage_value(lineage, "cache_hit"):
        bits.append('<span class="nx-meta">From cache</span>')
    names = [str(name) for name in (_lineage_value(lineage, "tables_used") or []) if name]
    if not names:
        for doc in raw_docs or []:
            title = _doc_title(doc, 0).split(" · ")[0]
            if title and title not in names and title != "Uploaded note":
                names.append(title)
    if names:
        shown = ", ".join(names[:3])
        if len(names) > 3:
            shown += f" +{len(names) - 3}"
        bits.append(f'<span class="nx-meta">{shown}</span>')
    st.markdown(f'<div class="nx-answer-meta">{"".join(bits)}</div>', unsafe_allow_html=True)


def _plain_excerpt(text: str) -> str:
    """Show a note as readable text. Markdown marks were turning names into gray chips."""
    import re
    text = (text or "").replace("\r\n", "\n").strip()
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"\s*#{1,6}\s*", "\n", text)
    text = re.sub(r"\s+-\s+", "\n• ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > 700:
        text = text[:700].rsplit(" ", 1)[0] + "…"
    return text


def render_sources(lineage, raw_docs, raw_results=None, answer=""):
    cards = _source_cards(lineage, raw_docs, raw_results, answer)
    if not cards:
        return
    import html
    with st.expander(f"Sources ({len(cards)})", icon=":material/format_quote:", expanded=False):
        for card in cards:
            title = html.escape(f"{card['kind']} · {card['title']}")
            body = html.escape(card["body"])
            st.markdown(
                f'<p class="nx-source-name">{title}</p>'
                f'<div class="nx-source">{body}</div>',
                unsafe_allow_html=True,
            )


def display_lineage(lineage, raw_docs=None):
    import json
    with st.expander("Developer Trace & SQL Details", icon=":material/data_object:", expanded=False):
        tab1, tab2, tab3 = st.tabs(["Overview", "SQL Executed", "Raw JSON"])

        with tab1:
            colA, colB, colC = st.columns(3)
            with colA:
                st.metric("Route", lineage.route.upper() if lineage.route else "UNKNOWN")
            with colB:
                cache_status = "Hit" if lineage.cache_hit else "Miss"
                st.metric("Cache Status", cache_status)
            with colC:
                st.metric("Execution Time", f"{lineage.execution_time_ms:.0f} ms")
            tables = ", ".join(lineage.tables_used or []) or "None for this answer"
            st.write(f"**Tables used:** {tables}")
            if lineage.cache_similarity:
                st.info(f"Query was resolved from semantic cache with {lineage.cache_similarity:.1%} confidence.", icon=":material/bolt:")

        with tab2:
            if lineage.sql_run:
                st.markdown("**Generated SQL:**")
                st.code(lineage.sql_run, language="sql")
            else:
                st.info("No SQL executed for this query.", icon=":material/info:")

        with tab3:
            st.json(json.loads(lineage.to_json()))

def parse_and_add_documents(uploaded_files):
    if not st.session_state.query_system:
        st.error("System not initialized.", icon=":material/error:")
        return

    system = st.session_state.query_system
    results = {"structured": [], "unstructured": [], "failed": []}

    for uploaded_file in uploaded_files:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix, prefix=Path(uploaded_file.name).stem + "_"
        ) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        try:
            result = system.upload_file(
                tmp_path,
                original_file_name=uploaded_file.name,
                user_email=st.session_state.get("user_email"),
                session_id=st.session_state.get("current_session_id"),
                upload_ts=datetime.now(timezone.utc).isoformat(),
            )
            result["file_name"] = uploaded_file.name

            if result["success"]:
                if result["file_type"] == "structured":
                    results["structured"].append(result)
                else:
                    results["unstructured"].append(result)
            else:
                results["failed"].append(result)
        finally:
            try: os.unlink(tmp_path)
            except Exception: pass

    total = len(uploaded_files)
    success_count = len(results["structured"]) + len(results["unstructured"])
    total_unstructured_chunks = sum(int(r.get("chunk_count", 0)) for r in results["unstructured"])

    user_email = st.session_state.get("user_email")
    if user_email:
        new_docs = []
        for r in results["unstructured"]: new_docs.append(str(r["file_name"]))
        for r in results["structured"]: new_docs.append(str(r["file_name"]))

        if new_docs:
            session_id = st.session_state.get("current_session_id")
            records = [{"file_name": name, "session_id": session_id} for name in new_docs]
            try:
                users_collection.update_one(
                    {"email": user_email},
                    {"$addToSet": {"documents": {"$each": records}}}
                )
            except Exception as e:
                st.error(f"Failed to secure document access bindings: {e}")
            selected = list(dict.fromkeys((st.session_state.get("target_sources") or []) + new_docs))
            st.session_state.target_sources = selected
            st.session_state.pending_source_selection = selected

    if success_count == total:
        st.toast(f"Successfully ingested {total} file(s)", icon=":material/check_circle:")
    elif success_count > 0:
        st.toast(f"{success_count}/{total} files ingested", icon=":material/warning:")
    else:
        st.toast("All files failed to ingest", icon=":material/error:")

    if results["unstructured"]:
        per_file = []
        for r in results["unstructured"]:
            name = r.get("file_name", "unknown")
            chunks = int(r.get("chunk_count", 0))
            per_file.append(f"{name}: {chunks} chunks")
        st.success(
            f"RAG chunks indexed: {total_unstructured_chunks} total | " + " | ".join(per_file),
            icon=":material/dataset:",
        )

    if results["structured"]:
        per_table = []
        for r in results["structured"]:
            name = r.get("file_name", "unknown")
            rows = int(r.get("row_count", 0))
            per_table.append(f"{name}: {rows} rows")
        st.info(
            "Structured files loaded: " + " | ".join(per_table),
            icon=":material/table_chart:",
        )

    if results["failed"]:
        failed_summary = " | ".join(
            f"{r.get('file_name', 'unknown')}: {r.get('message', 'Failed')}"
            for r in results["failed"]
        )
        st.error(f"Ingest failures: {failed_summary}", icon=":material/error:")

    successful_files = [r.get("file_name") for r in (results["structured"] + results["unstructured"]) if r.get("file_name")]
    if successful_files:
        current_targets = st.session_state.get("target_sources", [])
        for f in successful_files:
            if f not in current_targets:
                current_targets.append(f)
        st.session_state.target_sources = current_targets
        st.toast(f"Added {len(successful_files)} file(s) to active context", icon=":material/description:")


def render_auth_screen():
    if "auth_view" not in st.session_state:
        st.session_state.auth_view = "Log In"

    st.markdown("""
<div style="text-align: center; padding-top: 4rem; animation: fadeInUp 0.7s ease-out;">
    <div style="display: inline-block; padding: 0.6rem 1.4rem; border: 1px solid rgba(20,184,166,0.3); border-radius: 50px; margin-bottom: 1.5rem; font-size: 0.78rem; color: #2dd4bf; letter-spacing: 1.5px; text-transform: uppercase; font-family: 'Inter', sans-serif;">Secure Access Portal</div>
</div>
""", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align: center; margin-bottom: 0px;'>Nexus Intelligence</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #6e7681; margin-bottom: 2.5rem; font-family: Inter, sans-serif; font-size: 1rem;'>Enterprise Knowledge & Semantic RAG Engine</p>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 6.0, 1])
    with col2:
        with st.container(border=True):

            tab_col1, tab_col2 = st.columns(2)
            with tab_col1:
                if st.button("Log In", use_container_width=True, type="primary" if st.session_state.auth_view == "Log In" else "secondary"):
                    st.session_state.auth_view = "Log In"
                    st.rerun()
            with tab_col2:
                if st.button("Sign Up", use_container_width=True, type="primary" if st.session_state.auth_view == "Sign Up" else "secondary"):
                    st.session_state.auth_view = "Sign Up"
                    st.rerun()

            st.markdown("<hr style='margin: 0.5rem 0 1rem 0; border: none; border-top: 1px solid #e2e8f0;' />", unsafe_allow_html=True)

            if st.session_state.auth_view == "Log In":
                st.markdown("""
                <div style="text-align: center; animation: fadeInUp 0.4s ease-out;">
                    <h3 style="margin-top: 0; margin-bottom: 0.2rem;">Welcome Back</h3>
                    <p style="color: #64748b; font-size: 0.85rem; margin-bottom: 1.5rem;">Please authenticate to access your Nexus Data Warehouse.</p>
                </div>
                """, unsafe_allow_html=True)

                with st.form("login_form", border=False):
                    login_email = st.text_input("Work Email", placeholder="name@company.com", key="login_email")
                    login_pass = st.text_input("Password", type="password", key="login_pass")
                    st.write("")
                    submitted = st.form_submit_button("Login", icon=":material/login:", use_container_width=True, type="primary")

                    if submitted:
                        if not login_email or not login_pass:
                            st.error("Please fill in both fields.")
                        else:
                            user = users_collection.find_one({"email": login_email})
                            if user and bcrypt.checkpw(login_pass.encode('utf-8'), user["password"]):
                                st.session_state.authenticated = True
                                st.session_state.user_email = login_email
                                st.session_state.user_name = user.get("name", "User")
                                load_chat_sessions()
                                st.rerun()
                            else:
                                st.error("Invalid email or password.")

            else:
                st.markdown("""
                <div style="text-align: center; animation: fadeInUp 0.4s ease-out;">
                    <h3 style="margin-top: 0; margin-bottom: 0.2rem;">Create Account</h3>
                    <p style="color: #64748b; font-size: 0.85rem; margin-bottom: 1.5rem;">Your data remains isolated under Enterprise standards.</p>
                </div>
                """, unsafe_allow_html=True)

                with st.form("signup_form", border=False):
                    signup_name = st.text_input("Full Name", placeholder="Jane Doe")
                    signup_email = st.text_input("Work Email", placeholder="name@company.com", key="signup_email")
                    signup_pass = st.text_input("Password", type="password", key="signup_pass")
                    st.write("")
                    submitted = st.form_submit_button("Register Account", icon=":material/person_add:", use_container_width=True, type="primary")

                    if submitted:
                        if not signup_name or not signup_email or not signup_pass:
                            st.error("Please fill in all fields.")
                        elif users_collection.find_one({"email": signup_email}):
                            st.error("An account with this email already exists.")
                        elif len(signup_pass) < 6:
                            st.error("Password must be at least 6 characters.")
                        else:
                            hashed_pw = bcrypt.hashpw(signup_pass.encode('utf-8'), bcrypt.gensalt())
                            users_collection.insert_one({
                                "name": signup_name,
                                "email": signup_email,
                                "password": hashed_pw
                            })
                            st.toast("Registration Successful! Logging you in...", icon=":material/check_circle:")
                            st.session_state.authenticated = True
                            st.session_state.user_email = signup_email
                            st.session_state.user_name = signup_name
                            load_chat_sessions()
                            st.rerun()


def render_sidebar():
    with st.sidebar:
        st.markdown("""
<div style="margin-top: -2.5rem; padding: 1rem 0 1rem 0; border-bottom:1px solid #e2e8f0; margin-bottom:1rem;">
    <p style="font-size:0.7rem; font-weight:700; letter-spacing:2px;
              text-transform:uppercase; color:#94a3b8; margin:0 0 0.1rem 0;">
        Enterprise
    </p>
    <span style="font-family:'Inter',sans-serif; font-weight:700; font-size:1rem;
                 color:#0f172a; letter-spacing:-0.3px;">
        Nexus Intelligence
    </span>
</div>
""", unsafe_allow_html=True)

        st.markdown("""
<p style="font-size:0.7rem; font-weight:600; letter-spacing:1.5px;
          text-transform:uppercase; color:#94a3b8; margin:0 0 0.5rem 0.1rem;">
    Conversations
</p>
""", unsafe_allow_html=True)

        if st.button("Metrics", icon=":material/monitoring:", use_container_width=True):
            st.session_state.page = "metrics"
            st.rerun()

        if st.button("New Chat", icon=":material/add:", type="primary", use_container_width=True):
            st.session_state.page = "chat"
            st.session_state.session_counter += 1
            new_id = f"Session {st.session_state.session_counter}"
            st.session_state.chat_sessions[new_id] = []
            st.session_state.current_session_id = new_id
            st.session_state.target_sources = []
            st.session_state.active_filters = [new_id]
            st.session_state.context_multiselect = []
            save_chat_sessions()
            st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        st.header("Context Filter")

        user_email = st.session_state.get("user_email")
        user_record = users_collection.find_one({"email": user_email}) if user_email else None
        user_docs = user_record.get("documents", []) if user_record else []

        options = _files_for_sessions(user_docs, [st.session_state.current_session_id])
        current_targets = st.session_state.get("target_sources", [])
        valid_targets = [t for t in current_targets if t in options]
        pending = st.session_state.pop("pending_source_selection", None)
        if pending is not None:
            st.session_state.context_multiselect = [name for name in pending if name in options]
        elif "context_multiselect" in st.session_state:
            st.session_state.context_multiselect = [
                name for name in st.session_state.context_multiselect if name in options
            ]

        selected_sources = st.multiselect(
            "Target specific document(s):",
            options=options,
            default=valid_targets,
            help="Only files uploaded in this chat. A new chat starts empty.",
            label_visibility="collapsed",
            key="context_multiselect"
        )
        st.session_state.target_sources = selected_sources

        if not options:
            st.caption("This chat has no files yet. Upload files here, then ask.")

        st.divider()
        st.header("Chat History")

        for session_id in reversed(list(st.session_state.chat_sessions.keys())):
            title = session_id
            session_messages = st.session_state.chat_sessions[session_id]
            if len(session_messages) > 0 and session_messages[0]["role"] == "user":
                title_text = session_messages[0]["content"][:25] + ("..." if len(session_messages[0]["content"]) > 25 else "")
                title = f"{title_text}"

            icon = ":material/chat_bubble:" if session_id == st.session_state.current_session_id else ":material/chat_bubble_outline:"

            def _open_saved_chat(session_id=session_id, chosen=_files_for_sessions(user_docs, [session_id])):
                st.session_state.page = "chat"
                st.session_state.current_session_id = session_id
                st.session_state.active_filters = [session_id]
                st.session_state.target_sources = chosen
                st.session_state.pending_source_selection = chosen

            if st.button(
                title,
                key=f"btn_{session_id}",
                icon=icon,
                type="tertiary",
                use_container_width=True,
                on_click=_open_saved_chat,
            ):
                st.rerun()


        with st.popover("Settings", icon=":material/settings:", use_container_width=True):

            user_name = st.session_state.get("user_name", "User")
            user_email = st.session_state.get("user_email", "No email")

            name_parts = user_name.split()
            initials = ""
            if len(name_parts) >= 2:
                initials = (name_parts[0][0] + name_parts[1][0]).upper()
            elif len(name_parts) == 1:
                initials = name_parts[0][:2].upper()
            else:
                initials = "U"

            profile_html = f"""
<div style="display:flex; align-items:center; gap:14px; padding:6px 2px 18px 2px;">
    <div style="width:46px; height:46px; border-radius:50%; background-color:#475569; color:#ffffff; display:flex; align-items:center; justify-content:center; font-family:'Inter', sans-serif; font-weight:600; font-size:1.1rem; box-shadow:0 2px 5px rgba(0,0,0,0.1);">
        {initials}
    </div>
    <div style="display:flex; flex-direction:column; font-family:'Inter', sans-serif;">
        <span style="font-weight:600; color:#0f172a; font-size:1rem; line-height:1.2;">{user_name}</span>
        <span style="color:#64748b; font-size:0.8rem; margin-top:2px;">{user_email}</span>
    </div>
</div>
"""
            st.markdown(profile_html, unsafe_allow_html=True)

            if st.button("Clear Current Chat", icon=":material/clear_all:", use_container_width=True):
                st.session_state.chat_sessions[st.session_state.current_session_id] = []
                save_chat_sessions()
                st.rerun()

            if st.button("Logout", icon=":material/logout:", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.user_email = None
                st.session_state.user_name = None
                st.session_state.chat_sessions = {}
                st.session_state.messages = []
                _reset_local_session()
                st.rerun()


def _fmt_rate(value):
    if value is None:
        return "N/A"
    return f"{value * 100:.0f}%"


def _fmt_ms(value):
    if value is None:
        return "N/A"
    return f"{value:.0f} ms"


def render_metrics():
    from evals.metrics import latest_feedback, load_json_log, summarize_traces, DEFAULT_TRACE_PATH, DEFAULT_FEEDBACK_PATH

    st.markdown(
        "<style>.block-container { max-width: 1080px !important; }</style>",
        unsafe_allow_html=True,
    )
    st.header("Query metrics")
    st.caption("Live numbers come from questions asked in this app. The gold set is the labeled practice warehouse.")

    traces = load_json_log(DEFAULT_TRACE_PATH)
    feedback = latest_feedback(load_json_log(DEFAULT_FEEDBACK_PATH))
    summary = summarize_traces(traces, feedback)
    gold_path = DEFAULT_TRACE_PATH.parent / "gold_eval.json"
    gold = json.loads(gold_path.read_text(encoding="utf-8")) if gold_path.exists() else None

    live_tab, gold_tab, recent_tab = st.tabs(["Live traffic", "Gold set", "Recent queries"])

    with live_tab:
        if not traces:
            st.info("No queries have been traced yet. Ask a question in chat, then come back here.")
        else:
            with st.container(border=True):
                st.subheader("Speed")
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Queries", summary["queries"])
                s2.metric("p50 latency", _fmt_ms(summary["p50_latency_ms"]), help="Half of traced queries finished faster than this.")
                s3.metric("p95 latency", _fmt_ms(summary["p95_latency_ms"]), help="Only 5% of traced queries were slower than this.")
                s4.metric("Cache hit rate", _fmt_rate(summary["cache_hit_rate"]), help="Share of questions answered from the semantic cache.")

            with st.container(border=True):
                st.subheader("SQL quality")
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("SQL validity", _fmt_rate(summary["sql_validity_rate"]), help="Generated SQL that passed the read-only validator.")
                q2.metric("Execution errors", _fmt_rate(summary["execution_error_rate"]), help="Valid SQL that the database still rejected.")
                q3.metric("Self-correction", _fmt_rate(summary["self_correction_rate"]), help="SQL questions that needed more than one attempt.")
                q4.metric("False answers", _fmt_rate(summary["false_answer_rate"]), help="An answer was shown after SQL execution failed.")

                t1, t2, t3, t4 = st.columns(4)
                t1.metric("Answered", _fmt_rate(summary["answered_rate"]))
                t2.metric("Thumbs up", _fmt_rate(summary["thumbs_up_rate"]))
                t3.metric("Thumbs recorded", summary["thumbs_count"])
                t4.metric("Read-only blocks", summary["read_only_block_count"])
                st.caption("SQL rates use SQL and hybrid questions only. N/A means those traces were recorded before this field existed.")

    with gold_tab:
        if not gold:
            st.info("The labeled scorecard has not been loaded on this server yet.")
        else:
            questions = gold.get("questions") or []
            matched = sum(1 for item in questions if item.get("execution_match") is True)
            misses = [item for item in questions if item.get("execution_match") is False]
            model = gold.get("model") or "retriever only"
            st.caption(
                f"Offline scorecard for {gold.get('n', 0)} labeled questions on the practice warehouse. "
                f"SQL model: {model}. This is separate from files uploaded in chat."
            )
            with st.container(border=True):
                g1, g2, g3, g4 = st.columns(4)
                g1.metric("Execution accuracy", _fmt_rate(gold.get("execution_accuracy")), help="Generated SQL whose rows matched the labeled answer.")
                g2.metric("Matched", f"{matched}/{gold.get('n', 0)}", help="Questions whose result rows matched the labeled query.")
                g3.metric("Table recall", _fmt_rate(gold.get("table_recall")), help="Needed tables that appeared in the retrieved schema.")
                g4.metric("Column recall", _fmt_rate(gold.get("column_recall")), help="Needed columns that appeared in the retrieved schema.")
            st.caption(
                "Linking precision is "
                f"{_fmt_rate(gold.get('linking_precision'))}. "
                "The needed tables were found, and extra tables were retrieved with them."
            )
            if misses:
                st.caption(f"{len(misses)} questions did not match the labeled rows.")

            st.dataframe(
                [
                    {
                        "id": item.get("id"),
                        "question": item.get("question"),
                        "result": "Match" if item.get("execution_match") else ("Miss" if item.get("execution_match") is False else ""),
                        "table recall": _fmt_rate(item.get("table_recall")),
                        "column recall": _fmt_rate(item.get("column_recall")),
                    }
                    for item in questions
                ],
                use_container_width=True,
                hide_index=True,
            )

    with recent_tab:
        if not traces:
            st.info("Recent queries will show up here after the first traced question.")
        else:
            recent = list(reversed(traces[-12:]))
            st.dataframe(
                [
                    {
                        "question": (row.get("query") or "")[:120],
                        "route": row.get("route"),
                        "latency": _fmt_ms(row.get("execution_time_ms")),
                        "cache": "hit" if row.get("cache_hit") else "miss",
                        "sql valid": "" if row.get("sql_valid") is None else ("yes" if row.get("sql_valid") else "no"),
                        "executed": "" if row.get("execution_success") is None else ("yes" if row.get("execution_success") else "no"),
                        "attempts": row.get("sql_attempts") or "",
                        "rows": "" if row.get("row_count") is None else row.get("row_count"),
                    }
                    for row in recent
                ],
                use_container_width=True,
                hide_index=True,
            )


def render_welcome_screen():
    user_name = st.session_state.get("user_name", "")
    first_name = user_name.split()[0] if user_name else "User"

    st.markdown(f"""
<div style="text-align:center; margin-top:3rem; margin-bottom:3.5rem; animation: fadeInUp 0.8s ease-out, float 5s ease-in-out infinite;">
    <div style="display:inline-block; padding:0.4rem 1.2rem; background:#f8fafc; border: 1px solid #e2e8f0; border-radius:50px; color:#475569; font-size:0.75rem; font-weight:700; letter-spacing:1px; text-transform:uppercase; margin-bottom:1.5rem; box-shadow: 0 2px 5px rgba(0,0,0,0.02);">
        Semantic Search Engine
    </div>
    <h1 style="font-size:3.2rem; font-weight:800; letter-spacing:-1.5px; margin-bottom:0.5rem; line-height: 1.2; background: linear-gradient(270deg, #0f172a, #3b82f6, #0f172a); background-size: 200% 200%; -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: gradientFlow 6s ease infinite;">
        Nexus Intelligence
    </h1>
    <h2 style="font-size:2rem; font-weight:600; color:#334155; margin-bottom:1rem; letter-spacing:-0.5px;">
        Hello, {first_name}.
    </h2>
    <p style="color:#64748b; font-size:1.05rem; max-width:550px; margin:0 auto; line-height:1.6;">
        Ask anything about your data. Seamlessly query structured tables and unstructured documents using natural language.
    </p>
</div>
""", unsafe_allow_html=True)

    recent_searches, seen = [], set()
    for s_id, msgs in reversed(st.session_state.chat_sessions.items()):
        for m in reversed(msgs):
            if m["role"] == "user" and m["content"] not in seen:
                seen.add(m["content"])
                recent_searches.append(m["content"])
                if len(recent_searches) == 3:
                    break
        if len(recent_searches) == 3:
            break

    defaults = [
        "How many customers do we have?",
        "What is the total generated revenue?",
        "Show me the 5 most recent orders"
    ]

    examples = []
    for query in recent_searches:
        examples.append(query)

    for default_query in defaults:
        if len(examples) < 3 and default_query not in examples:
            examples.append(default_query)

    st.markdown("<p style='text-align:center; font-size:0.8rem; color:#94a3b8; font-weight:600; text-transform:uppercase; margin-bottom:0.5rem;'>Recent & Suggested</p>", unsafe_allow_html=True)
    st.markdown('<div id="recent-chips-target"></div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    for i, (query, col) in enumerate(zip(examples, [col1, col2, col3])):
        with col:
            short_query = query[:55] + "..." if len(query) > 55 else query
            if st.button(f'{short_query}', icon=":material/history:", key=f"ex_btn_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": query})
                save_chat_sessions()
                st.rerun()

import time
import streamlit.components.v1 as components

def inject_mentions_js(schemas):
    """Injects a highly customized JS popover for @mentions in st.chat_input."""
    import json
    js_schemas = json.dumps(schemas)

    js_code = f"""
    <div data-timestamp="{time.time()}" style="display:none;"></div>
    <script>
    (function() {{
        const schemas_str = JSON.stringify({js_schemas});
        const parentDoc = window.parent.document;
        const parentWin = window.parent;

        parentWin.mentionSchemas = JSON.parse(schemas_str);

        if (parentWin.mentionsBound) return;
        parentWin.mentionsBound = true;

        let popup = parentDoc.getElementById("nexus-mention-popup");
        if (!popup) {{
            popup = parentDoc.createElement("div");
            popup.id = "nexus-mention-popup";
            popup.style.cssText = "display: none; position: fixed; z-index: 9999999; background: white; border: 1px solid #e2e8f0; border-radius: 12px; box-shadow: 0 -4px 20px rgba(0,0,0,0.15); max-height: 250px; overflow-y: auto; min-width: 300px; padding: 4px;";
            parentDoc.body.appendChild(popup);
        }}

        parentDoc.body.addEventListener('input', function(e) {{
            if (e.target.tagName !== 'TEXTAREA') return;

            let textarea = e.target;
            let val = textarea.value;
            let cursorStart = textarea.selectionStart;
            let textBeforeCursor = val.substring(0, cursorStart);

            let lastAt = textBeforeCursor.lastIndexOf('@');
            if (lastAt !== -1) {{
                let searchStr = textBeforeCursor.substring(lastAt + 1);

                if (!searchStr.includes(' ')) {{
                    let currentSchemas = parentWin.mentionSchemas || [];

                    let matches = currentSchemas.filter(s => {{
                        if (typeof s !== 'string') return false;
                        return s.toLowerCase().includes(searchStr.toLowerCase());
                    }});

                    if (matches.length > 0) {{
                        popup.innerHTML = "";

                        let header = parentDoc.createElement("div");
                        header.innerText = "Select Context";
                        header.style.cssText = "padding: 6px 10px; font-size: 11px; font-weight: bold; color: #94a3b8; text-transform: uppercase;";
                        popup.appendChild(header);

                        matches.forEach(m => {{
                            let div = parentDoc.createElement("div");
                            div.innerText = "📄 " + m;
                            div.style.cssText = "padding: 10px 12px; cursor: pointer; font-family: Inter, sans-serif; font-size: 14px; color: #0f172a; border-radius: 6px; margin-bottom: 2px; transition: background 0.1s;";

                            div.onmouseover = () => div.style.backgroundColor = "#f1f5f9";
                            div.onmouseout = () => div.style.backgroundColor = "transparent";

                            div.onclick = () => {{
                                let beforeAt = val.substring(0, lastAt);
                                let afterCursor = val.substring(cursorStart);
                                let newVal = beforeAt + "@" + m + " " + afterCursor;

                                const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype, "value").set;
                                nativeInputValueSetter.call(textarea, newVal);
                                textarea.dispatchEvent(new Event('input', {{ bubbles: true }}));

                                popup.style.display = "none";
                                textarea.focus();

                                setTimeout(() => {{
                                    textarea.selectionStart = textarea.selectionEnd = beforeAt.length + m.length + 2;
                                }}, 10);
                            }};
                            popup.appendChild(div);
                        }});

                        let chatInputContainer = textarea.closest('div[data-testid="stChatInput"]');
                        if (!chatInputContainer) chatInputContainer = textarea.parentElement;

                        let rect = chatInputContainer.getBoundingClientRect();
                        let bottomOffset = parentWin.innerHeight - rect.top + 5;

                        popup.style.bottom = bottomOffset + "px";
                        popup.style.left = rect.left + "px";
                        popup.style.width = Math.max(rect.width, 300) + "px";
                        popup.style.top = "auto";

                        popup.style.display = "block";
                        return;
                    }}
                }}
            }}
            popup.style.display = "none";
        }});

        parentDoc.addEventListener('click', function(e) {{
           if (popup && !popup.contains(e.target) && e.target.tagName !== 'TEXTAREA') {{
               popup.style.display = "none";
           }}
        }});
    }})();
    </script>
    """
    components.html(js_code, height=0, width=0)

    import base64

def get_user_avatar(user_name):
    name_parts = user_name.split() if user_name else []
    if len(name_parts) >= 2:
        initials = (name_parts[0][0] + name_parts[1][0]).upper()
    elif len(name_parts) == 1:
        initials = name_parts[0][:2].upper()
    else:
        initials = "U"

    svg = f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">
        <circle cx="50" cy="50" r="50" fill="#475569" />
        <text x="50" y="50" font-family="Inter, Arial, sans-serif" font-size="40" font-weight="600" fill="#ffffff" dominant-baseline="central" text-anchor="middle">
            {initials}
        </text>
    </svg>
    """
    b64 = base64.b64encode(svg.encode('utf-8')).decode('utf-8')
    return f"data:image/svg+xml;base64,{b64}"

def main():
    inject_custom_css()
    initialize_session_state()

    safe_schemas = []

    if st.session_state.get("authenticated", False) and st.session_state.get("query_system"):
        try:
            uploads = st.session_state.query_system.list_uploads()

            for s in uploads.get("schemas", []):
                if isinstance(s, str):
                    safe_schemas.append(s)

            user_email = st.session_state.get("user_email")
            user_record = users_collection.find_one({"email": user_email}) if user_email else None
            user_docs = user_record.get("documents", []) if user_record else []

            for doc_item in user_docs:
                doc_name = doc_item.get("file_name", "") if isinstance(doc_item, dict) else str(doc_item)

                if doc_name and doc_name.strip() and doc_name != "unknown":
                    safe_schemas.append(doc_name)

                    if "." in doc_name:
                        stem = doc_name.rsplit('.', 1)[0]
                        if stem:
                            safe_schemas.append(stem)

            safe_schemas = list(set(safe_schemas))

        except Exception as e:
            st.error(f"Failed to load mentions context safely: {e}")

    inject_mentions_js(safe_schemas)

    if not st.session_state.get("authenticated", False):
        render_auth_screen()
        return

    render_sidebar()
    if st.session_state.get("page") == "metrics":
        render_metrics()
        return

    if len(st.session_state.messages) == 0:
        render_welcome_screen()
    else:
        for i, message in enumerate(st.session_state.messages):
            if message["role"] == "assistant":
                with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                    render_answer_meta(message.get("lineage"), message.get("raw_docs"))
                    st.write(message["content"])
                    if message.get("raw_results"):
                        st.dataframe(message["raw_results"], width="stretch", hide_index=True)

                    fb = st.feedback("thumbs", key=f"feed_{st.session_state.current_session_id}_{i}")
                    if fb is not None and message.get("feedback") != fb:
                        message["feedback"] = fb
                        save_chat_sessions()
                        trace_id = message.get("trace_id") or getattr(message.get("lineage"), "trace_id", "")
                        if trace_id:
                            from evals.metrics import record_feedback
                            record_feedback(trace_id, fb)

                    render_sources(
                        message.get("lineage"),
                        message.get("raw_docs"),
                        message.get("raw_results"),
                        message.get("content"),
                    )

                    if "lineage" in message:
                        display_lineage(message["lineage"], message.get("raw_docs"))
            else:
                user_name = st.session_state.get("user_name", "User")
                custom_avatar = get_user_avatar(user_name)

                with st.chat_message(message["role"], avatar=custom_avatar):
                    st.write(message["content"])

    st.write("")

    if len(st.session_state.messages) > 0 and st.session_state.messages[-1]["role"] == "user":
        user_prompt = st.session_state.messages[-1]["content"]
        job = st.session_state.get("active_job")
        same_job = (
            job is not None
            and job.get("prompt") == user_prompt
            and job.get("session_id") == st.session_state.current_session_id
        )

        if st.session_state.query_system and not same_job:
            context_filter = {"session_id": {"$in": [st.session_state.current_session_id]}}
            user_record = users_collection.find_one({"email": st.session_state.user_email}) if st.session_state.get("user_email") else None
            authorized_docs = user_record.get("documents", []) if user_record else []
            job = {
                "prompt": user_prompt,
                "session_id": st.session_state.current_session_id,
                "cancel": threading.Event(),
                "status": "Initializing query pipeline...",
                "done": False,
                "error": None,
                "response": None,
            }

            def _work(job, system, user_prompt, context_filter, authorized_docs, target_sources, user_email):
                from layers.groq_client import bind_stop
                bind_stop(job["cancel"])
                try:
                    job["response"] = system.run_pipeline(
                        user_query=user_prompt,
                        context_filter=context_filter,
                        authorized_docs=authorized_docs,
                        target_sources=target_sources,
                        user_email=user_email,
                        status_callback=lambda msg: job.__setitem__("status", msg),
                        cancel_event=job["cancel"],
                    )
                except Exception as exc:
                    job["error"] = exc
                finally:
                    job["done"] = True

            threading.Thread(
                target=_work,
                args=(
                    job,
                    st.session_state.query_system,
                    user_prompt,
                    context_filter,
                    authorized_docs,
                    list(st.session_state.get("target_sources") or []),
                    st.session_state.get("user_email"),
                ),
                daemon=True,
            ).start()
            st.session_state.active_job = job
            same_job = True

        if same_job:
            with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                if not job["done"]:
                    status_html = (
                        "<div style=\"display:flex; align-items:center; gap:8px; margin:0; color:#475569; "
                        "font-size:0.94rem; font-weight:500; font-family:Inter, sans-serif;\">"
                        "<div style=\"width:14px; height:14px; border:2px solid #475569; border-top-color:transparent; "
                        "border-radius:50%; animation: spin 1s linear infinite;\"></div>"
                        f"<span>{job['status']}</span></div>"
                        "<style>@keyframes spin { 100% { transform: rotate(360deg); } }</style>"
                    )
                    st.markdown(status_html, unsafe_allow_html=True)
                    if st.button("Stop", key="stop_active_query", icon=":material/stop:"):
                        job["cancel"].set()
                        job["status"] = "Stopping..."
                    st.session_state.poll_query = True
                else:
                    st.session_state.active_job = None
                    from layers.groq_client import QueryStopped
                    if isinstance(job["error"], QueryStopped):
                        st.session_state.messages.append({"role": "assistant", "content": "Stopped."})
                        save_chat_sessions()
                        st.rerun()
                    elif job["error"] is not None:
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"Query generation failed: {job['error']}",
                        })
                        save_chat_sessions()
                        st.rerun()
                    else:
                        response = job["response"]
                        render_answer_meta(response.lineage, getattr(response, "raw_docs", None))
                        st.write(response.answer)
                        if getattr(response, "raw_results", None):
                            st.dataframe(response.raw_results, width="stretch", hide_index=True)
                        render_sources(
                            response.lineage,
                            getattr(response, "raw_docs", None),
                            getattr(response, "raw_results", None),
                            response.answer,
                        )
                        if response.lineage.route in ["sql", "both"] and getattr(response, "execution_error", None):
                            st.error(
                                f"SQL execution failed in app context: {response.execution_error}",
                                icon=":material/error:",
                            )
                        if response.lineage.cache_hit:
                            st.toast("Answered from Cache", icon=":material/bolt:")
                        display_lineage(response.lineage, getattr(response, "raw_docs", None))
                        if response.lineage.route in ["rag", "both"] and not (getattr(response, "raw_docs", None) or []):
                            st.warning(
                                "No document chunks matched current filters. Select the policy file in this chat.",
                                icon=":material/warning:",
                            )
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response.answer,
                            "raw_results": getattr(response, "raw_results", None),
                            "lineage": response.lineage,
                            "raw_docs": getattr(response, "raw_docs", None),
                            "feedback": None,
                            "trace_id": response.lineage.trace_id,
                        })
                        save_chat_sessions()
                        st.rerun()
        elif not st.session_state.query_system:
            st.error("System is offline or failed to initialize.", icon=":material/error:")


    prompt = None

    attach_col, input_col = st.columns([1, 20], gap="small", vertical_alignment="bottom")
    with attach_col:
        with st.popover("+", use_container_width=True):
            st.markdown("**Knowledge & Context Management**")
            st.caption("Documents uploaded here will ONLY be readable within this specific Chat Thread to prevent confusion.")

            uploaded_files = st.file_uploader(
                "Upload local files",
                accept_multiple_files=True,
                type=['csv', 'pdf', 'json', 'xlsx', 'xls', 'txt', 'docx', 'md'],
                label_visibility="collapsed",
                help="Structured (CSV, Excel, JSON) → SQL queryable | Unstructured (PDF, TXT, DOCX, MD) → RAG knowledge base"
            )
            if uploaded_files and st.button("Ingest Files", icon=":material/upload_file:", use_container_width=True):
                with st.spinner("Processing semantics..."):
                    parse_and_add_documents(uploaded_files)
                st.rerun()

    with input_col:
        prompt = st.chat_input("Enter a prompt here")

    if prompt:
        running = st.session_state.get("active_job")
        if running and not running.get("done"):
            st.toast("Stop the current answer before asking another.", icon=":material/stop:")
        elif not st.session_state.get("target_sources"):
            st.toast("Please add a file in the sidebar and select it from Context Filter.", icon=":material/warning:")
            return
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            save_chat_sessions()
            st.rerun()

    if st.session_state.pop("poll_query", False):
        time.sleep(0.4)
        st.rerun()

if __name__ == "__main__":
    main()


