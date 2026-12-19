# app.py
import os
import json
import uuid
import hashlib
import tempfile
import html
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from nvidia_embeddings import NemotronEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


# ============================================================================
# 1. APP CONFIGURATION
# ============================================================================

load_dotenv()

st.set_page_config(
    page_title="CourseMate AI | Your Study Space",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="auto",
)

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB per PDF


# ============================================================================
# 2. SESSION-SCOPED STORAGE
# ============================================================================

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

SESSION_DIRECTORY = os.path.join(
    "user_sessions", "minilm_v1", st.session_state.session_id
)
DB_DIRECTORY = os.path.join(SESSION_DIRECTORY, "chroma_library")
LIBRARY_FILE = os.path.join(SESSION_DIRECTORY, "book_library.json")
Path(DB_DIRECTORY).mkdir(parents=True, exist_ok=True)


# ============================================================================
# 3. SESSION STATE
# ============================================================================

DEFAULT_STATE = {
    "selected_book": None,
    "chat_histories": {},
    "processed_uploads": set(),
    "pending_delete_book": None,
    "confirm_delete_all": False,
    "suggested_query": None,
    "pending_uploads": [],
    "upload_widget_version": 0,
    "upload_duplicate_names": [],
    "upload_size_errors": [],
    "upload_success_message": "",
    "upload_processing_errors": [],
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================================
# 4. RESPONSIVE DESIGN SYSTEM
#    Palette: warm white, deep ink, indigo and teal.
# ============================================================================

st.markdown(
    r"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        color-scheme: light;
        --page: #f5f7fc;
        --surface: #ffffff;
        --surface-soft: #f8f9ff;
        --ink: #17243b;
        --ink-soft: #34445f;
        --muted: #71809a;
        --line: #e3e8f1;
        --navy: #111d35;
        --navy-2: #192947;
        --indigo: #5b55df;
        --indigo-dark: #4842c5;
        --teal: #0e9f91;
        --danger: #d94d63;
        --shadow: 0 10px 30px rgba(27, 43, 74, .06);
    }

    html, body, [class*="css"], button, input, textarea {
        font-family: 'DM Sans', sans-serif;
    }

    html, body { color-scheme: light !important; }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    section.main {
        background: var(--page) !important;
        color: var(--ink) !important;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding: 1.45rem clamp(1rem, 3vw, 2.6rem) 5rem !important;
    }

    [data-testid="stHeader"] {
        background: rgba(245, 247, 252, .92) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111d35 0%, #192947 100%) !important;
        border-right: 1px solid rgba(255,255,255,.07);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] small {
        color: #e4eaf6 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a {
        color: #c7c9ff !important;
    }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.13) !important; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background: rgba(255,255,255,.07) !important;
        border: 1px dashed rgba(218,226,245,.35) !important;
        border-radius: 14px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section * {
        color: #eef2fb !important;
    }

    .brand-row { display:flex; align-items:center; gap:12px; padding:7px 2px 18px; }
    .brand-mark {
        width:43px; height:43px; flex:0 0 43px; display:flex; align-items:center; justify-content:center;
        border-radius:14px; color:#fff; font-size:21px;
        background:linear-gradient(135deg,#766ff0,#3999d9);
        box-shadow:0 8px 22px rgba(93,105,236,.30);
    }
    .brand-title { color:#fff; font-family:'Manrope',sans-serif; font-size:19px; font-weight:800; letter-spacing:-.6px; }
    .brand-caption { color:#9eacc8; font-size:10px; letter-spacing:1.15px; margin-top:3px; }
    .side-label { color:#91a1bf; font-size:10px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase; margin:13px 0 8px; }
    .side-doc {
        padding:11px 12px; margin:8px 0 7px; border-radius:13px;
        border:1px solid rgba(217,226,246,.13); background:rgba(255,255,255,.055);
    }
    .side-doc.active { border-color:rgba(154,148,255,.72); background:rgba(103,91,228,.21); }
    .side-doc-name { color:#f7f8ff; font-size:12px; font-weight:700; line-height:1.45; overflow-wrap:anywhere; }
    .side-doc-meta { color:#a6b3cc; font-size:10px; margin-top:5px; }
    .side-foot { color:#8798b7; font-size:10px; line-height:1.6; padding:18px 2px 4px; }

    /* Main header */
    .topline { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; }
    .eyebrow { color:var(--indigo); font-size:10px; text-transform:uppercase; letter-spacing:1.8px; font-weight:800; margin-bottom:7px; }
    .main-title { color:var(--ink); font-family:'Manrope',sans-serif; font-size:clamp(27px,3.5vw,40px); line-height:1.15; font-weight:800; letter-spacing:-1.4px; }
    .main-subtitle { color:var(--muted); font-size:13px; line-height:1.7; max-width:760px; margin-top:9px; }
    .ready-pill { display:inline-flex; align-items:center; gap:8px; padding:8px 12px; background:#fff; border:1px solid var(--line); border-radius:999px; color:#54637e; font-size:11px; font-weight:700; white-space:nowrap; box-shadow:0 3px 12px rgba(25,40,70,.04); }
    .ready-dot { width:7px; height:7px; border-radius:50%; background:#16b58a; box-shadow:0 0 0 4px rgba(22,181,138,.12); }

    /* Hero and cards */
    .hero {
        position:relative; overflow:hidden; padding:clamp(22px,3vw,34px); margin:18px 0 22px;
        border-radius:22px; color:#fff;
        background:linear-gradient(115deg,#14213d 0%,#303c7c 58%,#625be5 100%);
        box-shadow:0 17px 38px rgba(48,57,126,.16);
    }
    .hero:after { content:''; position:absolute; width:270px; height:270px; right:-65px; top:-155px; border:1px solid rgba(255,255,255,.17); border-radius:50%; box-shadow:0 0 0 34px rgba(255,255,255,.035),0 0 0 72px rgba(255,255,255,.025); pointer-events:none; }
    .hero-kicker { color:#c9d0ff; text-transform:uppercase; letter-spacing:1.6px; font-size:10px; font-weight:800; margin-bottom:10px; }
    .hero-title { color:#fff; font-family:'Manrope',sans-serif; font-size:clamp(24px,3vw,33px); line-height:1.2; font-weight:800; letter-spacing:-.8px; max-width:700px; }
    .hero-copy { color:#e0e5ff; font-size:13px; line-height:1.75; max-width:690px; margin-top:9px; }
    .section-title { color:var(--ink); font-family:'Manrope',sans-serif; font-size:17px; font-weight:800; letter-spacing:-.35px; margin:7px 0 3px; }
    .section-copy { color:var(--muted); font-size:12px; line-height:1.6; margin-bottom:13px; }
    .metric-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:16px; min-height:92px; box-shadow:var(--shadow); }
    .metric-label { color:#7c89a0; text-transform:uppercase; letter-spacing:1px; font-size:10px; font-weight:800; }
    .metric-value { color:var(--ink); font-family:'Manrope',sans-serif; font-size:25px; font-weight:800; margin-top:7px; }
    .metric-note { color:#8995a9; font-size:10px; margin-top:2px; }
    .feature-card { background:#fff; border:1px solid var(--line); border-radius:17px; padding:18px; min-height:152px; box-shadow:var(--shadow); }
    .feature-icon { display:flex; width:38px; height:38px; align-items:center; justify-content:center; border-radius:12px; background:#f0efff; font-size:18px; margin-bottom:12px; }
    .feature-title { color:var(--ink); font-family:'Manrope',sans-serif; font-size:13px; font-weight:800; margin-bottom:6px; }
    .feature-copy { color:var(--muted); font-size:11px; line-height:1.65; }
    .upload-panel { background:#fff; border:1px solid var(--line); border-radius:19px; padding:19px 20px; margin:15px 0 20px; box-shadow:var(--shadow); }
    .upload-title { color:var(--ink); font-family:'Manrope',sans-serif; font-size:15px; font-weight:800; }
    .upload-copy { color:var(--muted); font-size:11px; line-height:1.6; margin-top:4px; margin-bottom:12px; }

    /* Document cards */
    .document-card { background:#fff; border:1px solid var(--line); border-radius:17px; padding:17px; box-shadow:var(--shadow); height:100%; }
    .document-icon { width:43px; height:43px; display:flex; align-items:center; justify-content:center; flex:0 0 43px; border-radius:13px; background:#fff0ed; font-size:20px; }
    .document-name { color:var(--ink); font-family:'Manrope',sans-serif; font-size:14px; font-weight:800; line-height:1.45; overflow-wrap:anywhere; }
    .document-meta { color:var(--muted); font-size:10px; line-height:1.7; margin-top:5px; }
    .document-banner { display:flex; align-items:center; gap:13px; padding:16px 18px; background:#fff; border:1px solid var(--line); border-radius:17px; box-shadow:var(--shadow); margin:18px 0 16px; }
    .indexed-pill { margin-left:auto; padding:7px 10px; border:1px solid #d7f0e8; background:#f0fbf7; color:#17856c; border-radius:999px; font-size:10px; font-weight:800; white-space:nowrap; }

    /* Chat area: keep every character dark and readable. */
    [data-testid="stChatMessage"] {
        background:#fff !important;
        border:1px solid #e1e7f0 !important;
        border-radius:16px !important;
        padding:15px 17px !important;
        margin:8px 0 12px !important;
        box-shadow:0 5px 17px rgba(27,43,74,.045) !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
        color:#1b2942 !important;
        -webkit-text-fill-color:#1b2942 !important;
        opacity:1 !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] a { color:#5149c9 !important; }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code {
        color:#293858 !important; background:#f0f2fa !important; border-radius:5px; padding:2px 5px;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] pre {
        background:#f1f3f9 !important; border:1px solid #e1e6f0; border-radius:10px;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] pre code {
        color:#24324d !important; background:transparent !important;
    }

    /* Chat composer: explicitly force a white surface and dark typed text. */
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] div[data-baseweb="textarea"],
    [data-testid="stChatInput"] textarea {
        background:#ffffff !important;
        background-color:#ffffff !important;
        color:#17243b !important;
        -webkit-text-fill-color:#17243b !important;
        caret-color:#5b55df !important;
    }
    [data-testid="stChatInput"] {
        border:1px solid #cfd7e6 !important;
        border-radius:17px !important;
        box-shadow:0 9px 25px rgba(31,46,78,.08) !important;
        overflow:hidden !important;
    }
    [data-testid="stChatInput"] textarea {
        font-size:14px !important;
        line-height:1.5 !important;
        padding:13px 14px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color:#7d899d !important;
        -webkit-text-fill-color:#7d899d !important;
        opacity:1 !important;
    }
    [data-testid="stChatInput"] button {
        background:#5b55df !important;
        border:0 !important;
        border-radius:11px !important;
    }
    [data-testid="stChatInput"] button svg { fill:#fff !important; color:#fff !important; }

    /* Other inputs and select controls */
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] [data-baseweb="select"] > div {
        color:#17243b !important;
        -webkit-text-fill-color:#17243b !important;
        background-color:#fff !important;
    }
    [data-testid="stMain"] input::placeholder,
    [data-testid="stMain"] textarea::placeholder {
        color:#7d899d !important;
        -webkit-text-fill-color:#7d899d !important;
        opacity:1 !important;
    }

    /* Buttons */
    .stButton > button {
        min-height:40px; border-radius:11px !important; font-size:12px !important; font-weight:700 !important;
        border:1px solid #dce3ee !important; background:#fff !important; color:#30405c !important;
        box-shadow:0 2px 7px rgba(27,43,74,.025) !important; transition:all .15s ease;
    }
    .stButton > button:hover { border-color:#aaa5f5 !important; color:#4942c5 !important; background:#f8f7ff !important; }
    .stButton > button[kind="primary"] { background:linear-gradient(110deg,#5b55df,#7770ed) !important; border:0 !important; color:#fff !important; box-shadow:0 6px 16px rgba(91,85,223,.19) !important; }
    .stButton > button[kind="primary"]:hover { background:linear-gradient(110deg,#4e48cd,#6862dc) !important; color:#fff !important; }
    [data-testid="stSidebar"] .stButton > button { background:rgba(255,255,255,.08) !important; color:#eef2fb !important; border:1px solid rgba(220,230,248,.15) !important; box-shadow:none !important; }
    [data-testid="stSidebar"] .stButton > button:hover { background:rgba(255,255,255,.15) !important; color:#fff !important; }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] { background:linear-gradient(110deg,#625be7,#7770ed) !important; color:#fff !important; border:0 !important; }

    /* Expander: strong indigo header with white label; light content surface. */
    [data-testid="stExpander"] {
        background:#ffffff !important;
        border:1px solid #dce3ef !important;
        border-radius:16px !important;
        overflow:hidden !important;
        box-shadow:0 6px 18px rgba(27,43,74,.045) !important;
    }
    [data-testid="stExpander"] details {
        background:#ffffff !important;
        border:0 !important;
    }
    [data-testid="stExpander"] summary {
        background:linear-gradient(105deg,#5149c9 0%,#6b63e8 100%) !important;
        color:#ffffff !important;
        border:0 !important;
        padding:13px 16px !important;
        min-height:48px !important;
        transition:background .15s ease, filter .15s ease;
    }
    [data-testid="stExpander"] summary:hover {
        background:linear-gradient(105deg,#4740b8 0%,#5c55d7 100%) !important;
        color:#ffffff !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
        color:#ffffff !important;
        -webkit-text-fill-color:#ffffff !important;
        opacity:1 !important;
    }
    [data-testid="stExpander"] summary svg {
        color:#ffffff !important;
        fill:none !important;
        stroke:#ffffff !important;
    }
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background:#ffffff !important;
        color:#17243b !important;
        padding:16px !important;
    }
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
        color:#17243b !important;
        -webkit-text-fill-color:#17243b !important;
        opacity:1 !important;
    }

    /* Main-page PDF uploader: pale drop zone and a clearly contrasting action. */
    [data-testid="stMain"] [data-testid="stFileUploader"] section {
        background:#f7f8ff !important;
        background-color:#f7f8ff !important;
        border:1px dashed #b9c1dc !important;
        border-radius:14px !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploader"] section,
    [data-testid="stMain"] [data-testid="stFileUploader"] section p,
    [data-testid="stMain"] [data-testid="stFileUploader"] section span,
    [data-testid="stMain"] [data-testid="stFileUploader"] section small,
    [data-testid="stMain"] [data-testid="stFileUploader"] section label {
        color:#34445f !important;
        -webkit-text-fill-color:#34445f !important;
        opacity:1 !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploader"] button,
    [data-testid="stMain"] [data-testid="stFileUploader"] button[kind="secondary"],
    [data-testid="stMain"] [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] {
        background:#5b55df !important;
        background-color:#5b55df !important;
        color:#ffffff !important;
        -webkit-text-fill-color:#ffffff !important;
        border:1px solid #5b55df !important;
        border-radius:10px !important;
        box-shadow:0 4px 10px rgba(91,85,223,.16) !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploader"] button:hover,
    [data-testid="stMain"] [data-testid="stFileUploader"] button[kind="secondary"]:hover {
        background:#4842c5 !important;
        background-color:#4842c5 !important;
        color:#ffffff !important;
        -webkit-text-fill-color:#ffffff !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploader"] button *,
    [data-testid="stMain"] [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] * {
        color:#ffffff !important;
        -webkit-text-fill-color:#ffffff !important;
        fill:#ffffff !important;
        stroke:#ffffff !important;
    }

    /* Streamlit's collapsed/expanded sidebar controls were low-contrast on the header. */
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] button,
    button[data-testid="stSidebarCollapseButton"] {
        background:#5b55df !important;
        background-color:#5b55df !important;
        color:#ffffff !important;
        border:1px solid #5149c9 !important;
        border-radius:11px !important;
        box-shadow:0 4px 12px rgba(91,85,223,.20) !important;
        opacity:1 !important;
    }
    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="stSidebarCollapseButton"]:hover,
    [data-testid="stSidebarCollapseButton"] button:hover,
    button[data-testid="stSidebarCollapseButton"]:hover {
        background:#4842c5 !important;
        background-color:#4842c5 !important;
    }
    [data-testid="stSidebarCollapsedControl"] button svg,
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stSidebarCollapseButton"] button svg,
    button[data-testid="stSidebarCollapseButton"] svg {
        color:#ffffff !important;
        fill:none !important;
        stroke:#ffffff !important;
        opacity:1 !important;
    }
    [data-testid="stSidebarCollapsedControl"] button svg *,
    [data-testid="stSidebarCollapseButton"] svg *,
    [data-testid="stSidebarCollapseButton"] button svg *,
    button[data-testid="stSidebarCollapseButton"] svg * {
        color:#ffffff !important;
        fill:#ffffff !important;
        stroke:#ffffff !important;
    }

    [data-testid="stAlert"] { border-radius:13px !important; }
    .footer { text-align:center; color:#929db0; font-size:10px; padding:25px 0 5px; }

    /* Tablet and phone layout. Columns become full-width and touch targets enlarge. */
    @media (max-width: 850px) {
        [data-testid="stMainBlockContainer"] { padding:1rem .9rem 6rem !important; }
        .topline { align-items:flex-start; }
        .ready-pill { display:none; }
        .hero { border-radius:18px; }
        .document-banner { align-items:flex-start; }
        .indexed-pill { display:none; }
        [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; gap:.7rem !important; }
        [data-testid="column"] { flex:1 1 100% !important; width:100% !important; min-width:100% !important; }
        .feature-card { min-height:auto; }
        .metric-card { min-height:80px; }
        [data-testid="stChatInput"] { border-radius:14px !important; }
        [data-testid="stChatInput"] textarea { font-size:16px !important; }
    }

    @media (max-width: 480px) {
        .main-title { font-size:28px; letter-spacing:-.8px; }
        .main-subtitle { font-size:12px; }
        .hero { padding:22px 19px; margin-top:13px; }
        .hero-title { font-size:24px; }
        .upload-panel { padding:15px; }
        .document-banner { padding:13px; gap:10px; }
        [data-testid="stChatMessage"] { padding:12px 13px !important; }
        .stButton > button { min-height:44px !important; }
    }


    /* Final, high-specificity fix for Streamlit's sidebar open/close control.
       Streamlit has used different test IDs across releases, so cover the
       collapsed-control wrapper, collapse/expand wrappers, and header button. */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stExpandSidebarButton"],
    [data-testid="stCollapseSidebarButton"],
    [data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"],
    [data-testid="stHeader"] [data-testid="stSidebarCollapseButton"],
    [data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
    [data-testid="stHeader"] [data-testid="stCollapseSidebarButton"] {
        background: #5b55df !important;
        background-color: #5b55df !important;
        border: 1px solid #5149c9 !important;
        border-radius: 11px !important;
        box-shadow: 0 4px 12px rgba(91, 85, 223, .24) !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stExpandSidebarButton"] button,
    [data-testid="stCollapseSidebarButton"] button,
    [data-testid="stHeader"] button[data-testid="stBaseButton-headerNoPadding"],
    [data-testid="stHeader"] button[aria-label*="sidebar" i],
    [data-testid="stHeader"] button[title*="sidebar" i] {
        appearance: none !important;
        -webkit-appearance: none !important;
        background: #5b55df !important;
        background-color: #5b55df !important;
        background-image: none !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 1px solid #5149c9 !important;
        border-radius: 11px !important;
        box-shadow: 0 4px 12px rgba(91, 85, 223, .24) !important;
        opacity: 1 !important;
        min-width: 38px !important;
        min-height: 38px !important;
    }

    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stExpandSidebarButton"] button:hover,
    [data-testid="stCollapseSidebarButton"] button:hover,
    [data-testid="stHeader"] button[data-testid="stBaseButton-headerNoPadding"]:hover,
    [data-testid="stHeader"] button[aria-label*="sidebar" i]:hover,
    [data-testid="stHeader"] button[title*="sidebar" i]:hover {
        background: #4842c5 !important;
        background-color: #4842c5 !important;
        border-color: #4842c5 !important;
        color: #ffffff !important;
    }

    [data-testid="stSidebarCollapsedControl"] button > div,
    [data-testid="stSidebarCollapseButton"] button > div,
    [data-testid="stExpandSidebarButton"] button > div,
    [data-testid="stCollapseSidebarButton"] button > div,
    [data-testid="stHeader"] button[data-testid="stBaseButton-headerNoPadding"] > div {
        background: transparent !important;
        background-color: transparent !important;
        color: #ffffff !important;
    }

    [data-testid="stSidebarCollapsedControl"] button svg,
    [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stExpandSidebarButton"] button svg,
    [data-testid="stCollapseSidebarButton"] button svg,
    [data-testid="stHeader"] button[data-testid="stBaseButton-headerNoPadding"] svg,
    [data-testid="stHeader"] button[aria-label*="sidebar" i] svg,
    [data-testid="stHeader"] button[title*="sidebar" i] svg {
        color: #ffffff !important;
        stroke: #ffffff !important;
        fill: none !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebarCollapsedControl"] button svg *,
    [data-testid="stSidebarCollapseButton"] button svg *,
    [data-testid="stExpandSidebarButton"] button svg *,
    [data-testid="stCollapseSidebarButton"] button svg *,
    [data-testid="stHeader"] button[data-testid="stBaseButton-headerNoPadding"] svg *,
    [data-testid="stHeader"] button[aria-label*="sidebar" i] svg *,
    [data-testid="stHeader"] button[title*="sidebar" i] svg * {
        color: #ffffff !important;
        stroke: #ffffff !important;
        fill: none !important;
    }

    /* ------------------------------------------------------------------
       FINAL UPLOADER + NOTICE CONTRAST OVERRIDES
       These rules are intentionally global to the uploader widget. Some
       Streamlit releases render its file chips outside the older stMain
       wrapper, so avoid depending on that wrapper in the selectors.
       ------------------------------------------------------------------ */

    /* Streamlit alert fallbacks: dark readable text on pale backgrounds. */
    html body .stApp [data-testid="stAlert"],
    html body .stApp [role="alert"] {
        background: #eef3ff !important;
        background-color: #eef3ff !important;
        border: 1px solid #d7e2f4 !important;
        border-radius: 13px !important;
        color: #20304b !important;
        -webkit-text-fill-color: #20304b !important;
        opacity: 1 !important;
    }
    html body .stApp [data-testid="stAlert"] *,
    html body .stApp [role="alert"] * {
        color: #20304b !important;
        -webkit-text-fill-color: #20304b !important;
        opacity: 1 !important;
    }
    html body .stApp [data-testid="stAlert"] a,
    html body .stApp [role="alert"] a {
        color: #5149c9 !important;
        -webkit-text-fill-color: #5149c9 !important;
        text-decoration: underline !important;
    }

    /* Custom duplicate notice used instead of st.info for predictable contrast. */
    .duplicate-notice {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        width: 100%;
        box-sizing: border-box;
        margin: 10px 0 14px;
        padding: 12px 14px;
        border: 1px solid #d9e2f4;
        border-left: 4px solid #5b55df;
        border-radius: 12px;
        background: #f0f4ff;
        color: #20304b !important;
        -webkit-text-fill-color: #20304b !important;
        font-family: 'DM Sans', sans-serif;
        font-size: 13px;
        line-height: 1.55;
    }
    .duplicate-notice * {
        color: #20304b !important;
        -webkit-text-fill-color: #20304b !important;
        opacity: 1 !important;
    }
    .duplicate-notice-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex: 0 0 20px;
        width: 20px;
        height: 20px;
        margin-top: 1px;
        border-radius: 50%;
        background: #e2e7ff;
        color: #5149c9 !important;
        -webkit-text-fill-color: #5149c9 !important;
        font-size: 12px;
        font-weight: 800;
    }
    .duplicate-notice-content { min-width: 0; overflow-wrap: anywhere; }
    .duplicate-notice-title { display: block; color: #17243b !important; font-weight: 800; }
    .duplicate-notice-files { display: block; margin-top: 2px; color: #40516f !important; font-weight: 500; }

    /* File-uploader drop zone and instructions. */
    html body .stApp div[data-testid="stFileUploader"] section,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
        background: #f7f8ff !important;
        background-color: #f7f8ff !important;
        border: 1px dashed #b9c1dc !important;
        border-radius: 14px !important;
        color: #34445f !important;
        -webkit-text-fill-color: #34445f !important;
    }
    html body .stApp div[data-testid="stFileUploader"] section *,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] *,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] * {
        color: #34445f !important;
        -webkit-text-fill-color: #34445f !important;
        opacity: 1 !important;
    }

    /* Upload/Browse action: indigo surface with white label. */
    html body .stApp div[data-testid="stFileUploader"] button:not([data-testid="stFileUploaderDeleteBtn"]),
    html body .stApp div[data-testid="stFileUploader"] button[kind="secondary"] {
        background: #5b55df !important;
        background-color: #5b55df !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 1px solid #5149c9 !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 10px rgba(91,85,223,.16) !important;
    }
    html body .stApp div[data-testid="stFileUploader"] button:not([data-testid="stFileUploaderDeleteBtn"]) *,
    html body .stApp div[data-testid="stFileUploader"] button[kind="secondary"] * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        fill: #ffffff !important;
        stroke: #ffffff !important;
    }

    /* Selected PDF chip/card: light surface and dark text. Use both legacy
       test IDs and generic list selectors for Streamlit uploader variations. */
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
    html body .stApp div[data-testid="stFileUploader"] [role="listitem"],
    html body .stApp div[data-testid="stFileUploader"] li {
        position: relative !important;
        box-sizing: border-box !important;
        min-width: 0 !important;
        padding: 10px 38px 10px 12px !important;
        margin: 7px 0 !important;
        background: #ffffff !important;
        background-color: #ffffff !important;
        border: 1px solid #dce3ef !important;
        border-radius: 11px !important;
        color: #1b2942 !important;
        -webkit-text-fill-color: #1b2942 !important;
        opacity: 1 !important;
    }
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] *,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] *,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileSize"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileSize"] *,
    html body .stApp div[data-testid="stFileUploader"] [role="listitem"] *,
    html body .stApp div[data-testid="stFileUploader"] li * {
        color: #1b2942 !important;
        -webkit-text-fill-color: #1b2942 !important;
        opacity: 1 !important;
    }
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] svg,
    html body .stApp div[data-testid="stFileUploader"] [role="listitem"] svg,
    html body .stApp div[data-testid="stFileUploader"] li svg {
        color: #65738d !important;
        fill: none !important;
        stroke: #65738d !important;
    }

    /* Compact theme-matched remove X, anchored to the top-right of each file. */
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"],
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="remove" i],
    html body .stApp div[data-testid="stFileUploader"] button[title*="remove" i],
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="delete" i],
    html body .stApp div[data-testid="stFileUploader"] button[title*="delete" i] {
        position: absolute !important;
        top: 6px !important;
        right: 6px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 22px !important;
        min-width: 22px !important;
        height: 22px !important;
        min-height: 22px !important;
        padding: 0 !important;
        margin: 0 !important;
        background: #f2f0ff !important;
        background-color: #f2f0ff !important;
        color: #5b55df !important;
        -webkit-text-fill-color: #5b55df !important;
        border: 1px solid #e0ddff !important;
        border-radius: 50% !important;
        box-shadow: none !important;
        opacity: 1 !important;
        cursor: pointer !important;
        z-index: 2 !important;
    }
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"] svg,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] svg,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="remove" i] svg,
    html body .stApp div[data-testid="stFileUploader"] button[title*="remove" i] svg,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="delete" i] svg,
    html body .stApp div[data-testid="stFileUploader"] button[title*="delete" i] svg {
        display: block !important;
        width: 12px !important;
        height: 12px !important;
        color: #5b55df !important;
        fill: none !important;
        stroke: #5b55df !important;
        opacity: 1 !important;
    }
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"] svg *,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] svg *,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="remove" i] svg *,
    html body .stApp div[data-testid="stFileUploader"] button[title*="remove" i] svg *,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="delete" i] svg *,
    html body .stApp div[data-testid="stFileUploader"] button[title*="delete" i] svg * {
        fill: none !important;
        stroke: #5b55df !important;
        stroke-width: 2.2px !important;
        stroke-linecap: round !important;
        stroke-linejoin: round !important;
    }
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"]:hover,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"]:hover,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="remove" i]:hover,
    html body .stApp div[data-testid="stFileUploader"] button[title*="remove" i]:hover,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="delete" i]:hover,
    html body .stApp div[data-testid="stFileUploader"] button[title*="delete" i]:hover {
        background: #e9e6ff !important;
        background-color: #e9e6ff !important;
        border-color: #c9c3ff !important;
    }

    /* Preserve the existing always-visible, theme-colored sidebar close control. */
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button {
        display: inline-flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] {
        position: relative !important;
        z-index: 1001 !important;
        margin-left: 8px !important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button {
        appearance: none !important;
        -webkit-appearance: none !important;
        background: #5b55df !important;
        background-color: #5b55df !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 1px solid #5149c9 !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 12px rgba(91,85,223,.24) !important;
        min-width: 36px !important;
        min-height: 36px !important;
        opacity: 1 !important;
        visibility: visible !important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button:hover {
        background: #4842c5 !important;
        background-color: #4842c5 !important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button svg *,
    [data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] button svg * {
        color: #ffffff !important;
        fill: none !important;
        stroke: #ffffff !important;
        opacity: 1 !important;
    }

    @media (max-width: 640px) {
        .duplicate-notice { padding: 11px 12px; font-size: 12px; }
        html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
        html body .stApp div[data-testid="stFileUploader"] [role="listitem"],
        html body .stApp div[data-testid="stFileUploader"] li {
            padding: 9px 34px 9px 10px !important;
        }
    }



    /* FINAL UPLOADER CARD LAYOUT
       Each selected PDF gets its own visible card. The native remove control
       is anchored just above the card's top-left corner, not at the far edge. */
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
    html body .stApp div[data-testid="stFileUploader"] [role="listitem"],
    html body .stApp div[data-testid="stFileUploader"] li {
        position: relative !important;
        display: block !important;
        box-sizing: border-box !important;
        overflow: visible !important;
        min-width: 0 !important;
        margin: 19px 0 10px !important;
        padding: 13px 40px 12px 14px !important;
        background: #ffffff !important;
        background-color: #ffffff !important;
        border: 1px solid #d9e1ef !important;
        border-radius: 12px !important;
        box-shadow: 0 3px 10px rgba(24, 39, 70, .045) !important;
        color: #1b2942 !important;
        -webkit-text-fill-color: #1b2942 !important;
    }

    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] *,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"] *,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileSize"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFileSize"] *,
    html body .stApp div[data-testid="stFileUploader"] [role="listitem"] *,
    html body .stApp div[data-testid="stFileUploader"] li * {
        color: #1b2942 !important;
        -webkit-text-fill-color: #1b2942 !important;
        opacity: 1 !important;
    }

    /* Small indigo X, floating just above the top-left of EACH PDF card. */
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button[data-testid="stFileUploaderDeleteBtn"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] [data-testid="stFileUploaderDeleteBtn"],
    html body .stApp div[data-testid="stFileUploader"] [role="listitem"] button[data-testid="stFileUploaderDeleteBtn"],
    html body .stApp div[data-testid="stFileUploader"] li button[data-testid="stFileUploaderDeleteBtn"],
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"] {
        position: absolute !important;
        top: -10px !important;
        left: -9px !important;
        right: auto !important;
        bottom: auto !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 21px !important;
        min-width: 21px !important;
        max-width: 21px !important;
        height: 21px !important;
        min-height: 21px !important;
        max-height: 21px !important;
        padding: 0 !important;
        margin: 0 !important;
        background: #5b55df !important;
        background-color: #5b55df !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 2px solid #ffffff !important;
        border-radius: 50% !important;
        box-shadow: 0 2px 7px rgba(48, 54, 130, .22) !important;
        opacity: 1 !important;
        z-index: 20 !important;
        cursor: pointer !important;
    }

    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"] svg,
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"] svg * {
        display: block !important;
        width: 11px !important;
        height: 11px !important;
        color: #ffffff !important;
        fill: none !important;
        stroke: #ffffff !important;
        stroke-width: 2.4px !important;
        stroke-linecap: round !important;
        stroke-linejoin: round !important;
        opacity: 1 !important;
    }

    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"]:hover {
        background: #4842c5 !important;
        background-color: #4842c5 !important;
        transform: scale(1.05);
    }

    /* The uploader help tooltip: show a clear lowercase i in a filled circle. */
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stTooltipIcon"],
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stTooltipIcon"] button,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="help" i] {
        position: relative !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 17px !important;
        min-width: 17px !important;
        height: 17px !important;
        min-height: 17px !important;
        padding: 0 !important;
        margin-left: 4px !important;
        border: 1px solid #aaa5f3 !important;
        border-radius: 50% !important;
        background: #eeedff !important;
        color: #5149c9 !important;
        -webkit-text-fill-color: #5149c9 !important;
        box-shadow: none !important;
    }
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stTooltipIcon"] svg,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stTooltipIcon"] button svg,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="help" i] svg {
        display: none !important;
    }
    html body .stApp div[data-testid="stFileUploader"] button[data-testid="stTooltipIcon"]::after,
    html body .stApp div[data-testid="stFileUploader"] [data-testid="stTooltipIcon"] button::after,
    html body .stApp div[data-testid="stFileUploader"] button[aria-label*="help" i]::after {
        content: "i" !important;
        display: block !important;
        color: #5149c9 !important;
        -webkit-text-fill-color: #5149c9 !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 11px !important;
        font-weight: 800 !important;
        line-height: 1 !important;
    }

    @media (max-width: 640px) {
        html body .stApp div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
        html body .stApp div[data-testid="stFileUploader"] [role="listitem"],
        html body .stApp div[data-testid="stFileUploader"] li {
            margin-top: 18px !important;
            padding: 12px 36px 11px 12px !important;
        }
        html body .stApp div[data-testid="stFileUploader"] button[data-testid="stFileUploaderDeleteBtn"] {
            top: -9px !important;
            left: -7px !important;
            width: 20px !important;
            min-width: 20px !important;
            height: 20px !important;
            min-height: 20px !important;
        }
    }



    /* REFINED PDF FILE TILES — keep CourseMate's indigo/lavender palette.
       The uploader's selected-file rows are styled as individual cards,
       with each native remove control anchored to its own card. */
    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
        position: relative !important;
        display: flex !important;
        align-items: center !important;
        box-sizing: border-box !important;
        width: auto !important;
        min-width: 0 !important;
        min-height: 66px !important;
        margin: 15px 8px 8px 0 !important;
        padding: 13px 42px 12px 14px !important;
        overflow: visible !important;
        background: #f7f6ff !important;
        background-color: #f7f6ff !important;
        border: 1px solid #dcd9ff !important;
        border-radius: 13px !important;
        box-shadow: 0 3px 10px rgba(49, 43, 130, .07) !important;
        color: #202b45 !important;
        -webkit-text-fill-color: #202b45 !important;
    }

    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * {
        color: #202b45 !important;
        -webkit-text-fill-color: #202b45 !important;
        opacity: 1 !important;
    }

    /* Keep multiple uploaded PDFs visually distinct and let them wrap on phones. */
    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFileList"] {
        display: flex !important;
        flex-wrap: wrap !important;
        align-items: stretch !important;
        gap: 8px !important;
        overflow: visible !important;
    }

    /* Small theme-matched remove button at the upper-right of each file tile. */
    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button[data-testid="stFileUploaderDeleteBtn"],
    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] [data-testid="stFileUploaderDeleteBtn"] {
        position: absolute !important;
        top: -9px !important;
        right: -8px !important;
        left: auto !important;
        bottom: auto !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 21px !important;
        min-width: 21px !important;
        max-width: 21px !important;
        height: 21px !important;
        min-height: 21px !important;
        max-height: 21px !important;
        padding: 0 !important;
        margin: 0 !important;
        background: #5b55df !important;
        background-color: #5b55df !important;
        border: 2px solid #ffffff !important;
        border-radius: 50% !important;
        box-shadow: 0 2px 6px rgba(45, 39, 135, .2) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
        z-index: 5 !important;
        cursor: pointer !important;
    }

    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button[data-testid="stFileUploaderDeleteBtn"] svg,
    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button[data-testid="stFileUploaderDeleteBtn"] svg * {
        display: block !important;
        width: 10px !important;
        height: 10px !important;
        fill: none !important;
        stroke: #ffffff !important;
        stroke-width: 2.5px !important;
        stroke-linecap: round !important;
        stroke-linejoin: round !important;
    }

    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button[data-testid="stFileUploaderDeleteBtn"]:hover {
        background: #4842c5 !important;
        background-color: #4842c5 !important;
        transform: scale(1.06);
    }

    @media (max-width: 640px) {
        html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
            width: 100% !important;
            margin: 13px 0 7px !important;
            padding: 12px 38px 11px 12px !important;
        }
    }

    /* ------------------------------------------------------------------
       INDIVIDUAL PENDING-PDF CARDS
       Native selected-file chips are hidden. Each queued PDF is rendered
       by Streamlit as its own bordered card with its own remove button.
       ------------------------------------------------------------------ */
    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
    html body .stApp [data-testid="stFileUploader"] [data-testid="stFileUploaderFileList"] {
        display: none !important;
    }

    .pending-pdf-card {
        box-sizing: border-box;
        width: 100%;
        margin: 0 0 13px;
        padding: 15px 16px 14px;
        border: 1px solid #dcd9ff;
        border-radius: 15px;
        background: linear-gradient(135deg, #ffffff 0%, #f7f6ff 100%);
        box-shadow: 0 4px 13px rgba(49, 43, 130, .055);
        color: #202b45 !important;
        overflow: hidden;
    }
    .pending-pdf-card * {
        box-sizing: border-box;
        color: #202b45 !important;
        -webkit-text-fill-color: #202b45 !important;
        opacity: 1 !important;
    }
    .pending-pdf-card-topline {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin-bottom: 10px;
    }
    .pending-pdf-label {
        color: #7771d9 !important;
        -webkit-text-fill-color: #7771d9 !important;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: 1.25px;
        text-transform: uppercase;
    }
    .pending-pdf-size {
        color: #7b879d !important;
        -webkit-text-fill-color: #7b879d !important;
        font-size: 10px;
        font-weight: 600;
        white-space: nowrap;
    }
    .pending-pdf-main {
        display: flex;
        align-items: center;
        gap: 12px;
        min-width: 0;
    }
    .pending-pdf-icon {
        display: flex;
        flex: 0 0 42px;
        width: 42px;
        height: 46px;
        align-items: center;
        justify-content: center;
        border: 1px solid #f2d5d9;
        border-radius: 12px;
        background: #fff0f2;
        color: #d84b62 !important;
        -webkit-text-fill-color: #d84b62 !important;
        font-size: 11px;
        font-weight: 900;
        letter-spacing: .4px;
    }
    .pending-pdf-copy { min-width: 0; flex: 1 1 auto; }
    .pending-pdf-name {
        color: #1b2942 !important;
        -webkit-text-fill-color: #1b2942 !important;
        font-family: 'Manrope', sans-serif;
        font-size: 13px;
        font-weight: 800;
        line-height: 1.45;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .pending-pdf-subtitle {
        color: #7b879d !important;
        -webkit-text-fill-color: #7b879d !important;
        margin-top: 3px;
        font-size: 10px;
        line-height: 1.5;
    }
    .pending-pdf-ready {
        flex: 0 0 auto;
        padding: 5px 8px;
        border: 1px solid #d7f0e8;
        border-radius: 999px;
        background: #effaf6;
        color: #168267 !important;
        -webkit-text-fill-color: #168267 !important;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: .5px;
    }

    /* Each keyed PDF wrapper is the positioning context for its own X. */
    div[class*="st-key-pending_pdf_card_"] {
        position: relative !important;
        overflow: visible !important;
        width: 100% !important;
    }
    /* The remove control sits at the top-right corner of its own PDF card. */
    div[class*="st-key-remove_pending_pdf_"] {
        position: absolute !important;
        top: 8px !important;
        right: 8px !important;
        z-index: 20 !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        width: 25px !important;
        min-width: 25px !important;
        height: 25px !important;
        min-height: 25px !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    div[class*="st-key-remove_pending_pdf_"] button {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 25px !important;
        min-width: 25px !important;
        max-width: 25px !important;
        height: 25px !important;
        min-height: 25px !important;
        max-height: 25px !important;
        padding: 0 !important;
        border: 1px solid #d9d5ff !important;
        border-radius: 50% !important;
        background: #eeedff !important;
        color: #5149c9 !important;
        -webkit-text-fill-color: #5149c9 !important;
        box-shadow: 0 2px 6px rgba(70, 62, 168, .10) !important;
        font-size: 17px !important;
        font-weight: 500 !important;
        line-height: 1 !important;
    }
    .pending-pdf-card-topline {
        padding-right: 34px;
    }
    div[class*="st-key-remove_pending_pdf_"] button:hover {
        background: #5b55df !important;
        border-color: #5b55df !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    div[class*="st-key-remove_pending_pdf_"] button p {
        color: inherit !important;
        -webkit-text-fill-color: inherit !important;
        font-size: 17px !important;
        line-height: 1 !important;
        margin: 0 !important;
    }

    @media (max-width: 640px) {
        .pending-pdf-card { padding: 13px 12px; border-radius: 13px; }
        .pending-pdf-main { gap: 9px; }
        .pending-pdf-icon { flex-basis: 38px; width: 38px; height: 42px; }
        .pending-pdf-name { font-size: 12px; }
        .pending-pdf-ready { display: none; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# 5. MODELS
# ============================================================================

@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return NemotronEmbeddings()


@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatGroq(model="openai/gpt-oss-120b")


# ============================================================================
# 6. LIBRARY AND DOCUMENT OPERATIONS
# ============================================================================

def load_library():
    os.makedirs(DB_DIRECTORY, exist_ok=True)
    if not os.path.exists(LIBRARY_FILE):
        return {}
    try:
        with open(LIBRARY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as exc:
        st.error(f"Could not read this session's library: {exc}")
        return {}


def save_library(library):
    os.makedirs(SESSION_DIRECTORY, exist_ok=True)
    with open(LIBRARY_FILE, "w", encoding="utf-8") as file:
        json.dump(library, file, indent=4)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are CourseMate AI, a helpful AI learning assistant.
Answer the user's question using ONLY the provided context.

Instructions:
1. Give accurate and relevant answers.
2. Explain difficult concepts in simple language.
3. Use examples when helpful.
4. Do not make up information.
5. Do not use external knowledge.
6. If the answer is not available in the context, say exactly:
   "I could not find the answer in the document.""",
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}""",
        ),
    ]
)


def process_pdf(uploaded_file=None, *, file_name=None, file_bytes=None):
    """Index a PDF from either a Streamlit upload or queued file bytes."""
    book_id = uuid.uuid4().hex
    collection_name = f"book_{book_id}"
    temp_path = None

    if file_bytes is None:
        if uploaded_file is None:
            raise ValueError("No PDF file was provided.")
        file_bytes = uploaded_file.getvalue()
    if file_name is None:
        file_name = getattr(uploaded_file, "name", "Uploaded document.pdf")

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        documents = PyPDFLoader(temp_path).load()
        if not documents:
            raise ValueError("No readable content was found in this PDF.")

        splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        chunks = splitter.split_documents(documents)
        if not chunks:
            raise ValueError("No text chunks could be extracted from this PDF.")

        bar = st.progress(0, text="Loading embedding model...")

        try:
            store = Chroma(
                collection_name=collection_name,
                persist_directory=DB_DIRECTORY,
                embedding_function=get_embedding_model(),
            )

            for start in range(0, len(chunks), 16):
                end = min(start + 16, len(chunks))

                bar.progress(
                    start / len(chunks),
                    text=f"Indexing chunks {start + 1}–{end} of {len(chunks)}"
                )

                store.add_documents(chunks[start:end])

            bar.progress(1.0, text="Indexing completed!")

        finally:
            bar.empty()

        return {
            "id": book_id,
            "name": file_name,
            "collection": collection_name,
            "pages": len(documents),
            "chunks": len(chunks),
            "size": len(file_bytes),
            "hash": hashlib.sha256(file_bytes).hexdigest(),
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def get_vectorstore(book):
    return Chroma(
        collection_name=book["collection"],
        persist_directory=DB_DIRECTORY,
        embedding_function=get_embedding_model(),
    )


def delete_book(book_id, library):
    book = library.get(book_id)
    if not book:
        return False

    get_vectorstore(book).delete_collection()
    del library[book_id]
    save_library(library)
    st.session_state.chat_histories.pop(book_id, None)

    if st.session_state.selected_book == book_id:
        st.session_state.selected_book = None
    if st.session_state.pending_delete_book == book_id:
        st.session_state.pending_delete_book = None
    return True


def delete_all_books(library):
    for book_id in list(library.keys()):
        delete_book(book_id, library)
    st.session_state.chat_histories = {}
    st.session_state.selected_book = None
    st.session_state.confirm_delete_all = False


def get_answer(query, book):
    vectorstore = get_vectorstore(book)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )
    docs = retriever.invoke(query)
    if not docs:
        return "I could not find the answer in the document.", []

    context = "\n\n".join(
        f"Page {doc.metadata.get('page', 0) + 1}:\n{doc.page_content}"
        for doc in docs
    )
    response = get_llm().invoke(prompt.invoke({"context": context, "question": query}))
    source_pages = sorted({doc.metadata.get("page", 0) + 1 for doc in docs})
    return response.content, source_pages


# ============================================================================
# 7. PRESENTATION HELPERS
# ============================================================================

def esc(value):
    return html.escape(str(value))


def format_size(size_bytes):
    size_bytes = int(size_bytes or 0)
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def metric_card(label, value, note):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{esc(label)}</div>
        <div class="metric-value">{esc(value)}</div>
        <div class="metric-note">{esc(note)}</div></div>""",
        unsafe_allow_html=True,
    )


def feature_card(icon, title, copy):
    st.markdown(
        f"""<div class="feature-card"><div class="feature-icon">{icon}</div>
        <div class="feature-title">{esc(title)}</div>
        <div class="feature-copy">{esc(copy)}</div></div>""",
        unsafe_allow_html=True,
    )


def render_document_card(book):
    st.markdown(
        f"""<div class="document-card">
        <div style="display:flex;align-items:flex-start;gap:12px;">
            <div class="document-icon">📄</div>
            <div style="min-width:0;flex:1;">
                <div class="document-name">{esc(book.get('name', 'Untitled PDF'))}</div>
                <div class="document-meta">{int(book.get('pages', 0)):,} pages&nbsp; · &nbsp;{int(book.get('chunks', 0)):,} chunks<br>{format_size(book.get('size', 0))}</div>
            </div>
        </div></div>""",
        unsafe_allow_html=True,
    )


# ============================================================================
# 8. LOAD SESSION LIBRARY
# ============================================================================

library = load_library()


# ============================================================================
# 9. SIDEBAR — DOCUMENT NAVIGATION AND MANAGEMENT
# ============================================================================

with st.sidebar:
    st.markdown(
        """<div class="brand-row"><div class="brand-mark">✦</div><div>
        <div class="brand-title">CourseMate AI</div>
        <div class="brand-caption">YOUR PERSONAL STUDY SPACE</div></div></div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Your document library</div>', unsafe_allow_html=True)
    st.caption(f"{len(library)} document{'s' if len(library) != 1 else ''} saved in this session")

    if library:
        for book_id, book in reversed(list(library.items())):
            active = st.session_state.selected_book == book_id
            st.markdown(
                f"""<div class="side-doc {'active' if active else ''}">
                <div class="side-doc-name">📄 {esc(book.get('name', 'Untitled PDF'))}</div>
                <div class="side-doc-meta">{int(book.get('pages', 0))} pages · {int(book.get('chunks', 0))} chunks</div>
                </div>""",
                unsafe_allow_html=True,
            )
            open_col, remove_col = st.columns([1.3, 1])
            with open_col:
                if st.button(
                    "Open" if not active else "Opened",
                    key=f"sidebar_open_{book_id}",
                    type="primary" if active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.selected_book = book_id
                    st.session_state.pending_delete_book = None
                    st.rerun()
            with remove_col:
                if st.button("Remove", key=f"sidebar_remove_{book_id}", use_container_width=True):
                    st.session_state.pending_delete_book = book_id
                    st.rerun()

            if st.session_state.pending_delete_book == book_id:
                st.warning(f"Remove **{book.get('name', 'this document')}** and its chat history?")
                yes_col, no_col = st.columns(2)
                with yes_col:
                    if st.button("Confirm", key=f"confirm_remove_{book_id}", type="primary", use_container_width=True):
                        try:
                            delete_book(book_id, library)
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not remove document: {exc}")
                with no_col:
                    if st.button("Cancel", key=f"cancel_remove_{book_id}", use_container_width=True):
                        st.session_state.pending_delete_book = None
                        st.rerun()
    else:
        st.markdown(
            '<div style="color:#aab6cd;font-size:11px;line-height:1.7;padding:9px 2px;">Your library is empty. Add a PDF from the main workspace to get started.</div>',
            unsafe_allow_html=True,
        )

    if library:
        st.divider()
        if st.session_state.selected_book and st.button("Clear current conversation", use_container_width=True):
            st.session_state.chat_histories[st.session_state.selected_book] = []
            st.rerun()

        if st.button("Delete all documents", use_container_width=True):
            st.session_state.confirm_delete_all = True

        if st.session_state.confirm_delete_all:
            st.warning("This permanently removes every document in this session.")
            acknowledged = st.checkbox("I understand", key="delete_all_ack")
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                if st.button("Delete all", type="primary", disabled=not acknowledged, use_container_width=True):
                    try:
                        delete_all_books(library)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not clear library: {exc}")
            with cancel_col:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.confirm_delete_all = False
                    st.rerun()

    st.markdown(
        '<div class="side-foot">PRIVATE SESSION WORKSPACE<br>Documents are kept in a separate folder for each browser session.</div>',
        unsafe_allow_html=True,
    )


# ============================================================================
# 10. MAIN HEADER
# ============================================================================

st.markdown(
    """<div class="topline"><div>
    <div class="eyebrow">A calmer way to learn</div>
    <div class="main-title">Meet your study companion.</div>
    <div class="main-subtitle">Turn your PDFs into a focused learning space. Ask questions, understand difficult topics, and see which pages support each answer.</div>
    </div><div class="ready-pill"><span class="ready-dot"></span> Workspace ready</div></div>""",
    unsafe_allow_html=True,
)


# ============================================================================
# 11. UPLOAD ZONE — IN THE MAIN PAGE FOR MOBILE ACCESSIBILITY
# ============================================================================

with st.expander("＋  Add study documents (PDF)", expanded=not bool(library)):
    st.markdown(
        '<div class="upload-title">Build your document library</div>'
        '<div class="upload-copy">Add textbooks, lecture notes, manuals, or research papers. '
        'Each PDF can be up to 100 MB.</div>',
        unsafe_allow_html=True,
    )

    # The upload widget accepts a batch. We copy each file into session state,
    # rotate the widget key to clear its native preview, and render our own
    # independently removable PDF cards below.
    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"main_pdf_uploader_{st.session_state.upload_widget_version}",
        help="PDF format only. Maximum 100 MB per file.",
    )

    if uploaded_files:
        existing_hashes = {book.get("hash") for book in library.values()}
        pending_hashes = {item["hash"] for item in st.session_state.pending_uploads}
        duplicate_names = []
        size_errors = []

        for uploaded in uploaded_files:
            file_bytes = uploaded.getvalue()
            file_hash = hashlib.sha256(file_bytes).hexdigest()

            if len(file_bytes) > MAX_FILE_SIZE:
                size_errors.append(uploaded.name)
            elif (
                file_hash in existing_hashes
                or file_hash in pending_hashes
                or (uploaded.name, file_hash) in st.session_state.processed_uploads
            ):
                duplicate_names.append(uploaded.name)
            else:
                st.session_state.pending_uploads.append(
                    {
                        "name": uploaded.name,
                        "data": file_bytes,
                        "size": len(file_bytes),
                        "hash": file_hash,
                    }
                )
                pending_hashes.add(file_hash)

        st.session_state.upload_duplicate_names = duplicate_names
        st.session_state.upload_size_errors = size_errors
        # Reset only the native selector; queued file bytes remain in session state.
        st.session_state.upload_widget_version += 1
        st.rerun()

    # One-time feedback after processing a batch.
    if st.session_state.upload_success_message:
        st.success(st.session_state.upload_success_message)
        st.session_state.upload_success_message = ""
    for message in st.session_state.upload_processing_errors:
        st.error(message)
    st.session_state.upload_processing_errors = []

    duplicate_names = st.session_state.upload_duplicate_names
    if duplicate_names:
        duplicate_list = ", ".join(html.escape(name) for name in duplicate_names)
        st.markdown(
            '<div class="duplicate-notice" role="status">'
            '<span class="duplicate-notice-icon">i</span>'
            '<div class="duplicate-notice-content">'
            '<span class="duplicate-notice-title">Already in your library</span>'
            f'<span class="duplicate-notice-files">{duplicate_list}</span>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    for file_name in st.session_state.upload_size_errors:
        st.markdown(
            '<div class="duplicate-notice" role="alert">'
            '<span class="duplicate-notice-icon">!</span>'
            '<div class="duplicate-notice-content">'
            '<span class="duplicate-notice-title">File exceeds the 100 MB limit</span>'
            f'<span class="duplicate-notice-files">{html.escape(file_name)}</span>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    pending_files = list(st.session_state.pending_uploads)
    if pending_files:
        st.markdown(
            '<div class="section-title" style="margin-top:16px">Selected documents</div>'
            '<div class="section-copy">Each document has its own remove control. '
            'Remove any file before adding the remaining PDFs to your library.</div>',
            unsafe_allow_html=True,
        )

        for item in pending_files:
            file_hash = item["hash"]
            safe_name = html.escape(item["name"])
            size_mb = item["size"] / (1024 * 1024)
            size_label = f"{size_mb:.2f} MB" if size_mb >= 1 else f"{item['size'] / 1024:.0f} KB"

            # Keep this file's remove button and card inside the same keyed
            # container so CSS anchors the button to this card's top-right.
            with st.container(key=f"pending_pdf_card_{file_hash[:16]}"):
                remove_clicked = st.button(
                    "×",
                    key=f"remove_pending_pdf_{file_hash[:16]}",
                    help=f"Remove {item['name']} from the upload queue",
                )
                if remove_clicked:
                    st.session_state.pending_uploads = [
                        queued for queued in st.session_state.pending_uploads
                        if queued["hash"] != file_hash
                    ]
                    st.rerun()

                st.markdown(
                    f'''<div class="pending-pdf-card">
                        <div class="pending-pdf-card-topline">
                            <span class="pending-pdf-label">Selected PDF</span>
                            <span class="pending-pdf-size">{size_label}</span>
                        </div>
                        <div class="pending-pdf-main">
                            <div class="pending-pdf-icon">PDF</div>
                            <div class="pending-pdf-copy">
                                <div class="pending-pdf-name">{safe_name}</div>
                                <div class="pending-pdf-subtitle">Ready to be processed and added to your library</div>
                            </div>
                            <div class="pending-pdf-ready">READY</div>
                        </div>
                    </div>''',
                    unsafe_allow_html=True,
                )

        if st.button(
            f"Process {len(pending_files)} PDF{'s' if len(pending_files) != 1 else ''}",
            type="primary",
            use_container_width=True,
            key="process_main_uploads",
        ):
            progress = st.progress(0, text="Preparing your documents…")
            succeeded_hashes = set()
            errors = []

            for index, item in enumerate(pending_files):
                try:
                    with st.spinner(f"Reading and indexing {item['name']}…"):
                        book = process_pdf(
                            file_name=item["name"],
                            file_bytes=item["data"],
                        )
                        library[book["id"]] = book
                        save_library(library)
                        st.session_state.processed_uploads.add((item["name"], item["hash"]))
                        succeeded_hashes.add(item["hash"])
                except Exception as exc:
                    errors.append(f"{item['name']}: {exc}")

                progress.progress(
                    (index + 1) / len(pending_files),
                    text=f"Processed {index + 1} of {len(pending_files)}",
                )

            progress.empty()
            st.session_state.pending_uploads = [
                item for item in st.session_state.pending_uploads
                if item["hash"] not in succeeded_hashes
            ]
            if succeeded_hashes:
                count = len(succeeded_hashes)
                st.session_state.upload_success_message = (
                    f"Successfully added {count} document{'s' if count != 1 else ''} to your library."
                )
            st.session_state.upload_processing_errors = errors
            if not st.session_state.pending_uploads:
                st.session_state.upload_duplicate_names = []
                st.session_state.upload_size_errors = []
            st.rerun()
    else:
        st.markdown(
            '<div class="upload-copy" style="margin-top:12px">No PDFs selected yet. '
            'Choose one or more files above to see them listed here.</div>',
            unsafe_allow_html=True,
        )

# ============================================================================
# 12. EMPTY LIBRARY LANDING PAGE
# ============================================================================

if not library:
    st.markdown(
        """<div class="hero"><div class="hero-kicker">Your ideas deserve a better workspace</div>
        <div class="hero-title">Less time searching. More time understanding.</div>
        <div class="hero-copy">Upload your study material and let CourseMate AI help you explore it. Every answer is grounded in the content of your selected PDF, with source pages shown alongside the response.</div></div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Everything you need to study smarter</div><div class="section-copy">A simple workflow, from PDF to understanding.</div>', unsafe_allow_html=True)
    feature_cols = st.columns(3, gap="medium")
    with feature_cols[0]:
        feature_card("📄", "Your material, in one place", "Bring textbooks, lecture notes, course handouts, and research papers into a single personal library.")
    with feature_cols[1]:
        feature_card("🧠", "Answers with context", "Relevant passages are retrieved from your document before the AI prepares an answer.")
    with feature_cols[2]:
        feature_card("🔎", "Sources you can trace", "Check the page references used to answer your question and return to the material when needed.")


# ============================================================================
# 13. LIBRARY DASHBOARD
# ============================================================================
elif st.session_state.selected_book not in library:
    st.session_state.selected_book = None

    total_pages = sum(int(book.get("pages", 0)) for book in library.values())
    total_chunks = sum(int(book.get("chunks", 0)) for book in library.values())
    total_bytes = sum(int(book.get("size", 0)) for book in library.values())

    st.markdown(
        """<div class="hero"><div class="hero-kicker">Your personal knowledge hub</div>
        <div class="hero-title">Your documents are ready.</div>
        <div class="hero-copy">Choose a PDF below to open its dedicated AI conversation. Your document library and chat history stay organised by browser session.</div></div>""",
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4, gap="medium")
    with metric_cols[0]:
        metric_card("Documents", f"{len(library)}", "Saved in this library")
    with metric_cols[1]:
        metric_card("Pages", f"{total_pages:,}", "Across all PDFs")
    with metric_cols[2]:
        metric_card("Text chunks", f"{total_chunks:,}", "Indexed for retrieval")
    with metric_cols[3]:
        metric_card("Library size", format_size(total_bytes), "Current session")

    st.markdown('<div class="section-title">Pick up where you left off</div><div class="section-copy">Open a document to start asking questions.</div>', unsafe_allow_html=True)
    books = list(reversed(list(library.items())))
    for start in range(0, len(books), 2):
        doc_cols = st.columns(2, gap="medium")
        for offset, column in enumerate(doc_cols):
            idx = start + offset
            if idx >= len(books):
                continue
            book_id, book = books[idx]
            with column:
                render_document_card(book)
                if st.button("Open document  →", key=f"dashboard_open_{book_id}", type="primary", use_container_width=True):
                    st.session_state.selected_book = book_id
                    st.rerun()


# ============================================================================
# 14. ACTIVE DOCUMENT CHAT
# ============================================================================
else:
    book_id = st.session_state.selected_book
    book = library[book_id]

    st.markdown(
        f"""<div class="document-banner">
        <div class="document-icon">📘</div><div style="min-width:0;flex:1;">
        <div class="eyebrow" style="margin-bottom:4px;">CURRENT STUDY DOCUMENT</div>
        <div class="document-name">{esc(book.get('name', 'Untitled PDF'))}</div>
        <div class="document-meta">{int(book.get('pages', 0)):,} pages · {int(book.get('chunks', 0)):,} searchable chunks · {format_size(book.get('size', 0))}</div>
        </div><div class="indexed-pill">● Indexed</div></div>""",
        unsafe_allow_html=True,
    )

    if book_id not in st.session_state.chat_histories:
        st.session_state.chat_histories[book_id] = []
    chat_history = st.session_state.chat_histories[book_id]

    chat_col, details_col = st.columns([3.15, 1.1], gap="large")

    with chat_col:
        st.markdown('<div class="section-title">Your document conversation</div><div class="section-copy">Ask naturally. CourseMate AI will use this PDF as its source.</div>', unsafe_allow_html=True)

        if not chat_history:
            st.markdown(
                """<div class="document-card" style="margin:8px 0 12px;">
                <div style="font-size:21px;margin-bottom:8px;">👋</div>
                <div style="color:#17243b;font-family:'Manrope',sans-serif;font-size:15px;font-weight:800;margin-bottom:6px;">What would you like to understand?</div>
                <div style="color:#71809a;font-size:12px;line-height:1.7;">Ask for a summary, a simple explanation, key takeaways, or help finding a specific detail in this document.</div>
                </div>""",
                unsafe_allow_html=True,
            )
            suggestions = [
                "Summarise the main ideas in this document.",
                "Explain the most important concepts simply.",
                "What topics should I focus on for revision?",
                "Create a short list of key takeaways.",
            ]
            suggestion_cols = st.columns(2, gap="small")
            for index, suggestion in enumerate(suggestions):
                with suggestion_cols[index % 2]:
                    if st.button(suggestion, key=f"suggestion_{book_id}_{index}", use_container_width=True):
                        st.session_state.suggested_query = suggestion
                        st.rerun()

        for message in chat_history:
            avatar = "🧑‍🎓" if message.get("role") == "user" else "🤖"
            with st.chat_message(message.get("role", "assistant"), avatar=avatar):
                st.markdown(message.get("content", ""))
                if message.get("sources"):
                    st.caption("SOURCE PAGES  ·  " + ", ".join(map(str, message["sources"])))

        query = st.chat_input(f"Ask a question about {book.get('name', 'this document')}…", key=f"chat_input_{book_id}")
        if st.session_state.suggested_query:
            query = st.session_state.suggested_query
            st.session_state.suggested_query = None

        if query and query.strip():
            query = query.strip()
            chat_history.append({"role": "user", "content": query})
            with st.chat_message("user", avatar="🧑‍🎓"):
                st.markdown(query)

            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Reading the relevant passages and preparing your answer…"):
                    try:
                        answer, sources = get_answer(query, book)
                        st.markdown(answer)
                        if sources:
                            st.caption("SOURCE PAGES  ·  " + ", ".join(map(str, sources)))
                        chat_history.append({"role": "assistant", "content": answer, "sources": sources})
                    except Exception as exc:
                        st.error(f"I couldn't generate an answer. Please try again. Details: {exc}")
                        chat_history.pop()
            st.rerun()

    with details_col:
        st.markdown('<div class="section-title">Document details</div><div class="section-copy">A quick view of this PDF.</div>', unsafe_allow_html=True)
        st.markdown(
            f"""<div class="document-card">
            <div class="feature-title">AT A GLANCE</div>
            <div class="document-meta" style="display:flex;justify-content:space-between;border-bottom:1px solid #edf0f5;padding:9px 0;"><span>Pages</span><strong style="color:#25344f;">{int(book.get('pages', 0)):,}</strong></div>
            <div class="document-meta" style="display:flex;justify-content:space-between;border-bottom:1px solid #edf0f5;padding:9px 0;"><span>Text chunks</span><strong style="color:#25344f;">{int(book.get('chunks', 0)):,}</strong></div>
            <div class="document-meta" style="display:flex;justify-content:space-between;border-bottom:1px solid #edf0f5;padding:9px 0;"><span>File size</span><strong style="color:#25344f;">{format_size(book.get('size', 0))}</strong></div>
            <div class="document-meta" style="display:flex;justify-content:space-between;padding:9px 0;"><span>Messages</span><strong style="color:#25344f;">{len(chat_history)}</strong></div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="feature-card" style="margin-top:12px;min-height:0;"><div class="feature-title">✦ A quick tip</div><div class="feature-copy">Mention a topic, chapter, or concept in your question. You can also ask follow-up questions to explore an explanation further.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Back to all documents", use_container_width=True):
            st.session_state.selected_book = None
            st.rerun()


# ============================================================================
# 15. FOOTER
# ============================================================================

st.markdown('<div class="footer">CourseMate AI · Learn smarter, one document at a time.</div>', unsafe_allow_html=True)
