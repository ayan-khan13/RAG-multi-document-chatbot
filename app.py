# app.py
import base64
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
from nvidia_embeddings import NemotronEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from main import answer_question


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
    st.session_state.processed_uploads.discard((book["name"], book["hash"]))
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
    return answer_question(query, get_vectorstore(book), get_llm())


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



state = st.session_state
library = load_library()


def upload():
    # The upload widget accepts a batch. We copy each file into session state,
    # rotate the widget key to clear its native preview, and render our own
    # independently removable PDF cards below.
    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"main_pdf_uploader_{st.session_state.upload_widget_version}",
        label_visibility="collapsed",
        max_upload_size=100,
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


    if state.upload_duplicate_names:
        st.warning("Already added · " + ", ".join(state.upload_duplicate_names))
    for name in state.upload_size_errors:
        st.error(f"{name} exceeds 100 MB.")
    pending_files = state.pending_uploads
    if pending_files:
        for item in pending_files:
            if st.button(f"Remove {item['name']} · {format_size(item['size'])}", key=item["hash"]):
                pending_files.remove(item)
                st.rerun()
        if st.button(
            f"Add {len(pending_files)} PDF{'s' if len(pending_files) != 1 else ''}",
            type="primary",
            use_container_width=True,
            key="process_main_uploads",
        ):
            progress = st.progress(0, text="Preparing your documents…")
            succeeded_hashes = set()
            errors = []

            for index, item in enumerate(pending_files):
                try:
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



def artwork(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600&display=swap');
:root {--pine:#154f40;--paper:#faf9f3;--edge:#d8ded3;--curve:cubic-bezier(.22,1,.36,1)}
.stApp,[data-testid=stBottom]>div {background:var(--paper);color:#182f29;color-scheme:light}
.stApp :is(p,button,input,textarea,summary,.room,small) {font-family:Manrope,Arial,sans-serif}
header[data-testid=stHeader]{background:transparent;height:0}
.stApp :is(.stMainBlockContainer,[data-testid=stBottomBlockContainer]){
    max-width:1080px;width:100%;margin-inline:auto;padding-inline:40px;box-sizing:border-box
}
.stMainBlockContainer{padding-block:32px 96px}
.stMainBlockContainer:has(.st-key-reader){padding-bottom:24px}
.room{overflow-wrap:anywhere;text-wrap:pretty}
.brand,.row{display:flex;align-items:center;gap:12px}
.brand{font-size:20px;font-weight:600;letter-spacing:-.8px}
[data-testid=stAppDeployButton]{display:none}
.brand small{margin-left:auto;font:500 14px/20px Manrope,Arial;color:#466357;letter-spacing:0}
.hero{display:grid;grid-template-columns:55% 45%;align-items:center;padding:40px 0 24px}
.room h1,.room h2{font:600 60px/60px Manrope,Arial;letter-spacing:-.055em;padding:0;margin:0;max-width:680px;text-wrap:balance}
.room h1{background:linear-gradient(90deg,#000,#666);background-clip:text;color:transparent}
.room h2{font-size:30px;line-height:36px;color:#193a30}
.room p{font-size:18px;line-height:28px;color:#516159;margin:24px 0 0;max-width:440px}
.art{width:100%;transition:transform .5s var(--curve)}
.art:hover{transform:translateY(-4px) rotate(-1deg)}
[data-testid=stFileUploaderDropzone]{padding:32px;background:#ebf1e7;border:1px dashed #749080;border-radius:16px;color:#183a30}
[data-testid=stFileUploaderDropzone]:hover{background:#e0eddd}
.stApp button[kind],.stApp [data-testid=stFileUploaderDropzone] button{border-radius:8px;padding:8px 12px;background:white;border:1px solid var(--edge);color:#203c32;transition:all .3s var(--curve)}
.stApp button[kind=primary],.stApp [data-testid=stFileUploaderDropzone] button{background:var(--pine);color:white;border-color:var(--pine)}
.stApp button[kind]:hover,.stApp [data-testid=stFileUploaderDropzone] button:hover{background:#286953;color:white}
.stApp button:active{transform:scale(.98)}
.stApp :focus-visible:not([data-testid=stChatInput] *){outline:3px solid #ba631b!important;outline-offset:2px}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:32px;margin:40px 0 64px}
.step{font-size:16px;line-height:24px;font-weight:600}
.step span{color:#9d4b25;font-size:14px;margin-right:12px}
.step p,.room .meta{font-size:14px;line-height:20px;margin:8px 0 0}
.quote{padding:48px 32px;background:#143f34;color:#fff8dc;border-radius:16px;text-align:center;font:600 48px/48px Manrope,Arial;letter-spacing:-.05em}
.quote span{transition:opacity .5s var(--curve)}
[data-testid=stChatMessage],details,[data-testid=stVerticalBlockBorderWrapper]{border-radius:16px}
[data-testid=stChatMessage]{padding:24px;background:white;color:#193a30}
[data-testid=stChatMessage]:has([data-testid=stChatMessageAvatarUser]){background:#eaf1e6}
/* Streamlit sets its own foreground inside chat messages, even on our white cards. */
.stApp :is([data-testid=stChatMessageContent],[data-testid=stText],[data-testid=stText] span),
.stApp [data-testid=stMarkdown] [data-testid=stMarkdownContainer] {color:#182f29}
.stApp [data-testid=stMarkdownContainer] :is(h1,h2,h3,h4,h5,h6,table,th,td) {color:#182f29}
.stApp [data-testid=stMarkdownContainer] :is(th,td) {border-color:#bdcbc3}
.stApp [data-testid=stMarkdownContainer] th {background:#eaf1e6}
.stApp [data-testid=stMarkdownContainer] a[href] {color:#075d50;text-decoration:underline}
.stApp [data-testid=stMarkdownContainer] blockquote {opacity:1;color:#41574e}
.stApp [data-testid=stCaptionContainer] {opacity:1}
.stApp :is(details,[data-baseweb=input],[data-testid=stChatInput],textarea,input){background:white;color:#193a30}
.stApp :is(input,textarea)::placeholder {color:#516159;opacity:1}
.stApp :is(small,[data-testid=stCaptionContainer] p){color:#516159}
/* Keep Streamlit's native multiline input and keyboard behavior. */
.stApp [data-testid=stBottomBlockContainer]{
    padding-block:12px max(24px,env(safe-area-inset-bottom))
}
.stApp [data-testid=stChatInput]{background:transparent}
.stApp [data-testid=stChatInput]>div{
    padding:12px 12px 12px 16px;border:1px solid #bccac1;border-radius:24px;
    background:white;box-shadow:0 4px 16px #183d3010;
    transition:border-color .3s var(--curve),box-shadow .3s var(--curve)
}
.stApp [data-testid=stChatInput]>div:focus-within{
    border-color:var(--pine);box-shadow:0 0 0 3px #154f401c,0 4px 16px #183d3010
}
.stApp [data-testid=stChatInput] textarea{
    outline:none;box-shadow:none;caret-color:var(--pine);font-size:16px;line-height:24px
}
.stApp [data-testid=stChatInput] button{
    background:var(--pine);color:white;border:0;border-radius:50%;width:40px;height:40px;
    padding:8px;transition:background-color .3s var(--curve),transform .3s var(--curve)
}
.stApp [data-testid=stChatInput] button:disabled{background:#e6eee8;color:#426050;opacity:1}
.stApp [data-testid=stChatInput] button:enabled:hover{background:#236c55;transform:translateY(-2px)}
.stApp [data-testid=stChatInput] button:focus-visible{outline:2px solid var(--pine);outline-offset:2px}
@media(max-width:720px){
.stApp :is(.stMainBlockContainer,[data-testid=stBottomBlockContainer]){padding-inline:16px}
.stMainBlockContainer{padding-block:48px 80px}
.stApp [data-testid=stChatInput]>div{padding:8px 8px 8px 12px}
.hero{display:block;padding:24px 0 0}
.room h1{font-size:36px;line-height:40px}
.room p{font-size:16px;line-height:24px;margin-top:12px}
.art{height:160px;margin-top:12px}
.steps{grid-template-columns:1fr;gap:24px;margin:24px 0}
.quote{font-size:30px;line-height:36px;padding:32px 8px}
[data-testid=stFileUploaderDropzone]{padding:16px;flex-wrap:wrap;gap:12px}
.brand small{font-size:12px}
}
@media(prefers-reduced-motion:reduce){.stApp *{transition:none!important;animation:none!important}.quote span{opacity:1!important}}
.hero{background:#131209;border-radius:24px;padding:40px 48px;position:relative;overflow:hidden}
.hero h1{background-image:linear-gradient(90deg,#fff,#b7b7b7);font-size:60px;line-height:60px}
.hero p{color:#e3e5d9;font-size:16px;line-height:24px;margin-top:16px;max-width:380px}
.label{font:600 12px/16px Manrope,Arial;letter-spacing:.12em;text-transform:uppercase;color:#96502c}
.hero .label{color:#f8cd80;margin-bottom:24px}
.brand{padding:0 0 12px}
.brand small{background:#e4eddf;color:#244b37;padding:8px 12px;border-radius:24px}
.art{animation:arrive .7s cubic-bezier(.22,1,.36,1)}
@keyframes arrive{from{opacity:0;transform:translateY(24px)}}
[data-testid=stFileUploaderDropzone]{background:white;padding:24px;border:1px dashed #859e89}
[data-testid=stFileUploaderDropzone] button{min-width:144px}
.steps{margin:8px 0 24px;gap:24px}
.step{padding:8px}
.step span{display:inline-block;background:#f6e6ce;border-radius:8px;padding:4px 8px}
.step p{margin-top:12px}
.st-key-sample,.st-key-reader,div[class*="st-key-volume"]{background:white;padding:24px!important;border-radius:16px!important}
.reply{background:#edf3ea;border-radius:12px;padding:24px;line-height:1.6;color:#173d32}
.quote{margin-top:32px}
.stApp [data-testid=stRadio] label{color:#174c38}
.stApp [data-testid=stSelectbox] [data-baseweb=select]>div{color:#173d32;background:white}
.stApp [data-testid=stText]{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:960px){.hero h1{font-size:48px;line-height:48px}}
@media(max-width:720px){
.hero{padding:24px;border-radius:16px}
.hero h1{font-size:36px;line-height:40px}
.hero .label{margin-bottom:12px}
.art{height:132px}
.st-key-sample,.st-key-reader,div[class*="st-key-volume"]{padding:16px!important}
.steps{gap:8px}
}
</style>
<nav class="room brand" aria-label="CourseMate">
<img width="36" alt="" src='""" + artwork(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" aria-hidden="true"><rect width="36" height="36" rx="10" fill="#154f40"/><path d="M7 10l10 4v14L7 24zm22 0-10 4v14l10-4" fill="#fff7db"/><circle cx="18" cy="8" r="3" fill="#ffae62"/></svg>''') + """'>
CourseMate AI <small>Reading room</small></nav>
""")


def welcome():
    # Draw the book edges and page lines as scalable vector paths.
    books = ""
    for x, y, width, cover in [(62, 215, 295, "#164e41"), (90, 172, 276, "#e9844b"),
                                (52, 129, 270, "#8ba998")]:
        books += f'<g transform="translate({x} {y})" stroke="#193e34" stroke-width="2">'
        books += f'<path d="M{width} 0H22a22 22 0 0 0 0 44H{width}Z" fill="{cover}"/>'
        books += f'<path d="M{width+2} 6H65a16 16 0 0 0 0 32H{width+2}q-9-16 0-32Z" fill="#fff8db"/>'
        for i in range(11, 36, 5):
            books += f'<path d="M{65+i%4} {i}H{width-i%7-4}" stroke-width=".7" opacity=".55"/>'
        books += '<path d="M26 1v42m6-42v42" stroke="#ffe4a0"/></g>'
    st.html(f"""
    <section class="room hero"><div><div class="label">Document study</div><h1>Ask your PDF.<br>See the source.</h1>
    <p>Ask about a tricky concept, read the original passages and save the answers worth revisiting.</p></div>
    <img class="art" alt="Books, reading glasses and a sprig of leaves" src='""" + artwork(f'''<svg xmlns="http://www.w3.org/2000/svg" class="art" viewBox="0 0 440 300" role="img" aria-label="Three clothbound books and a sprig of leaves in the afternoon sun">
    <path fill="#f8ce80" d="M34 51h3v32h-3zM19 65h33v3H19zM100 15h2v19h-2zM91 23h20v2H91z"/><circle cx="245" cy="142" r="122" fill="#f6cc77"/>
    <ellipse cx="224" cy="261" rx="203" ry="9" fill="#d9dfce"/>
    <g fill="#205743" stroke="#183e31" stroke-width="2">
    <path d="M333 246Q395 140 389 57" fill="none"/>
    <path d="M388 95Q359 51 410 22Q414 65 388 95M384 130Q331 111 338 65Q381 81 384 130M378 156Q387 108 436 103Q427 143 378 156M363 194Q397 158 432 171Q403 207 363 194"/>
    </g>
    <g transform="rotate(-4 200 250)">{books}
    <path d="M238 151h28v68l-14-12-14 12Z" fill="#c9502b" stroke="#482e21" stroke-width="2"/>
    <g stroke="#213f35" stroke-width="3" fill="#fff8da">
    <circle cx="140" cy="101" r="28"/><circle cx="216" cy="101" r="28"/>
    <path d="M168 99q10-9 20 0m56 0 45-33q16-9 21 4m-198 29 35-39q9-10 19-1" fill="none"/>
    </g></g></svg>''') + """'></section>""")


def section(title, note=""):
    st.html(f'<div class="room"><h2>{esc(title)}</h2><p class="meta">{esc(note)}</p></div>')


def guide():
    st.html("""
    <section class="room steps">
    <div class="step"><span>01</span>Add your PDFs<p>Choose lecture notes, papers or textbooks up to 100 MB each.</p></div>
    <div class="step"><span>02</span>Open a document<p>Pick one PDF and ask a question in your own words.</p></div>
    <div class="step"><span>03</span>Check the source<p>Use the page numbers below an answer to revisit the text.</p></div>
    </section>
    """)
    sample()
    st.html("""
    <div class="room quote">Keep your place.<br>Follow your curiosity.</div>
    <script>
    const quote = document.querySelector('.quote');
    if(quote && !quote.querySelector('span') && !matchMedia('(prefers-reduced-motion: reduce)').matches){
      let i=0;
      const observer=new IntersectionObserver(entries=>{
        for(const entry of entries) if(entry.isIntersecting){
          entry.target.style.opacity=1;
          observer.unobserve(entry.target);
        }
      });
      for(const node of [...quote.childNodes]) if(node.nodeType===3){
        for(const word of node.textContent.split(' ')){
          const span=document.createElement('span');
          span.textContent=word;
          span.style.opacity=.3;
          span.style.transitionDelay=(i++*110)+'ms';
          node.before(span,' ');
          observer.observe(span);
        }
        node.remove();
      }
    }
    </script>""", unsafe_allow_javascript=True)
    section("Common questions")
    for title, body in [
        ("Can I add several PDFs?", "Yes. Choose several files together, then confirm the queue."),
        ("Which file answers my question?", "Only the open PDF is searched. Each file has its own conversation."),
        ("Can I upload scans?", "Scans need a searchable text layer. Run text recognition first."),
        ("What do page numbers mean?", "They identify retrieved PDF pages. Check them against the original before quoting."),
        ("Where does my text go?", "This app uses external services for embeddings and answers. Avoid uploading confidential documents."),
        ("Will my library stay here?", "The library belongs to this session. A refresh can start a new one. Download important chats first."),
    ]:
        with st.expander(title):
            st.write(body)


def sample():
    examples = {
        "What is a stack?": ("A stack stores items in the order they arrive. The last item added is the first one removed.", "A stack follows the last in, first out rule. Push adds an item to the top and pop removes the top item.", 1),
        "Give me an example": ("Think of a pile of plates. Put a blue plate on top of a white one and the blue plate comes off first.", "A pile of plates is a physical stack. Only the top plate can be removed without moving the others.", 2),
        "How is a queue different?": ("A queue serves the oldest item first, like people waiting in line. A stack serves the newest first.", "Queues use first in, first out order. Stacks reverse that order.", 3),
    }
    with st.container(key="sample", border=True):
        st.html('<div class="room label">Interactive example &nbsp; / &nbsp; Data structures.pdf</div>')
        section("Try a question", "Explore a prepared example without uploading a file.")
        question = st.radio("Sample question", list(examples), horizontal=True, label_visibility="collapsed")
        answer, excerpt, page = examples[question]
        st.html(f'<div class="room reply">{answer}</div>')
        with st.expander(f"Read source · Page {page}"):
            st.text(excerpt)


def sources_panel(book, pages, key):
    """Chroma stores zero based page metadata, while the reader uses PDF numbering."""
    with st.expander("Inspect sources"):
        page = st.selectbox("PDF page", pages, key="page"+key)
        if st.button("Show page passages", key="show"+key):
            try:
                result = get_vectorstore(book).get(where={"page": int(page) - 1}, limit=12)
                passages = result.get("documents") or []
            except Exception:
                st.warning("Could not load this page. Try again or check the original PDF.")
                return
            if not passages:
                st.info("No indexed text on this page.")
            else:
                st.caption("Up to 12 indexed passages from this page. Text may overlap or appear out of order.")
                with st.container(height=280):
                    for passage in passages:
                        st.text(passage)


def notebook(history, uid):
    saved = [(history[i-1]["content"], msg) for i, msg in enumerate(history) if msg.get("saved")]
    if saved:
        with st.expander(f"Saved answers · {len(saved)}"):
            notes = []
            for question, msg in saved:
                pages = ", ".join(map(str, msg.get("sources") or []))
                st.text(question)
                st.markdown(msg["content"])
                citation = "PDF pages " + pages if pages else ""
                if citation:
                    st.caption(citation)
                notes.extend([question, msg["content"], citation])
            st.download_button("Download saved answers", "\n\n".join(notes), "study-notes.txt", key="notes"+uid)


def toggle_saved(uid, index):
    message = state.chat_histories[uid][index]
    message["saved"] = not message.get("saved")


def shelf():
    section("Your library", f"{len(library)} documents · {sum(b['pages'] for b in library.values())} pages")
    with st.expander("Add PDFs", expanded=bool(state.pending_uploads)):
        upload()
    search = st.text_input("Search documents", placeholder="Search by filename").strip().casefold()
    matches = [b for b in library.values() if search in b["name"].casefold()]
    if not matches:
        st.info("No matching documents. Try a shorter filename.")
    if len(matches) > 1:
        order = st.selectbox("Sort documents", ["Newest first", "Title", "Most discussed"])
    else:
        order = "Newest first"
    matches.reverse()
    if order == "Title":
        matches.sort(key=lambda b: b["name"].casefold())
    elif order == "Most discussed":
        matches.sort(key=lambda b: -len(state.chat_histories.get(b["id"], [])))
    for book in matches:
        uid = book["id"]
        with st.container(border=True, key="volume"+uid):
            section(book["name"], f'{book["pages"]} pages · {format_size(book["size"])} · '
                    f'{len(state.chat_histories.get(uid, []))} messages')
            left, right = st.columns([3, 1])
            if left.button("Open document", key="open"+uid, type="primary"):
                state.selected_book = uid
                st.rerun()
            if right.button("Remove", key="remove"+uid):
                state.pending_delete_book = uid
            if state.pending_delete_book == uid:
                st.warning("Remove this PDF and its conversation?")
                if st.button("Confirm removal", key="yes"+uid):
                    delete_book(uid, library)
                    st.rerun()
                if st.button("Cancel", key="no"+uid):
                    state.pending_delete_book = None
                    st.rerun()
    with st.expander("Manage library"):
        confirmed = st.checkbox("Remove all documents and conversations")
        if st.button("Delete all", disabled=not confirmed):
            delete_all_books(library)
            st.rerun()


def reading(book):
    uid = book["id"]
    history = state.chat_histories.setdefault(uid, [])
    if st.button("Back to library"):
        state.selected_book = None
        st.rerun()
    with st.container(key="reader", border=True):
        st.html('<div class="room label">Currently reading</div>')
        section(book["name"], f'{book["pages"]} pages · {format_size(book["size"])} · {len(history)//2} questions')
        if len(library) > 1:
            chosen = st.selectbox("Switch document", list(library), index=list(library).index(uid),
                                  format_func=lambda k: library[k]["name"], key="switch"+uid)
            if chosen != uid:
                state.selected_book = chosen
                st.rerun()
    notebook(history, uid)
    if history:
        with st.expander("Conversation tools"):
            transcript = [book["name"]]
            for message in history:
                transcript.append(message["role"].title() + "\n" + message["content"])
                if message.get("sources"):
                    transcript.append("PDF pages " + ", ".join(map(str, message["sources"])))
            st.download_button("Download conversation", "\n\n".join(transcript), "conversation.txt")
            if st.checkbox("I want to clear this chat") and st.button("Clear conversation"):
                history.clear()
                st.rerun()
    else:
        section("Where would you like to start?", "Choose a question or write your own below.")
        for prompt in ["What is the main argument?", "Which terms should I learn first?",
                       "Explain a key idea with an example."]:
            if st.button(prompt):
                state.suggested_query = prompt

    for index, message in enumerate(history):
        with st.chat_message(message["role"], avatar=":material/person:" if message["role"] == "user" else ":material/menu_book:"):
            if message["role"] == "user":
                st.text(message["content"])
            else:
                st.markdown(message["content"])
                if message.get("sources"):
                    st.caption("Retrieved PDF pages · " + ", ".join(map(str, message["sources"])))

                    sources_panel(book, message["sources"], f"{uid}_{index}")
                st.button("Unsave answer" if message.get("saved") else "Save answer",
                          key=f"save{uid}_{index}", on_click=toggle_saved, args=(uid, index))

    query = st.chat_input("Ask a question about this PDF…", key="ask"+uid) or state.suggested_query
    state.suggested_query = None
    if query and query.strip():
        query = query.strip()
        st.text(query)
        status = st.empty()
        status.info("Looking for relevant passages…")
        try:
            answer, sources = get_answer(query, book)
        except Exception:
            status.error("Could not get an answer. Check your provider connection and quota, then try again.")
            return
        history.extend([{"role": "user", "content": query},
                        {"role": "assistant", "content": answer, "sources": sources}])
        st.rerun()


if state.upload_success_message:
    st.success(state.upload_success_message)
    state.upload_success_message = ""
for error in state.upload_processing_errors:
    st.error(error)
state.upload_processing_errors = []

if state.selected_book in library:
    reading(library[state.selected_book])
elif library:
    shelf()
else:
    welcome()
    upload()
    guide()
