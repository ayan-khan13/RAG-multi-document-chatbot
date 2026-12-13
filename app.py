
import os
import json
import uuid
import hashlib
import tempfile
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from nvidia_embeddings import NemotronEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


# =====================================================
# CONFIGURATION
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="CourseMate AI",
    page_icon="📚",
    layout="wide"
)

MAX_FILE_SIZE = 100 * 1024 * 1024

# Generate a unique ID for each browser session
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

# Create separate storage for each session
SESSION_DIRECTORY = os.path.join(
    "user_sessions",
    st.session_state.session_id
)

DB_DIRECTORY = os.path.join(
    SESSION_DIRECTORY,
    "chroma_library"
)

LIBRARY_FILE = os.path.join(
    SESSION_DIRECTORY,
    "book_library.json"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: 750;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #999999;
        margin-bottom: 25px;
    }

    .book-card {
        padding: 12px;
        border: 1px solid rgba(128,128,128,0.3);
        border-radius: 10px;
        margin-bottom: 8px;
    }

    .stChatMessage {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

if "selected_book" not in st.session_state:
    st.session_state.selected_book = None

if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}

if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()


# =====================================================
# MODEL INITIALIZATION
# =====================================================

@st.cache_resource
def get_embedding_model():

    return NemotronEmbeddings()


@st.cache_resource
def get_llm():

    return ChatGroq(
        model="openai/gpt-oss-120b"
    )


# =====================================================
# LIBRARY MANAGEMENT
# =====================================================

def load_library():

    os.makedirs(DB_DIRECTORY, exist_ok=True)

    if not os.path.exists(LIBRARY_FILE):
        return {}

    try:
        with open(LIBRARY_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        st.error("Could not read the book library.")
        return {}


def save_library(library):

    with open(LIBRARY_FILE, "w", encoding="utf-8") as file:
        json.dump(library, file, indent=4)


# =====================================================
# PROMPT TEMPLATE
# =====================================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are CourseMate AI, a helpful AI learning assistant.

        Answer the user's question using ONLY the provided context.

        Instructions:
        1. Give accurate and relevant answers.
        2. Explain difficult concepts in simple language.
        3. Use examples when helpful.
        4. Do not make up information.
        5. Do not use external knowledge.
        6. If the answer is not available in the context,
        say exactly:
        "I could not find the answer in the document."
        """
    ),
    (
        "human",
        """
        Context:
        {context}

        Question:
        {question}
        """
    )
])


# =====================================================
# PDF PROCESSING
# =====================================================

def process_pdf(uploaded_file):

    # Generate unique book ID
    book_id = uuid.uuid4().hex

    collection_name = f"book_{book_id}"

    # Save PDF temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:

        # Load PDF
        loader = PyPDFLoader(temp_path)

        documents = loader.load()

        if not documents:
            raise ValueError("No readable content found in PDF.")

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No text chunks could be extracted.")

        # Generate embeddings
        embedding_model = get_embedding_model()

        # Create separate persistent collection
        Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            collection_name=collection_name,
            persist_directory=DB_DIRECTORY
        )

        return {
            "id": book_id,
            "name": uploaded_file.name,
            "collection": collection_name,
            "pages": len(documents),
            "chunks": len(chunks),
            "size": uploaded_file.size,
            "hash": hashlib.sha256(
                uploaded_file.getvalue()
            ).hexdigest()
        }

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# =====================================================
# OPEN A BOOK'S VECTOR DATABASE
# =====================================================

def get_vectorstore(book):

    return Chroma(
        collection_name=book["collection"],
        persist_directory=DB_DIRECTORY,
        embedding_function=get_embedding_model()
    )


# =====================================================
# DELETE INDIVIDUAL BOOK
# =====================================================

def delete_book(book_id, library):

    book = library.get(book_id)

    if book:

        vectorstore = get_vectorstore(book)

        vectorstore.delete_collection()

        del library[book_id]

        save_library(library)

        # Remove its chat history
        st.session_state.chat_histories.pop(book_id, None)

        # Reset selection if deleted book was active
        if st.session_state.selected_book == book_id:
            st.session_state.selected_book = None

        return True

    return False


# =====================================================
# DELETE ENTIRE LIBRARY
# =====================================================

def delete_all_books(library):

    for book_id in list(library.keys()):
        delete_book(book_id, library)


# =====================================================
# RAG RETRIEVAL
# =====================================================

def get_answer(query, book):

    vectorstore = get_vectorstore(book)

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    docs = retriever.invoke(query)

    if not docs:
        return (
            "I could not find the answer in the document.",
            []
        )

    context = "\n\n".join([
        f"Page {doc.metadata.get('page', 0) + 1}:\n"
        f"{doc.page_content}"
        for doc in docs
    ])

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    response = get_llm().invoke(final_prompt)

    # Collect source pages
    source_pages = sorted(set(
        doc.metadata.get("page", 0) + 1
        for doc in docs
    ))

    return response.content, source_pages


# =====================================================
# LOAD LIBRARY
# =====================================================

library = load_library()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("📚 CourseMate AI")

    st.caption("Your personal AI learning assistant")

    st.divider()

    # ---------------------------------
    # UPLOAD PDF
    # ---------------------------------

    st.subheader("Upload Books")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Maximum size: 100 MB per PDF"
    )

    if uploaded_files:

        for uploaded_file in uploaded_files:

            if uploaded_file.size > MAX_FILE_SIZE:

                st.error(
                    f"{uploaded_file.name} exceeds 100 MB."
                )
                continue

            file_hash = hashlib.sha256(
                uploaded_file.getvalue()
            ).hexdigest()

            already_exists = any(
                book.get("hash") == file_hash
                for book in library.values()
            )

            if already_exists:

                st.info(
                    f"{uploaded_file.name} is already in your library."
                )
                continue

            upload_key = (
                uploaded_file.name,
                file_hash
            )

            if upload_key in st.session_state.processed_uploads:
                continue

            if st.button(
                f"Add {uploaded_file.name}",
                key=f"upload_{file_hash}",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):

                        book = process_pdf(uploaded_file)

                        library[book["id"]] = book

                        save_library(library)

                        st.session_state.processed_uploads.add(
                            upload_key
                        )

                    st.success(
                        f"{uploaded_file.name} added successfully!"
                    )

                    st.rerun()

                except Exception as e:

                    st.error(f"Processing failed: {str(e)}")

    st.divider()

    # ---------------------------------
    # BOOK LIBRARY
    # ---------------------------------

    st.subheader(f"My Library ({len(library)})")

    if library:

        book_ids = list(library.keys())

        for book_id in book_ids:

            book = library[book_id]

            with st.container(border=True):

                st.markdown(f"📘 **{book['name']}**")

                st.caption(
                    f"{book['pages']} pages | "
                    f"{book['chunks']} chunks"
                )

                col1, col2 = st.columns(2)

                with col1:

                    if st.button(
                        "Select",
                        key=f"select_{book_id}",
                        use_container_width=True
                    ):

                        st.session_state.selected_book = book_id

                        st.rerun()

                with col2:

                    if st.button(
                        "Delete",
                        key=f"delete_{book_id}",
                        use_container_width=True
                    ):

                        try:

                            delete_book(book_id, library)

                            save_library(library)

                            st.success("Book deleted!")

                            st.rerun()

                        except Exception as e:

                            st.error(f"Deletion failed: {str(e)}")

        st.divider()

        # Delete entire library
        if st.button(
            "🗑️ Delete All Books",
            use_container_width=True
        ):

            st.session_state.confirm_delete_all = True

        if st.session_state.get("confirm_delete_all", False):

            st.warning(
                "Are you sure you want to delete every book?"
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button("Yes, Delete All", key="confirm_yes"):

                    try:

                        delete_all_books(library)

                        save_library(library)

                        st.session_state.confirm_delete_all = False

                        st.success("Library cleared!")

                        st.rerun()

                    except Exception as e:

                        st.error(f"Deletion failed: {str(e)}")

            with col2:

                if st.button("Cancel", key="confirm_no"):

                    st.session_state.confirm_delete_all = False

                    st.rerun()

    else:

        st.info("Your library is empty. Upload a PDF to begin.")

    st.divider()

    # ---------------------------------
    # CHAT CONTROLS
    # ---------------------------------

    if st.session_state.selected_book:

        if st.button(
            "Clear Current Chat",
            use_container_width=True
        ):

            st.session_state.chat_histories[
                st.session_state.selected_book
            ] = []

            st.rerun()


# =====================================================
# MAIN INTERFACE
# =====================================================

st.markdown(
    '<div class="main-title">📚 CourseMate AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Learn smarter. Ask questions. Understand your documents.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# HOME SCREEN
# =====================================================

if not library:

    st.markdown("## Welcome to CourseMate AI 👋")

    st.write(
        "Upload your study materials, textbooks, research papers "
        "or notes and start interacting with them using AI."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            "📄 **Upload PDFs**\n\n"
            "Upload multiple PDF documents up to 100 MB each."
        )

    with col2:
        st.info(
            "🧠 **AI-powered RAG**\n\n"
            "Documents are processed and stored in ChromaDB."
        )

    with col3:
        st.info(
            "💬 **Ask Questions**\n\n"
            "Get answers based on your selected document."
        )


# =====================================================
# BOOK SELECTION
# =====================================================

elif st.session_state.selected_book not in library:

    st.session_state.selected_book = None

    st.markdown("## Select a book to get started 📖")

    st.write(
        "Your library contains multiple books. "
        "Select a book from the sidebar to start chatting."
    )


# =====================================================
# CHAT INTERFACE
# =====================================================

else:

    book_id = st.session_state.selected_book

    book = library[book_id]

    st.markdown(f"## 📖 {book['name']}")

    st.caption(
        f"{book['pages']} pages | "
        f"{book['chunks']} chunks | "
        "Chatting with this book only"
    )

    st.divider()

    # Get book-specific history
    if book_id not in st.session_state.chat_histories:

        st.session_state.chat_histories[book_id] = []

    chat_history = st.session_state.chat_histories[book_id]

    # Display chat history
    for message in chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                st.caption(
                    "📑 Source pages: "
                    + ", ".join(map(str, message["sources"]))
                )

    # User input
    query = st.chat_input(
        f"Ask something about {book['name']}..."
    )

    if query:

        # Display user question
        with st.chat_message("user"):

            st.markdown(query)

        chat_history.append({
            "role": "user",
            "content": query
        })

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("CourseMate AI is thinking..."):

                try:

                    answer, sources = get_answer(query, book)

                    st.markdown(answer)

                    if sources:

                        st.caption(
                            "📑 Source pages: "
                            + ", ".join(map(str, sources))
                        )

                    chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Error generating answer: {str(e)}")

                    chat_history.pop()

        st.rerun()
