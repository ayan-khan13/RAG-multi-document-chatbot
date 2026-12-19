from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from nvidia_embeddings import NemotronEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

print("Loading PDF...")

loader = PyPDFLoader("document loaders/DeepLearning.pdf")
docs = loader.load()

print(f"Loaded {len(docs)} pages")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)

chunks = splitter.split_documents(docs)

chunks = [
    chunk for chunk in chunks
    if chunk.page_content.strip()
]

if not chunks:
    raise ValueError("No readable text found in the PDF.")

print(f"Created {len(chunks)} chunks")

print("Loading Hugging Face embedding model...")

embedding_model = NemotronEmbeddings()

print("Generating embeddings...")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma-db-hf",
    ids=[f"deeplearning-{i}" for i in range(len(chunks))]
)

print("Vector database created successfully!")
