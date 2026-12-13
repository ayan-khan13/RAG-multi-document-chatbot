from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from nvidia_embeddings import NemotronEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

data = PyPDFLoader("document loaders/DeepLearning.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = splitter.split_documents(docs)

embedding_model = NemotronEmbeddings()

vectorstore = Chroma.from_documents(
    chunks,
    embedding = embedding_model,
    persist_directory = "chroma-db2"
)