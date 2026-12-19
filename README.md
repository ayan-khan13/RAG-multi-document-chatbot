# RAG-multi-document-chatbot

# 📚 CourseMate AI

A Retrieval-Augmented Generation (RAG) app that lets you chat with your course PDFs. Upload a textbook or notes, and ask questions. Answers are generated **only from the document content**, so the model doesn't make things up.

**Live demo:** [https://rag-multi-document-chatbot-uydygvxobabnmz4wdqeder.streamlit.app/]

# 📚 CourseMate AI – Multi-Document RAG Chatbot

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Hugging Face](https://img.shields.io/badge/HuggingFace-Embeddings-yellow)
![Groq](https://img.shields.io/badge/Groq-LLM-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorDatabase-purple)

An AI-powered study assistant built using Retrieval-Augmented Generation (RAG) that allows users to upload multiple PDF documents, ask questions, and receive context-aware answers grounded in their uploaded content.

CourseMate AI combines semantic search, vector embeddings, and large language models to create an interactive learning experience.

---

## 🚀 Features

- 📄 Multiple PDF document uploads
- 💬 Dedicated conversations for individual documents
- 🔍 Semantic search and intelligent document retrieval
- 🧠 Context-aware AI-generated responses
- 📑 Source page references
- 📊 Real-time document indexing progress
- 🗂️ Interactive document library
- 🔄 Duplicate document detection
- 🗑️ Individual and bulk document deletion
- 🔐 Session-based document isolation
- ⚡ Local Hugging Face embeddings
- 🎨 Interactive Streamlit interface

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| Streamlit | Frontend and user interface |
| LangChain | RAG pipeline orchestration |
| Hugging Face | Local embedding generation |
| Sentence Transformers | Semantic text representation |
| Groq | LLM inference |
| ChromaDB | Vector storage and retrieval |
| PyPDF | PDF text extraction |
| Python Dotenv | Environment variable management |

---

## 🧠 System Architecture

```mermaid
flowchart TD
    A[Upload PDF Documents] --> B[PDF Text Extraction]
    B --> C[Recursive Text Splitting]
    C --> D[Hugging Face Embeddings]
    D --> E[(ChromaDB Vector Store)]

    F[User Question] --> G[Query Embedding]
    G --> H[MMR Retriever]
    E --> H

    H --> I[Relevant Document Chunks]
    I --> J[Prompt Engineering]
    F --> J

    J --> K[Groq LLM]
    K --> L[AI Generated Answer]
    I --> M[Source Page References]

    L --> N[Streamlit Chat Interface]
    M --> N
```

---

## ⚙️ How It Works

### 1. Document Upload

Users upload one or multiple PDF documents through the Streamlit interface.

The application validates file sizes and detects duplicate documents using SHA-256 file hashes.

### 2. Text Extraction

PyPDFLoader extracts textual content from uploaded PDF documents while preserving page metadata.

### 3. Text Chunking

Documents are divided into smaller overlapping chunks using RecursiveCharacterTextSplitter.

| Parameter | Value |
|-----------|-------|
| Chunk Size | 700 characters |
| Chunk Overlap | 100 characters |

Overlapping chunks help preserve contextual information across text boundaries.

### 4. Embedding Generation

Each text chunk is converted into a numerical vector using a pretrained Hugging Face embedding model.

**Embedding Model**

```text
sentence-transformers/all-MiniLM-L6-v2
```

| Parameter | Value |
|-----------|-------|
| Embedding Dimensions | 384 |
| Device | CPU |
| Batch Size | 16 |
| Normalized Embeddings | True |
| Embedding API Key | Not required |

The embedding model runs locally on the machine hosting the application.

### 5. Vector Storage

Generated embeddings are stored in ChromaDB, with separate collections for individual documents.

### 6. Document Retrieval

The application uses Maximum Marginal Relevance (MMR) to retrieve relevant and diverse document chunks.

| Parameter | Value |
|-----------|-------|
| Search Type | MMR |
| k | 4 |
| fetch_k | 10 |
| lambda_mult | 0.5 |

### 7. Answer Generation

Retrieved document chunks and the user's question are passed to the Groq-hosted language model.

**Language Model**

```text
openai/gpt-oss-120b
```

The model is instructed to answer using the retrieved document context.

The application also displays retrieved source page numbers to help users verify answers.

---

## 📁 Project Structure

```text
RAG-multi-document-chatbot/
│
├── app.py
├── main.py
├── create_database.py
├── nvidia_embeddings.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env                     # Local configuration
│
└── user_sessions/           # Generated session data
```

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit application |
| `main.py` | Command-line RAG chatbot |
| `create_database.py` | Standalone vector database creation |
| `nvidia_embeddings.py` | Local Hugging Face embedding implementation |
| `requirements.txt` | Project dependencies |
| `.env` | Local API key configuration |
| `user_sessions/` | Session-specific document data |

> The original embedding module filename is retained for backward compatibility. The updated implementation uses Hugging Face Sentence Transformers.

---

## 💻 Installation and Setup

### Prerequisites

- Python 3.11 recommended
- Git
- Groq API key
- Internet connection for the initial model download and Groq inference

### Step 1 – Clone the Repository

```bash
git clone https://github.com/ayan-khan13/RAG-multi-document-chatbot.git
```

```bash
cd RAG-multi-document-chatbot
```

### Step 2 – Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3 – Activate the Virtual Environment

**Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```cmd
venv\Scripts\activate.bat
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Step 4 – Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5 – Configure Environment Variables

Create a `.env` file in the project's root directory.

```env
GROQ_API_KEY=your_groq_api_key_here
```

Generate your API key from the [Groq Console](https://console.groq.com/keys).

No NVIDIA or Hugging Face API key is required for local embedding generation.

### Step 6 – Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser.

```text
http://localhost:8501
```

The embedding model will automatically download during its first use.

---

## 📖 Usage

1. Launch the Streamlit application.
2. Upload one or multiple PDF documents.
3. Click the Process button.
4. Wait for document indexing to complete.
5. Select a document from your library.
6. Ask questions related to the selected document.
7. Review AI-generated answers and source page references.
8. Switch between documents to continue studying.

Each document maintains its own conversation within the current session.

---

## 💬 Example Questions

### Machine Learning

- What is the difference between supervised and unsupervised learning?
- Explain overfitting and underfitting.
- What is the bias-variance trade-off?

### Deep Learning

- Explain the architecture of an artificial neural network.
- How does backpropagation work?
- What is the purpose of an activation function?

### Recurrent Neural Networks

- Explain the architecture of a GRU.
- What is the difference between GRU and LSTM?
- How does the update gate work?

Answers depend on the information available in the selected PDF.

---

## ☁️ Deployment on Streamlit Community Cloud

### 1. Push the Project to GitHub

Ensure all required Python files and `requirements.txt` are included in the repository.

### 2. Open Streamlit Community Cloud

Visit [Streamlit Community Cloud](https://share.streamlit.io/).

### 3. Create a New Application

Select the GitHub repository and configure the following settings.

| Setting | Value |
|---------|-------|
| Repository | ayan-khan13/RAG-multi-document-chatbot |
| Branch | main |
| Main File | app.py |

### 4. Configure Streamlit Secrets

Add the following entry in the application's Secrets settings.

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

### 5. Deploy

Click Deploy and wait for dependency installation and application startup.

The first document upload may take additional time while the embedding model downloads.

---

## 🔐 Security and Privacy

- API keys are managed through environment variables.
- Document libraries are separated by browser session.
- Embeddings are generated locally on the application host.
- User questions and retrieved document passages are sent to Groq for answer generation.
- Sensitive credentials should never be committed to GitHub.
- Session data may remain on the host after a browser session ends.

### Recommended `.gitignore`

```gitignore
.env
venv/
.venv/
__pycache__/
*.pyc
.streamlit/secrets.toml
user_sessions/
chroma-db2/
chroma-db-hf/
.vscode/
```

---

## ⚠️ Current Limitations

- Image-only or scanned PDFs require OCR preprocessing.
- Large documents may require additional processing time and memory.
- Answer quality depends on document content and retrieval accuracy.
- Internet access is required for Groq inference.
- Document conversations are limited to the selected PDF.
- Generated answers may contain inaccuracies.

---

## 🔮 Future Improvements

- [ ] Cross-document question answering
- [ ] OCR support for scanned PDFs
- [ ] DOCX and TXT file support
- [ ] Document summarization
- [ ] AI-generated quizzes and flashcards
- [ ] Persistent chat history
- [ ] User authentication
- [ ] Multilingual document support
- [ ] Voice-based question answering
- [ ] Hybrid search using BM25 and vector retrieval
- [ ] Retrieval reranking
- [ ] RAG evaluation using RAGAS

---

## 🎯 Key Concepts Implemented

- Retrieval-Augmented Generation (RAG)
- Natural Language Processing (NLP)
- Large Language Models (LLMs)
- Vector Embeddings
- Semantic Similarity Search
- Maximum Marginal Relevance (MMR)
- Vector Databases
- Prompt Engineering
- Document Chunking
- Metadata-Based Source Tracking
- Session State Management
- Model Caching

---

## 📚 Resources

- [LangChain Documentation](https://docs.langchain.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Groq Documentation](https://console.groq.com/docs)
- [Hugging Face](https://huggingface.co/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)

---

## 👨‍💻 Author

**Ayan Khan**

GitHub — [@ayan-khan13](https://github.com/ayan-khan13)

---

⭐ If you found this project useful, consider giving it a star on GitHub.

## Author
**Mohammad Ayan Khan**, B.Tech CSE
[GitHub](https://github.com/ayan-khan13) · [LinkedIn](https://www.linkedin.com/in/ayan-khan-45439043b/)
