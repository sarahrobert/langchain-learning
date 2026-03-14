# LangChain AI Learning Journey

A complete LangChain implementation covering all 6 phases — from basic chains to LangGraph pipelines and FastAPI deployment.

## 🚀 What's Built

| File | Description |
|------|-------------|
| `learn.py` | Basic chain with runtime input and loop |
| `phase2.py` | Sequential chains + quiz generator |
| `phase2b.py` | JSON structured output |
| `phase2c.py` | Pydantic structured output + audit logging |
| `phase3.py` | Chatbot with in-session memory |
| `phase4.py` | RAG document Q&A with pure Python vectorstore |
| `phase5.py` | Agent with calculator, date, and document search tools |
| `phase6.py` | LangGraph PDF pipeline with conditional branching |
| `api.py` | FastAPI REST API with document ownership and access control |

## 🧠 Concepts Covered

- LangChain chains, prompts, and output parsers
- Pydantic structured output validation
- Conversation memory with ChatMessageHistory
- RAG — document loading, chunking, embeddings, cosine similarity
- Agents with ReAct loop and custom tools
- LangGraph — stateful workflows with conditional branching
- FastAPI REST API with JWT-ready access control
- PDF processing with PyPDFLoader

## 🛠️ Tech Stack

- **LLM:** Claude (Anthropic)
- **Framework:** LangChain + LangGraph
- **Embeddings:** HuggingFace all-MiniLM-L6-v2 (local, free)
- **API:** FastAPI + Uvicorn
- **Language:** Python 3.11+

## ⚙️ Setup
```bash
# Clone the repo
git clone https://github.com/sarahrobert/langchain-learning.git
cd langchain-learning

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install langchain langchain-anthropic langchain-community \
            langchain-text-splitters langchain-huggingface \
            sentence-transformers fastapi uvicorn python-multipart \
            python-dotenv pydantic langgraph pypdf numpy

# Add your API key
echo "ANTHROPIC_API_KEY=your_key_here" > .env
```

## 🔌 Running the API
```bash
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive documentation.

### Upload a PDF
```bash
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@your_document.pdf" \
  -F "owner=yourname"
```

### Ask a question
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is in this document?",
    "doc_id": "your_doc_id",
    "owner": "yourname"
  }'
```

## 📋 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/health` | Server status |
| POST | `/upload` | Upload PDF, get doc_id |
| POST | `/ask` | Ask question about PDF |
| GET | `/my-documents/{owner}` | List your documents |

## 🏗️ Architecture
```
PDF Upload → PyPDFLoader → RecursiveCharacterTextSplitter
          → HuggingFaceEmbeddings → Vectorstore

Question → LangGraph Pipeline:
           classify_node → math or document?
           ↓                    ↓
           calculate_node    search_node
           ↓                    ↓
           answer_node → FastAPI Response
```

## 👩‍💻 About

Built by Sarah Robert — AI Solutions Architect with 12+ years enterprise experience.
Specializing in LangChain, LangGraph, and AI governance in regulated financial environments.

[LinkedIn](https://linkedin.com/in/sarahrobert) | [GitHub](https://github.com/sarahrobert)