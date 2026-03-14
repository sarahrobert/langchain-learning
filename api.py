from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langgraph.graph import StateGraph, END
from typing import TypedDict
import numpy as np
import uuid
import os
import shutil

load_dotenv()

# ═══════════════════════════════
# APP
# ═══════════════════════════════

app = FastAPI(
    title="LangChain PDF Q&A API",
    description="Upload a PDF, get a doc_id, ask questions about it",
    version="2.0.0"
)

# ═══════════════════════════════
# REQUEST & RESPONSE MODELS
# ═══════════════════════════════

class AskRequest(BaseModel):
    question: str
    doc_id:   str
    owner:    str

class AskResponse(BaseModel):
    question:      str
    answer:        str
    question_type: str
    doc_id:        str

class UploadResponse(BaseModel):
    doc_id:   str
    filename: str
    owner:    str
    message:  str

# ═══════════════════════════════
# STORAGE
# ═══════════════════════════════

document_store = {}   # stores vectors + ownership per doc_id

UPLOAD_DIR = "uploaded_pdfs"
os.makedirs(UPLOAD_DIR, exist_ok=True)   # create folder if not exists

# ═══════════════════════════════
# LANGCHAIN SETUP
# ═══════════════════════════════

llm    = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search_docs(vectorstore, query):
    query_vector = embeddings_model.embed_query(query)
    scored = [(cosine_similarity(query_vector, vec), text)
              for text, vec in vectorstore]
    scored.sort(reverse=True)
    return "\n\n".join([text for score, text in scored[:3]])

# ═══════════════════════════════
# LANGGRAPH STATE
# ═══════════════════════════════

class PipelineState(TypedDict):
    question:      str
    question_type: str
    search_result: str
    calculation:   str
    answer:        str
    vectorstore:   list

# ═══════════════════════════════
# NODES
# ═══════════════════════════════

def classify_node(state: PipelineState) -> PipelineState:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify as 'math' or 'document'. Return only one word."),
        ("human", "{question}")
    ])
    chain = prompt | llm | parser
    question_type = chain.invoke({"question": state["question"]}).strip().lower()
    if "math" not in question_type and "document" not in question_type:
        question_type = "document"
    return {"question_type": question_type}

def search_node(state: PipelineState) -> PipelineState:
    result = search_docs(state["vectorstore"], state["question"])
    return {"search_result": result}

def calculate_node(state: PipelineState) -> PipelineState:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Calculate the math expression. Return only the numerical answer."),
        ("human", "{question}")
    ])
    chain = prompt | llm | parser
    result = chain.invoke({"question": state["question"]})
    return {"calculation": result}

def answer_node(state: PipelineState) -> PipelineState:
    if state["question_type"] == "document":
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Answer using ONLY the context. If not found say 'I cannot find that in the document.'"),
            ("human", "Question: {question}\n\nContext: {context}")
        ])
        chain = prompt | llm | parser
        answer = chain.invoke({
            "question": state["question"],
            "context":  state["search_result"]
        })
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Format this calculation into a clear answer."),
            ("human", "Question: {question}\n\nResult: {result}")
        ])
        chain = prompt | llm | parser
        answer = chain.invoke({
            "question": state["question"],
            "result":   state["calculation"]
        })
    return {"answer": answer}

def decide_path(state: PipelineState) -> str:
    return "calculate" if state["question_type"] == "math" else "search"

# ═══════════════════════════════
# BUILD GRAPH
# ═══════════════════════════════

graph = StateGraph(PipelineState)
graph.add_node("classify",  classify_node)
graph.add_node("search",    search_node)
graph.add_node("calculate", calculate_node)
graph.add_node("answer",    answer_node)
graph.set_entry_point("classify")
graph.add_conditional_edges("classify", decide_path,
    {"search": "search", "calculate": "calculate"})
graph.add_edge("search",    "answer")
graph.add_edge("calculate", "answer")
graph.add_edge("answer",    END)
pipeline = graph.compile()

# ═══════════════════════════════
# ENDPOINTS
# ═══════════════════════════════

@app.get("/")
def root():
    return {"message": "LangChain PDF Q&A API v2.0 is running!"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file:  UploadFile = File(...),
    owner: str        = Form(...)
):
    try:
        # Validate PDF
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files allowed")

        # Generate unique ID
        doc_id    = str(uuid.uuid4())[:8]
        file_path = f"{UPLOAD_DIR}/{doc_id}_{file.filename}"

        # Save file to disk
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Process into vectors
        loader      = PyPDFLoader(file_path)
        pages       = loader.load()
        chunks      = splitter.split_documents(pages)
        texts       = [chunk.page_content for chunk in chunks]
        vectors     = embeddings_model.embed_documents(texts)
        vectorstore = list(zip(texts, vectors))

        # Store with ownership
        document_store[doc_id] = {
            "vectorstore": vectorstore,
            "owner":       owner,
            "filename":    file.filename,
            "file_path":   file_path
        }

        print(f"Uploaded: {file.filename} -> doc_id: {doc_id} (owner: {owner})")

        return UploadResponse(
            doc_id   = doc_id,
            filename = file.filename,
            owner    = owner,
            message  = f"PDF uploaded! Use doc_id '{doc_id}' to ask questions."
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    try:
        # Check doc_id exists
        if request.doc_id not in document_store:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{request.doc_id}' not found. Upload a PDF first."
            )

        # Check ownership
        doc = document_store[request.doc_id]
        if doc["owner"] != request.owner:
            raise HTTPException(
                status_code=403,
                detail="Access denied. This document belongs to a different user."
            )

        # Run pipeline
        result = pipeline.invoke({
            "question":      request.question,
            "question_type": "",
            "search_result": "",
            "calculation":   "",
            "answer":        "",
            "vectorstore":   doc["vectorstore"]
        })

        return AskResponse(
            question      = request.question,
            answer        = result["answer"],
            question_type = result["question_type"],
            doc_id        = request.doc_id
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/my-documents/{owner}")
def my_documents(owner: str):
    docs = [
        {"doc_id": doc_id, "filename": info["filename"]}
        for doc_id, info in document_store.items()
        if info["owner"] == owner
    ]
    return {"owner": owner, "documents": docs}