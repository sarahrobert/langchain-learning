from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langgraph.graph import StateGraph, END
from typing import TypedDict
import numpy as np

load_dotenv()

llm = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()

# ═══════════════════════════════
# STATE
# ═══════════════════════════════

class PipelineState(TypedDict):
    question:       str
    question_type:  str
    search_result:  str
    calculation:    str
    answer:         str

# ═══════════════════════════════
# PDF LOADING
# ═══════════════════════════════

PDF_PATH = input("Enter PDF file path: ")

print("\nLoading PDF...")
loader = PyPDFLoader(PDF_PATH)
pages  = loader.load()
print(f"✅ Loaded {len(pages)} pages")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = splitter.split_documents(pages)
print(f"✅ Split into {len(docs)} chunks")

# ═══════════════════════════════
# VECTORSTORE
# ═══════════════════════════════

print("Building vectorstore...")
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
texts   = [doc.page_content for doc in docs]
vectors = embeddings_model.embed_documents(texts)
vectorstore = list(zip(texts, vectors))
print(f"✅ Vectorstore ready with {len(vectorstore)} vectors\n")

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search_docs(query):
    query_vector = embeddings_model.embed_query(query)
    scored = [(cosine_similarity(query_vector, vec), text) for text, vec in vectorstore]
    scored.sort(reverse=True)
    return "\n\n".join([text for score, text in scored[:3]])

# ═══════════════════════════════
# NODES
# ═══════════════════════════════

def classify_node(state: PipelineState) -> PipelineState:
    print("→ Classifying question...")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify the question as either 'math' or 'document'. Return only one word: math or document."),
        ("human", "{question}")
    ])
    chain = prompt | llm | parser
    question_type = chain.invoke({"question": state["question"]}).strip().lower()

    # 👇 Fix 1 — default to document if unclear
    if "math" not in question_type and "document" not in question_type:
        question_type = "document"

    print(f"→ Type: {question_type}")
    return {"question_type": question_type}

def search_node(state: PipelineState) -> PipelineState:
    print("→ Searching PDF...")
    result = search_docs(state["question"])
    return {"search_result": result}

def calculate_node(state: PipelineState) -> PipelineState:
    print("→ Calculating...")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract and calculate the math expression. Return only the final numerical answer."),
        ("human", "{question}")
    ])
    chain = prompt | llm | parser
    result = chain.invoke({"question": state["question"]})
    return {"calculation": result}

def answer_node(state: PipelineState) -> PipelineState:
    print("→ Formatting answer...")
    if state["question_type"] == "document":
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant.
             Answer the question using ONLY the context provided.
             If the answer is not in the context say 'I cannot find that in the document.'"""),
            ("human", "Question: {question}\n\nContext: {context}")
        ])
        chain = prompt | llm | parser
        answer = chain.invoke({
            "question": state["question"],
            "context":  state["search_result"]
        })
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Format this calculation result into a clear answer."),
            ("human", "Question: {question}\n\nCalculation result: {result}")
        ])
        chain = prompt | llm | parser
        answer = chain.invoke({
            "question": state["question"],
            "result":   state["calculation"]
        })
    return {"answer": answer}

# ═══════════════════════════════
# CONDITIONAL EDGE
# ═══════════════════════════════

def decide_path(state: PipelineState) -> str:
    if state["question_type"] == "math":
        return "calculate"
    else:
        return "search"

# ═══════════════════════════════
# BUILD GRAPH
# ═══════════════════════════════

graph = StateGraph(PipelineState)

graph.add_node("classify",  classify_node)
graph.add_node("search",    search_node)
graph.add_node("calculate", calculate_node)
graph.add_node("answer",    answer_node)

graph.set_entry_point("classify")

graph.add_conditional_edges(
    "classify",
    decide_path,
    {
        "search":    "search",
        "calculate": "calculate"
    }
)

graph.add_edge("search",    "answer")
graph.add_edge("calculate", "answer")
graph.add_edge("answer",    END)

pipeline = graph.compile()

# ═══════════════════════════════
# MAIN
# ═══════════════════════════════

print("=== LangGraph PDF Q&A ===")
print("Type 'quit' to exit.\n")

while True:
    question = input("You: ")

    if question.lower() == "quit":
        print("Goodbye!")
        break

    if not question.strip():
        print("Please type a question!\n")
        continue

    # 👇 Fix 2 — initialize all state fields
    result = pipeline.invoke({
        "question":      question,
        "question_type": "",
        "search_result": "",
        "calculation":   "",
        "answer":        ""
    })

    print(f"\nClaude: {result['answer']}\n")
    print("-" * 40 + "\n")