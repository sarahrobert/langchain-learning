from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langgraph.prebuilt import create_react_agent
import numpy as np
from datetime import datetime

load_dotenv()

llm = ChatAnthropic(model="claude-opus-4-5")

# ═══════════════════════════════
# TOOLS
# ═══════════════════════════════

# 👇 Tool 1: Calculator
@tool
def calculator(expression: str) -> str:
    """Calculate a math expression. Input should be a valid math expression like '2 + 2' or '1000 * 0.23'."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

# 👇 Tool 2: Current date
@tool
def get_current_date(dummy: str = "") -> str:
    """Get today's current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 👇 Tool 3: Document search
# First build the vectorstore from Phase 4
sample_text = """
LangChain is an open source framework for building applications powered by large language models.
It provides tools for chaining together different components like prompts, models, and output parsers.

RAG stands for Retrieval Augmented Generation. It allows language models to answer questions
about documents they were not trained on. RAG works by splitting documents into chunks,
converting them to vectors, and retrieving relevant chunks based on the user's question.

Vectors are numerical representations of text. Similar texts produce similar vectors.
The process of converting text to vectors is called embedding. Embedding models are
trained on large amounts of text to learn meaningful numerical representations.

FAISS is a library developed by Facebook for efficient similarity search.
It is widely used in production RAG systems for fast vector retrieval.
"""

# Build vectorstore
print("Loading document...")
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents([Document(page_content=sample_text)])
texts = [doc.page_content for doc in docs]
vectors = embeddings_model.embed_documents(texts)
vectorstore = list(zip(texts, vectors))

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

@tool
def search_document(query: str) -> str:
    """Search the document for information related to the query. Use this for questions about LangChain, RAG, vectors, or embeddings."""
    query_vector = embeddings_model.embed_query(query)
    scored = [(cosine_similarity(query_vector, vec), text) for text, vec in vectorstore]
    scored.sort(reverse=True)
    top_chunks = [text for score, text in scored[:2]]
    return "\n\n".join(top_chunks)

# ═══════════════════════════════
# AGENT
# ═══════════════════════════════

tools = [calculator, get_current_date, search_document]

# create_react_agent handles the Thought → Action → Result loop
agent = create_react_agent(llm, tools=tools)

print("=== LangChain Agent ===")
print("I can calculate, search documents, and tell you the date.")

while True:
    print("You (type your question, press Enter twice to submit):")
    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)

    user_input = " ".join(lines)

    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    result = agent.invoke({
        "messages": [("human", user_input)]
    })

    print(f"\nClaude: {result['messages'][-1].content}\n")
    print("-" * 40 + "\n")