from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np

load_dotenv()

llm = ChatAnthropic(model="claude-opus-4-5")
parser = StrOutputParser()

# 👇 Step 1: Load document
def load_document(text):
    return [Document(page_content=text)]

# 👇 Step 2: Split into chunks
def split_document(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(docs)

# 👇 Step 3: Embed chunks — pure Python, no database needed
def create_vectorstore(chunks, embeddings):
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)
    return list(zip(texts, vectors))   # [(text, vector), ...]

# 👇 Step 4: Find most similar chunks using cosine similarity
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(vectorstore, query_vector, k=3):
    scored = []
    for text, vector in vectorstore:
        score = cosine_similarity(query_vector, vector)
        scored.append((score, text))
    scored.sort(reverse=True)          # highest similarity first
    return [text for score, text in scored[:k]]

# 👇 Step 5: RAG prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant.
     Answer the question using ONLY the context provided below.
     If the answer is not in the context, say 'I cannot find that in the document.'

     Context: {context}"""),
    ("human", "{question}")
])

chain = prompt | llm | parser

# 👇 Step 6: Ask a question
def ask(vectorstore, embeddings, question):
    # embed the question
    query_vector = embeddings.embed_query(question)

    # find most relevant chunks
    relevant_chunks = retrieve(vectorstore, query_vector, k=3)

    # combine into context
    context = "\n\n".join(relevant_chunks)

    # send to Claude
    return chain.invoke({
        "context": context,
        "question": question
    })

# ═══════════════════════════════
# MAIN
# ═══════════════════════════════

sample_text = """
LangChain is an open source framework for building applications powered by large language models.
It provides tools for chaining together different components like prompts, models, and output parsers.

RAG stands for Retrieval Augmented Generation. It allows language models to answer questions
about documents they were not trained on. RAG works by splitting documents into chunks,
converting them to vectors, and retrieving relevant chunks based on the user's question.

Vectors are numerical representations of text. Similar texts produce similar vectors.
The process of converting text to vectors is called embedding. Embedding models are
trained on large amounts of text to learn meaningful numerical representations.

Chroma is an open source vector database that is easy to install and use.
It stores vectors and can quickly find the most similar vectors to a query vector.
LangChain integrates with Chroma to provide vector storage for RAG applications.

FAISS is a library developed by Facebook for efficient similarity search.
It is widely used in production RAG systems for fast vector retrieval.
"""

print("=== RAG Document Q&A ===\n")
print("Loading and processing document...")

# Load embedding model once
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Run steps 1-3
docs        = load_document(sample_text)
chunks      = split_document(docs)
vectorstore = create_vectorstore(chunks, embeddings)

print(f"Document split into {len(chunks)} chunks")
print(f"Vectorstore created with {len(vectorstore)} vectors")
print("\nReady! Ask me anything about the document.")
print("Type 'quit' to exit.\n")

while True:
    question = input("You: ")

    if question.lower() == "quit":
        print("Goodbye!")
        break

    answer = ask(vectorstore, embeddings, question)
    print(f"\nClaude: {answer}\n")
    print("-" * 40 + "\n")