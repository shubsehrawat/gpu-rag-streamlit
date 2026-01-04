import os
import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QDRANT_PATH = os.path.join(BASE_DIR, "qdrant_gpu")
COLLECTION_NAME = "rag_gpu_collection"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------
# STREAMLIT PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Wizard World Chatbot 🚀",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 Wizarding World Queries ")
st.caption("SentenceTransformers (GPU) • Qdrant • OpenAI")

# --------------------------------------------------
# WARMUP (RUNS ON APP START)
# --------------------------------------------------

@st.cache_resource
def warmup():
    st.write("🔧 Initializing GPU embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cuda"},
        encode_kwargs={
            "batch_size": 64,
            "normalize_embeddings": True
        }
    )

    st.write("📦 Loading Qdrant vector store...")
    client = QdrantClient(path=QDRANT_PATH)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )

    st.write("🤖 Initializing LLM...")
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    return embeddings, vector_store, llm


with st.spinner("🚀 Warming up the GPU RAG engine..."):
    embeddings, vector_store, llm = warmup()

st.success("✅ System ready. Ask your question below.")

# --------------------------------------------------
# QUERY UI
# --------------------------------------------------

query = st.text_input(
    "Ask a question from the document",
    placeholder="Who is Harry Potter's godfather?"
)

if query:
    with st.spinner("🔍 Searching knowledge base..."):
        docs = vector_store.similarity_search(query, k=2)

    if not docs:
        st.warning("No relevant context found.")
    else:
        context = "\n\n".join(d.page_content for d in docs)

        prompt = f"""
Answer the question using ONLY the context below.
Be concise.

Context:
{context}

Question:
{query}
"""

        with st.spinner("🤖 Generating answer..."):
            response = llm.invoke(prompt)

        st.subheader("🤖 Answer")
        st.write(response.content)

        with st.expander("📚 Source Chunks"):
            for i, d in enumerate(docs, 1):
                src = os.path.basename(d.metadata.get("source", "Unknown"))
                page = d.metadata.get("page", "?")
                st.markdown(f"**{i}. {src} — page {page}**")
