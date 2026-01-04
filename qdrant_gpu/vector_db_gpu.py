import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents")
QDRANT_PATH = os.path.join(BASE_DIR, "qdrant_gpu")
COLLECTION_NAME = "rag_gpu_collection"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# --------------------------------------------------
# GPU EMBEDDINGS (LANGCHAIN WRAPPER ✅)
# --------------------------------------------------

print("🚀 Initializing GPU embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_NAME,
    model_kwargs={"device": "cuda"},
    encode_kwargs={
        "batch_size": 64,
        "normalize_embeddings": True
    }
)

print("✅ GPU embeddings ready")

# --------------------------------------------------
# LOAD & SPLIT DOCUMENTS
# --------------------------------------------------

docs = []
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

print("\n📄 Loading documents...\n")

for filename in os.listdir(DOCUMENTS_DIR):
    if not filename.lower().endswith(".pdf"):
        continue

    print(f"📄 Loading: {filename}")
    loader = PyPDFLoader(os.path.join(DOCUMENTS_DIR, filename))
    pages = loader.load()
    chunks = splitter.split_documents(pages)

    docs.extend(chunks)
    print(f"✅ {filename}: {len(chunks)} chunks\n")

if not docs:
    raise RuntimeError("❌ No documents found")

print(f"\n📦 Total chunks created: {len(docs)}")

# --------------------------------------------------
# QDRANT SETUP
# --------------------------------------------------

print("\n🔨 Creating Qdrant GPU vector store...\n")

client = QdrantClient(path=QDRANT_PATH)

if COLLECTION_NAME in [c.name for c in client.get_collections().collections]:
    client.delete_collection(COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_DIM,
        distance=Distance.COSINE
    )
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings   # ✅ CORRECT TYPE
)

# --------------------------------------------------
# ADD DOCUMENTS
# --------------------------------------------------

vector_store.add_documents(docs)

print("\n✅ GPU Qdrant vector DB created successfully")
print("📊 VECTOR COUNT:", client.count(COLLECTION_NAME).count)
