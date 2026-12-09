import chromadb
from pathlib import Path

def vector_storage(chunks, embeddings):

    # Validate input
    if not chunks:
        raise ValueError("No chunks provided")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have the same length")

    # Define database path
    BASE_DIR = Path(__file__).resolve().parents[1]
    DB_PATH = BASE_DIR / "chroma_db"

    # Create a Chroma client
    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Create a collection
    collection = client.get_or_create_collection(
        name="vector_store"
    )

    # Add documents and embeddings to the collection
    collection.upsert(
        ids = [
        f"{chunk['document']}_chunk_{i}"
        for i, chunk in enumerate(chunks)
        ],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings,
        metadatas=[
            {"document": chunk["document"], "page": chunk["page"]}
            for chunk in chunks
        ]
    )

    return collection

def load_vector_store():
    # Define database path
    BASE_DIR = Path(__file__).resolve().parents[1]
    DB_PATH = BASE_DIR / "chroma_db"

    # Create a Chroma client
    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Load the collection
    collection = client.get_collection(name="vector_store")

    return collection

def reset_vector_store():
    # Define database path
    BASE_DIR = Path(__file__).resolve().parents[1]
    DB_PATH = BASE_DIR / "chroma_db"

    # Create a Chroma client
    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Delete the existing collection
    client.delete_collection(name="vector_store")

    # Create a new empty collection
    collection = client.create_collection(name="vector_store")

    return collection
