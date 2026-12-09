from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path

def create_embeddings(chunks):

    # Return empty list if there are no chunks
    if not chunks:
        return []
    
    # Load API key
    BASE_DIR = Path(__file__).resolve().parents[3]
    load_dotenv(BASE_DIR / "APIs" / ".env")

    client = OpenAI()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = []

    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        # Generate embeddings
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=batch
            )

        embeddings_extraction = [item.embedding for item in response.data]
        embeddings.extend(embeddings_extraction)

    return embeddings

