from pathlib import Path
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
pdf_path = BASE_DIR / "technical_manual.pdf"

# Extract text page by page
document = pymupdf.open(pdf_path)

pages = []

for page_number, page in enumerate(document):
    pages.append({
        "document": pdf_path.name,
        "page": page_number + 1,
        "text": page.get_text()
    })

document.close()

# Configure text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=300,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)

# Split each page independently
chunks = []

for page in pages:
    page_chunks = text_splitter.split_text(page["text"])

    for chunk in page_chunks:
        chunks.append({
            "document": page["document"],
            "page": page["page"],
            "text": chunk
        })

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Load API key
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / "APIs" / ".env")

client = OpenAI()

# Extract text from chunks
chunk_texts = [chunk["text"] for chunk in chunks]

# Generate embeddings
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=chunk_texts
)

embeddings = [item.embedding for item in response.data]

print(f"Total chunks: {len(chunks)}")
print(f"Total embeddings: {len(embeddings)}")
print(f"Dimensions: {len(embeddings[0])}")

import chromadb

# Create persistent Chroma database
chroma_path = BASE_DIR / "chroma_db"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))

collection = chroma_client.get_or_create_collection(
    name="wt2500_manual"
)

# Store chunks, embeddings and metadata
collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunk_texts,
    embeddings=embeddings,
    metadatas=[
        {
            "document": chunk["document"],
            "page": chunk["page"]
        }
        for chunk in chunks
    ]
)

print(f"Documents stored: {collection.count()}")

# Search for relevant information
query = "What is the generator high-temperature alarm threshold?"

query_response = client.embeddings.create(
    model="text-embedding-3-small",
    input=query
)

query_embedding = query_response.data[0].embedding

# Recuperar los fragmentos encontrados
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# # Display retrieved information
# for i in range(len(results["documents"][0])):
#     print(f"\n--- Result {i + 1} ---")
#     print("Text:", results["documents"][0][i])
#     print("Metadata:", results["metadatas"][0][i])
#     print("Distance:", results["distances"][0][i])

# Construir el contexto para el LLM
context_parts = []

for i, text in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][i]

    context_parts.append(
        f"""
Documento: {metadata['document']}
Página: {metadata['page']}

Contenido:
{text}
"""
    )

context = "\n---\n".join(context_parts)

# print("\nCONTEXTO RECUPERADO:")
# print(context)

# Generar una respuesta basada en los documentos
question = "What is the maximum permitted bearing temperature?"

response = client.responses.create(
    model="gpt-5.5",
    instructions="""
    You are a technical assistant specialized in wind turbine maintenance.

    Answer the user's question using only the information
    provided in the context.

    If the context does not contain the answer, explicitly
    state that the available documentation does not provide it.

    Do not invent information.
    Include the document name and page number as references.
    """,
    input=f"""
    CONTEXT:
    {context}

    QUESTION:
    {question}
    """
)

print("\nLLM RESPONSE:")
print(response.output_text)