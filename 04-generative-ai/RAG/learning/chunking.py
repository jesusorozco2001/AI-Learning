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

print(f"Total pages: {len(pages)}")
print(f"Total chunks: {len(chunks)}")

# for i, chunk in enumerate(chunks):
#     print(f"\n--- Chunk {i + 1} ---")
#     print(f"Document: {chunk['document']}")
#     print(f"Page: {chunk['page']}")
#     print(chunk["text"])

for i in range(len(chunks) - 1):
    print(f"\n--- Comparison {i + 1} ---")
    print("Chunk A ending:")
    print(chunks[i]["text"][-350:])

    print("\nChunk B beginning:")
    print(chunks[i + 1]["text"][:350])