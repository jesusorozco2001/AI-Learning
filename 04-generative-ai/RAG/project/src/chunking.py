from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(pages):

    # Configure text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for page in pages:
        if (55 <= page["page"] <= 57 or page["page"] >= 254) and page["document"] == "technical_manual.pdf":
            continue

        page_chunks = text_splitter.split_text(page["text"])

        for chunk in page_chunks:
            chunks.append({
                "document": page["document"],
                "page": page["page"],
                "text": chunk
            })

    return chunks

