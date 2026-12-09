from pathlib import Path
from document_loader import load_pdf
from chunking import split_documents
from embeddings import create_embeddings
from vector_store import vector_storage, load_vector_store, reset_vector_store
from retrieval import retrieve_documents, filter_results
from generation import generate_answer
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / "APIs" / ".env")

def index_documents():
    BASE_DIR = Path(__file__).resolve().parent.parent
    pdf_path = BASE_DIR / "documents" / "WHR25.pdf"

    # Step 1: Load PDF
    pages = load_pdf(pdf_path)

    # Step 2: Split documents
    chunks = split_documents(pages)

    # Step 3: Create embeddings
    embeddings = create_embeddings(chunks)

    # Reset existing vector store before adding new data
    reset_vector_store()

    # Step 4: Store in vector database
    collection = vector_storage(chunks, embeddings)


def query_documents():
    collection = load_vector_store()

    # Step 5: Retrieve relevant documents
    while True:
        query = input(f"Introduce your query (or 'quit' or 'exit' to exit): ")

        if query.lower() == 'quit' or query.lower() == 'exit':
            print("Exiting the program.")
            break

        results_raw = retrieve_documents(query, collection, n_results=15)
        results = filter_results(results_raw, threshold=0.95)

        # Display retrieved information
        for i in range(len(results["documents"][0])):
            if not results["documents"][0]:
                print("Insufficient information in the documents")
                continue

            # print(f"\n--- Result {i + 1} ---")
            # print("Text:", results["documents"][0][i])
            # print("Metadata:", results["metadatas"][0][i])
            # print("Distance:", results["distances"][0][i])

        # # Step 6: Generate answer
        answer = generate_answer(query, results)

        # print("\nGenerated answer:")
        print(answer)

if __name__ == "__main__":
    print("Select an operation:")
    print("1. Index documents")
    print("2. Query documents")

    choice = input("Enter your choice: ")

    if choice == "1":
        index_documents()
    elif choice == "2":
        query_documents()
    else:
        print("Invalid choice. Please try again.")