from pathlib import Path
import pymupdf

def load_pdf(pdf_path):

    # Convert input to Path object
    pdf_path = Path(pdf_path)

    # Check if the PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []

    # Open PDF and extract text page by page
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document):
            pages.append({
                "document": pdf_path.name,
                "page": page_number + 1,
                "text": page.get_text()
            })
    return pages

def load_pdfs(directory):

    # Convert input to Path object
    directory = Path(directory)

    # Check if the directory exists
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {directory}")

    pdf_files = directory.glob("*.pdf")
    all_pages = []

    for pdf_file in pdf_files:
        pages = load_pdf(pdf_file)
        all_pages.extend(pages)

    return all_pages
