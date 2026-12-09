from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
pdf_path = BASE_DIR / "technical_manual.pdf"

document = pymupdf.open(pdf_path)

pages = []

for page_number, page in enumerate(document):
    page_data = {
        "document": pdf_path.name,
        "page": page_number + 1,
        "text": page.get_text()
    }

    pages.append(page_data)

document.close()

print(f"Extracted pages: {len(pages)}")

print("\nFirst page record:")
print(pages[0])