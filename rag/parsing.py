from pathlib import Path
import pymupdf  


def extract_text_from_pdf(pdf_path: str) -> str:
    pdf_path = Path(pdf_path)

    extracted_pages = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()

            if page_text:
                extracted_pages.append(
                    f"--- Page {page_number} ---\n{page_text}"
                )

    return "\n\n".join(extracted_pages)


if __name__ == "__main__":
    text = extract_text_from_pdf(
        "data/documents/01_biology_cells_and_organelles.pdf"
    )

    print(text)
