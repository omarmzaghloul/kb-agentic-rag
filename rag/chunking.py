
import re


def chunk_questions_and_answers(text: str) -> list[dict]:

    # Detect page markers and numbered questions.
    pattern = re.compile(
        r"(?m)^--- Page (\d+) ---$|^\s*(\d+)\.\s+(.+)$"
    )

    matches = list(pattern.finditer(text))

    chunks = []
    current_page = 1

    for i, match in enumerate(matches):

        # Update current page.
        if match.group(1):
            current_page = int(match.group(1))
            continue

        question_number = int(match.group(2))
        question = match.group(3).strip()

        # Extract answer until the next question or end of document.
        start = match.end()
        next_question = next(
            (
                m for m in matches[i + 1:]
                if m.group(2) is not None
            ),
            None
        )

        end = next_question.start() if next_question else len(text)

        answer = re.sub(
            r"(?m)^--- Page \d+ ---$",
            "",
            text[start:end]
        ).strip()

        chunk_text = f"{question_number}. {question}\n{answer}"

        chunks.append({
            "text": chunk_text,
            "question_number": question_number,
            "page_number": current_page
        })

    print(f"Generated {len(chunks)} chunks.")

    return chunks


if __name__ == "__main__":

    from parsing import extract_text_from_pdf

    pdf_path = "data/documents/01_biology_cells_and_organelles.pdf"

    extracted_text = extract_text_from_pdf(pdf_path)

    chunks = chunk_questions_and_answers(extracted_text)

    for chunk in chunks:
        print("\n", "=" * 50)
        print(chunk)
