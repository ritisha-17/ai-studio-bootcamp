import pymupdf
import json
from pathlib import Path


PDF_DIR = Path("data")


def parse_pdf(pdf_path):
    doc = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(doc, start=1):

        text = page.get_text("text")

        # Extract tables
        tables = page.find_tables()

        for table in tables.tables:

            table_data = table.extract()

            table_text = "\n".join(
                " | ".join(str(cell or "") for cell in row)
                for row in table_data
            )

            text += "\n" + table_text

        pages.append({
            "source": pdf_path.name,
            "page": page_number,
            "text": text
        })

    doc.close()

    return pages


def parse_all_pdfs():

    documents = []

    for pdf_path in PDF_DIR.glob("*.pdf"):

        print(f"Parsing {pdf_path.name}")

        documents.extend(parse_pdf(pdf_path))

    return documents


if __name__ == "__main__":

    docs = parse_all_pdfs()

    with open("parsed.json", "w", encoding="utf-8") as f:

        json.dump(
            docs,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nSuccessfully parsed {len(docs)} pages!")

    print("Output saved to parsed.json")