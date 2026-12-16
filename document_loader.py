from pathlib import Path
import pymupdf
from langchain_core.documents import Document


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"


def load_pdf_documents():
    """Load text and metadata from all PDF files."""

    documents = []
    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))
    loaded_files = 0

    print(f"PDF files found: {len(pdf_files)}\n")

    for pdf_path in pdf_files:
        file_documents = []
        failed_pages = 0

        try:
            with pymupdf.open(pdf_path) as pdf:
                total_pages = len(pdf)

                for page_number, page in enumerate(pdf, start=1):
                    try:
                        text = page.get_text("text", sort=True).strip()

                        if not text:
                            continue

                        document = Document(
                            page_content=text,
                            metadata={
                                "source": pdf_path.name,
                                "page": page_number,
                                "type": "pdf"
                            }
                        )

                        file_documents.append(document)

                    except Exception as error:
                        failed_pages += 1
                        print(f"[WARNING] Page {page_number}: {error}")

            documents.extend(file_documents)

            if file_documents and failed_pages == 0:
                loaded_files += 1
                status = "OK"
            else:
                status = "PARTIAL"

            print(f"[{status}] {pdf_path.name}")
            print(f"     Total pages: {total_pages}")
            print(f"     Extracted pages: {len(file_documents)}")
            print(f"     Failed pages: {failed_pages}")

        except Exception as error:
            print(f"[ERROR] {pdf_path.name}: {error}")

    print("\n" + "=" * 50)
    print(f"Successfully loaded files: {loaded_files}/{len(pdf_files)}")
    print(f"Total extracted pages: {len(documents)}")
    print(
        f"Total characters: "
        f"{sum(len(doc.page_content) for doc in documents):,}"
    )

    return documents


if __name__ == "__main__":
    documents = load_pdf_documents()

    if documents:
        print("\nExample extracted text:")
        print("-" * 50)
        print(f"Source: {documents[0].metadata['source']}")
        print(f"Page: {documents[0].metadata['page']}")
        print(documents[0].page_content[:600])