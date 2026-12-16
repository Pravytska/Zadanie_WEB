from pathlib import Path
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from ontology_loader import load_ontology
from document_loader import load_pdf_documents


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "vector_db"

COLLECTION_NAME = "mcdonalds_knowledge"
EMBEDDING_MODEL = "nomic-embed-text:latest"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
BATCH_SIZE = 32


class KnowledgeEmbeddings(Embeddings):
    """Generate embeddings for documents and queries."""

    def __init__(self):
        self.model = OllamaEmbeddings(
            model=EMBEDDING_MODEL
        )

    def embed_documents(self, texts):
        return self.model.embed_documents(
            ["search_document: " + text for text in texts]
        )

    def embed_query(self, text):
        return self.model.embed_query(
            "search_query: " + text
        )


def build_index():
    """Build the McDonald's vector knowledge base."""

    print("Loading PDF documents...")
    pdf_documents = load_pdf_documents()

    print("\nLoading ontology...")
    ontology_records = load_ontology()

    # Convert ontology records into LangChain documents.
    ontology_documents = []

    for record in ontology_records:
        ontology_documents.append(
            Document(
                page_content=record,
                metadata={
                    "source": "mcdonalds.owl",
                    "type": "ontology"
                }
            )
        )

    # Split PDF pages into smaller text chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    pdf_chunks = splitter.split_documents(pdf_documents)

    # Combine PDF chunks and complete ontology records.
    all_documents = pdf_chunks + ontology_documents

    print("\n" + "=" * 50)
    print(f"PDF chunks: {len(pdf_chunks)}")
    print(f"Ontology records: {len(ontology_documents)}")
    print(f"Total knowledge chunks: {len(all_documents)}")
    print("=" * 50)

    if not all_documents:
        raise ValueError("No knowledge documents found.")

    print("\nInitializing embedding model...")

    embeddings = KnowledgeEmbeddings()

    # Verify that the embedding model is available.
    test_vector = embeddings.embed_query("McDonald's")

    print(f"Embedding dimension: {len(test_vector)}")

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )

    # Rebuild the collection to prevent duplicate records.
    vector_db.reset_collection()

    print("\nBuilding vector database...")

    total = len(all_documents)

    for start in range(0, total, BATCH_SIZE):

        batch = all_documents[start:start + BATCH_SIZE]

        vector_db.add_documents(batch)

        processed = min(start + BATCH_SIZE, total)
        progress = processed / total * 100

        print(
            f"Indexed: {processed}/{total} "
            f"({progress:.1f}%)"
        )

    print("\nVector database created successfully.")
    print(f"Database location: {DB_PATH}")
    print(f"Stored records: {len(vector_db.get()['ids'])}")


if __name__ == "__main__":
    build_index()