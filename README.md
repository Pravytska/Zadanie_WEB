# McDonald's Knowledge Assistant

## Project description

This project implements a local Retrieval-Augmented
Generation (RAG) system based on a McDonald's OWL
ontology and 15 PDF documents.

The assistant combines semantic vector search with
exact ontology entity search and generates responses
with references to retrieved knowledge sources.

## Technologies

- Python 3.10.13
- RDFLib
- PyMuPDF
- LangChain
- ChromaDB
- Ollama
- Qwen 2.5 7B
- Nomic Embed Text
- Gradio

## Knowledge base

- PDF documents: 15
- Extracted PDF pages: 457
- RDF triples: 296
- Ontology classes: 39
- Object properties: 12
- Data properties: 10
- Individuals: 14
- Ontology records: 75
- PDF chunks: 2618
- Total indexed records: 2693
- Embedding dimension: 768

## Project structure

```text
McDonalds_RAG/
├── documents/
├── ontology/
│   └── mcdonalds.owl
├── vector_db/
├── ontology_loader.py
├── document_loader.py
├── build_index.py
├── rag.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Install Python 3.10 and Ollama.

Create and activate a virtual environment on macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

Start Ollama and download the required models:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

## Build the knowledge base

If the vector database is missing or needs to be
updated, run:

```bash
python build_index.py
```

This command rebuilds the vector database.

## Run the application

```bash
python app.py
```

Open the application in your browser:

http://127.0.0.1:7860

Alternatively, run the terminal version:

```bash
python rag.py
```

## Example questions

- What types of employees are defined in the ontology?
- What is the parent class of BeverageMachine?
- What are the three steps of the Crew Trainer
  training method?
- What are the main goals of the Global Happy Meal
  program?

## Limitations

The accuracy of generated answers depends on the
retrieved context and language model.

Some documents contain historical information or
information specific to individual countries.

Questions explicitly containing the word "ontology"
are processed using ontology records only.

The application was tested on macOS with Python
3.10.13.

This application is intended for academic purposes
and does not replace official McDonald's procedures.