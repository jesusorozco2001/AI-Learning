# PDF Processing and Retrieval-Augmented Generation (RAG)

## Overview

This repository documents the development of a Retrieval-Augmented Generation (RAG) system, from the implementation of its fundamental components to a complete document-based question-answering application.

The work is divided into two stages:

1. **Learning exercises:** individual implementations of PDF text extraction, text chunking, and embedding generation.
2. **Final project:** a modular RAG application that processes multiple PDF documents, retrieves relevant information using semantic search and Maximal Marginal Relevance (MMR), and generates answers grounded in the retrieved content.

The main objective is to explore how Large Language Models (LLMs) can be combined with external technical documentation to build an assistant capable of answering questions using source-based information.

## 1. Learning Exercises

The `learning/` directory contains the initial exercises developed to understand the fundamental stages of document processing.

| File | Description |
|---|---|
| `pdf_extractor.py` | Extracts text from a PDF document. |
| `chunking.py` | Splits extracted text into smaller, manageable chunks. |
| `chunk_embeddings.py` | Generates vector embeddings from text chunks. |
| `technical_manual.pdf` | Synthetic technical document used as input for the exercises. |

These exercises provide the foundation for understanding the document-processing pipeline later implemented in the final project.

## 2. Final RAG Project

The `project/` directory contains the complete application.

The system allows users to index multiple PDF documents and query their contents through an interactive command-line interface.

### Main Features

- **Multiple PDF ingestion:** loads and processes several PDF documents.
- **Text extraction:** extracts text and associated metadata, including document names and page numbers.
- **Text chunking:** divides documents into smaller overlapping text segments.
- **Embedding generation:** converts text chunks into numerical vector representations using OpenAI embeddings.
- **Vector storage:** stores embeddings and metadata in a persistent ChromaDB collection.
- **Semantic retrieval:** retrieves relevant document chunks based on the meaning of a query.
- **MMR retrieval:** balances relevance and diversity when selecting retrieved documents.
- **Context-grounded generation:** uses the retrieved information to generate answers through an OpenAI language model.
- **Source references:** includes document names and page numbers to support generated answers.
- **Abstention:** avoids generating unsupported answers when the retrieved context is insufficient.

### Architecture

The application follows this processing pipeline:

```text
PDF Documents
      |
      v
Document Loading and Text Extraction
      |
      v
Text Chunking
      |
      v
Embedding Generation
      |
      v
ChromaDB Vector Storage
      |
      v
User Query
      |
      v
Query Embedding
      |
      v
Semantic Retrieval + MMR
      |
      v
Retrieved Context
      |
      v
LLM Answer Generation
      |
      v
Answer with Source References
```

### Project Structure

```text
RAG/
│
├── README.md
│
├── learning/
│   ├── technical_manual.pdf
│   ├── pdf_extractor.py
│   ├── chunking.py
│   └── chunk_embeddings.py
│
└── project/
    ├── documents/
    │   └── (PDF documents supplied by the user)
    │
    └── src/
        ├── chunking.py
        ├── document_loader.py
        ├── embeddings.py
        ├── generation.py
        ├── main.py
        ├── main_unique_pdf.py
        ├── retrieval.py
        └── vector_store.py
```

The two main execution scripts are:

- `main.py`: supports indexing and querying multiple PDF documents.
- `main_unique_pdf.py`: provides an alternative implementation for working with a single PDF document.

The ChromaDB database is generated locally when documents are indexed and is not included in the repository.

## 3. Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenAI API | Embedding generation and LLM-based answer generation |
| `text-embedding-3-small` | Text embedding model |
| `gpt-5.5` | Answer generation model |
| ChromaDB | Persistent vector database |
| NumPy | Vector operations and cosine similarity |
| PyMuPDF | PDF text extraction |
| LangChain Text Splitters | Recursive text chunking |
| python-dotenv | Environment variable management |

## 4. Installation and Configuration

### Requirements

- Python 3.10 or later.
- An OpenAI API key.
- The dependencies listed below.

Install the required packages:

```bash
pip install openai chromadb pymupdf langchain-text-splitters python-dotenv numpy
```

### API Configuration

The application uses an OpenAI API key stored in an environment file.

Create or configure the `.env` file at the path expected by `main.py`:

```text
04-generative-ai/APIs/.env
```

Add the following variable:

```env
OPENAI_API_KEY=your_api_key_here
```

Never upload API keys or other credentials to GitHub.

## 5. Usage

### Learning Exercises

Navigate to the learning directory:

```bash
cd 04-generative-ai/RAG/learning
```

The individual scripts can be executed independently:

```bash
python pdf_extractor.py
python chunking.py
python chunk_embeddings.py
```

The synthetic `technical_manual.pdf` document is provided as the input for these exercises.

### Final RAG Application

Before running the application:

1. Place the PDF documents you want to process inside `project/documents/`.
2. Make sure the OpenAI API key is configured.
3. Install the required dependencies.

Navigate to the RAG directory:

```bash