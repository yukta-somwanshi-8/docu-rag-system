# DocuMind – Intelligent PDF Question Answering System

## Overview

DocuMind is a Python-based Retrieval-Augmented Generation (RAG) system that enables users to retrieve relevant information from PDF documents and generate context-aware responses using Large Language Models (LLMs).

The project combines document processing, semantic embeddings, vector similarity search and generative AI to build a document-based question-answering pipeline.

Instead of relying entirely on an LLM's pre-trained knowledge, the RAG approach retrieves relevant information from an external knowledge source and uses it as context when generating responses.

## How It Works

The project follows a Retrieval-Augmented Generation pipeline consisting of the following stages:

1. **Document Loading:** Extracts content from PDF documents using LangChain's document loaders.
2. **Text Chunking:** Splits extracted content into smaller chunks using Recursive Character Text Splitter.
3. **Embedding Generation:** Converts text chunks into numerical vector representations using the Sentence Transformers model.
4. **Vector Storage:** Stores generated embeddings and associated metadata using FAISS.
5. **Semantic Retrieval:** Searches the vector index to identify document chunks relevant to a user's query.
6. **Response Generation:** Uses retrieved document context with a Groq-hosted LLM to generate relevant responses.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Framework | LangChain |
| Embedding Model | Sentence Transformers |
| Vector Search | FAISS |
| LLM Integration | Groq API |
| Document Processing | PyPDFLoader |
| Numerical Computing | NumPy |
| Environment Management | Python Virtual Environment, dotenv |
| Development Tools | VS Code, Jupyter Notebook |

## Project Structure

```text
DocuMind/
│
├── app.py
│
├── data/
│   └── pdfs/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── embedding.py
│   ├── vectorstore.py
│   └── search.py
│
├── .env
├── .gitignore
└── README.md
```

## Core Components

**1. Data Loader (`data_loader.py`)**
- Loads PDF documents.
- Extracts document content and metadata.
- Prepares documents for further processing.

**2. Embedding Pipeline (`embedding.py`)**
- Splits documents into smaller text chunks.
- Generates semantic embeddings using Sentence Transformers.
- Prepares vector representations for indexing.

**3. Vector Store (`vectorstore.py`)**
- Creates and manages a FAISS vector index.
- Stores document embeddings and metadata.
- Performs similarity-based document retrieval.
- Supports saving and loading the vector index.

**4. Search Pipeline (`search.py`)**
- Handles document retrieval based on user queries.
- Retrieves relevant context from the vector store.
- Integrates retrieved information with a Groq-hosted LLM for response generation.

**5. Application (`app.py`)**
- Coordinates document loading and vector-store initialization.
- Builds and saves the document vector index.

## Installation and Setup

### Prerequisites

- Python
- Git
- Groq API key

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd DocuMind
```

### 2. Install Dependencies

```bash
pip install langchain-community langchain-text-splitters sentence-transformers faiss-cpu numpy langchain-groq python-dotenv pypdf
```

### 3. Configure Environment Variables

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep your API key private. Never commit your `.env` file to GitHub.

### 4. Add PDF Documents

Place your PDF files inside the following directory:

```text
data/pdfs/
```

### 5. Run the Application

Execute the following command from the project root directory:

```bash
python app.py
```

The application loads the PDF documents, processes their content, generates embeddings and builds the FAISS vector index.

## Key Learning Outcomes

- Understanding Retrieval-Augmented Generation architecture.
- Working with document loaders and text-splitting techniques.
- Implementing semantic embeddings using Sentence Transformers.
- Building vector indexes and performing similarity searches with FAISS.
- Integrating Large Language Models through the Groq API.
- Organizing Python applications using modular programming.
- Understanding the interaction between document retrieval and LLM-based response generation.

## Future Improvements

- Add support for additional document formats such as CSV, TXT and DOCX.
- Develop an interactive interface for document uploads and question answering.
- Implement source and page-level citations in generated responses.
- Add conversation history and multi-turn question answering.
- Evaluate retrieval quality and response accuracy.

---

**Project Name:** DocuMind  
**Domain:** Generative AI | Natural Language Processing | Retrieval-Augmented Generation  
**Language:** Python
