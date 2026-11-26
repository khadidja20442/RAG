# Local RAG - PDF Question Answering System

## Overview

Local RAG is a Retrieval-Augmented Generation (RAG) application that allows users to interact with PDF documents and retrieve relevant information through natural language questions.

The application processes PDF files, creates a searchable vector index using FAISS, and uses Google's Gemini API to generate answers based on the retrieved document content.

The goal of this project is to provide a simple and efficient way to search and understand information contained in PDF documents.

## Features

- **PDF Document Loading:** Upload and process PDF files.
- **Text Extraction:** Extract text from PDF documents.
- **Document Indexing:** Convert document content into vector representations.
- **FAISS Vector Search:** Store and retrieve relevant document chunks using FAISS.
- **Retrieval-Augmented Generation:** Retrieve relevant information before generating an answer.
- **Gemini Integration:** Use Google's Gemini API to generate contextual answers.
- **Question Answering:** Ask questions in natural language and receive answers based on the indexed documents.

## How It Works

The application follows a Retrieval-Augmented Generation workflow:

1. **Document Loading:** The user provides one or more PDF documents.
2. **Text Extraction:** Text is extracted from the uploaded documents.
3. **Text Chunking:** The extracted text is divided into smaller chunks.
4. **Vectorization:** Text chunks are converted into vector embeddings.
5. **Indexing:** The embeddings are stored in a FAISS vector index.
6. **Retrieval:** When a user asks a question, the system searches for the most relevant chunks.
7. **Answer Generation:** The retrieved context is provided to Gemini to generate a relevant answer.

## Technologies Used

- Python
- FAISS
- Google Gemini API
- Retrieval-Augmented Generation (RAG)
- PDF Processing

## Project Structure

```text
rag-project/
│
├── .env.example
├── .gitignore
├── README.md
└── ...
```

The project structure may include additional modules for document processing, indexing, retrieval, and application logic.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/khadidja20442/RAG.git
cd RAG
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate the environment:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file based on the example:

```bash
cp .env.example .env
```

Add your Gemini API key to the `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
```

Never commit your actual API key to GitHub.

## Usage

Run the application using the entry point configured in the project.

Upload your PDF documents, allow the application to process and index them, and then ask questions about their content.

The system retrieves relevant information and generates answers using Gemini.

## Security

- Keep API keys in environment variables.
- Never upload `.env` files containing real credentials.
- Use `.env.example` to document the required configuration variables.
- Do not commit sensitive information to the repository.

## Future Improvements

- Support for additional document formats.
- Improved document retrieval and indexing.
- Better handling of multiple PDF documents.
- Source references in generated answers.
- Enhanced user interface and error handling.

## Author

Developed as a project focused on Retrieval-Augmented Generation, document indexing, and AI-powered question answering.
