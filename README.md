# Mini Streaming RAG App

A full-stack Retrieval-Augmented Generation (RAG) application that allows you to upload a PDF or text file, ask questions about it, and watch the answer stream token-by-token in the browser in real time. This eliminates the frozen 30-second wait that plagues naive RAG implementations, providing an immediate and interactive user experience.

## Prerequisites
- Python 3.11+
- `pip` package manager

## Setup

1. `git clone <repo-url> && cd streaming-rag`
2. `python -m venv venv && source venv/bin/activate`
3. `pip install -r requirements.txt`
4. `cp .env.example .env  # then add your API key`
5. `uvicorn backend.main:app --reload`

## How to Use

1. Run the server using the `uvicorn` command above.
2. Open your web browser and go to `http://127.0.0.1:8000/`.
3. Drag and drop a `.pdf` or `.txt` file into the upload zone and click **Upload Document**.
4. Once indexing is complete, type a question about the document and click **Ask**.
5. Watch the answer stream in real-time! The status bar will show you what the backend is doing.
## Why is this RAG architecture Fast & Efficient?
This project aims to solve the "frozen UI" problem inherent to naive RAG pipelines by optimizing both the backend architecture and the network layer:

1. **In-Memory Vector Search (FAISS)**
   Instead of relying on an external database over the network (like Pinecone or Postgres pgvector), this app stores the vector index entirely in RAM using Facebook's `FAISS`. Similarity search across the document chunks happens in microseconds. 
2. **Local Embeddings (sentence-transformers)**
   Instead of sending document chunks to an API (like OpenAI's `text-embedding-3-small`) and waiting for it to return embeddings, this app runs `all-MiniLM-L6-v2` entirely locally. It is lightweight, executes on the CPU, and completely eliminates network round-trip time during the crucial document ingestion phase.
3. **Server-Sent Events (SSE) Streaming**
   Traditionally, a user must wait until the LLM writes its *entire* answer before the server sends an HTTP response. In this app, as soon as the LLM yields a single word (token), the backend instantly pipes it down an open SSE connection to the browser JavaScript, painting it onto the screen immediately.
4. **Zero-Overhead Frontend**
   The frontend is built entirely in Vanilla HTML, CSS, and JS. Without the overhead of a large framework virtual DOM, the browser appends chunks of streamed text natively to the DOM with near-zero latency.

## Project Structure Overview

- `backend/`
  - `main.py`: The FastAPI application setting up the server and routing.
  - `rag_pipeline.py`: Handles text parsing from files, text chunking, and local FAISS vector indexing.
  - `streaming.py`: Manages the LLM prompt formulation and streams asynchronous Server-Sent Events (SSE) back to the client.
  - `utils.py`: Helper functions for sanitizing files and text.
- `frontend/`
  - `index.html`: A vanilla HTML/JS/CSS frontend bridging to the FastAPI backend using standard `fetch` and `EventSource` APIs.

## Known Limitations

- **One FAISS index per session**: The vector index is stored in memory and bound to the server process. If you restart the server, you will need to upload your document again.
- **No persistent storage**: Uploaded files and indexes are not saved permanently across restarts.
- **Single-user focused**: State is global to the server instance. Simultaneous uploads from multiple users will overwrite the active index.
