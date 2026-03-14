from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
import os
import uvicorn
from dotenv import load_dotenv

from backend.utils import save_upload
from backend.rag_pipeline import build_faiss_index
from backend.streaming import generate_rag_answer

# Load environment variables
load_dotenv()

app = FastAPI(title="Mini Streaming RAG App")

# Apply permissive CORS since this is for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def serve_frontend():
    """
    Serves the single-page frontend.
    Returns:
        FileResponse: The raw index.html file.
    """
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    if not os.path.exists(frontend_path):
        raise HTTPException(status_code=404, detail="index.html not found.")
    return FileResponse(frontend_path)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts a PDF or TXT file upload, chunks its text, embeddings it, 
    and updates the global in-memory FAISS vector store.
    
    Args:
        file: A fastapi UploadFile object.
    
    Returns:
        dict: Summary of indexing comprising chunk and word counts.
    """
    try:
        # Save file to disk securely
        file_path = save_upload(file)
        
        # Build vector index
        results = build_faiss_index(file_path)
        
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")

@app.get("/ask")
async def ask_question(q: str):
    """
    Streams an answer token-by-token continuously pushing standard Server-Sent Events (SSE).
    Retrieves similarity chunks from the vector store internally.
    
    Args:
        q (str): The user query.
        
    Returns:
        StreamingResponse: FastAPI SSE streaming response type spanning an async generator.
    """
    if not q:
        raise HTTPException(status_code=400, detail="Query string 'q' cannot be empty.")
    
    # generate_rag_answer is a python async generator yielding fully-formatted SSE string packages
    return StreamingResponse(generate_rag_answer(q), media_type="text/event-stream")

if __name__ == "__main__":
    # If run as: python backend/main.py
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
