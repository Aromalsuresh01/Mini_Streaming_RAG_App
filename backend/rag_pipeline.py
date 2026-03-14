import os
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from backend.utils import clean_text

# Global in-memory FAISS vector store instance. Will be populated upon upload.
global_vector_store = None

# Initialize the embedder globally to avoid reloading on each request
# sentence-transformers/all-MiniLM-L6-v2 is small and fast locally
# We use langchain_huggingface.HuggingFaceEmbeddings as per recent langchain versions
embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def extract_text_from_file(file_path: str) -> str:
    """
    Extracts underlying text from a given file (.pdf or .txt) and cleans it.
    
    Args:
        file_path (str): The absolute or relative path to the file.
        
    Returns:
        str: The extracted and cleaned text content.
    """
    ext = os.path.splitext(file_path)[1].lower()
    raw_text = ""
    
    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
        docs = loader.load()
        raw_text = " ".join([doc.page_content for doc in docs])
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding='utf-8')
        docs = loader.load()
        raw_text = docs[0].page_content
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
        
    return clean_text(raw_text)

def build_faiss_index(file_path: str) -> dict:
    """
    Orchestrates the extraction, chunking, and FAISS indexing of a document.
    Updates the global global_vector_store instance in memory.
    
    Args:
        file_path (str): Path to the saved document.
        
    Returns:
        dict: A dictionary containing 'chunk_count' and 'word_count'.
    """
    global global_vector_store
    
    # 1. Extract text
    text = extract_text_from_file(file_path)
    if not text:
        raise ValueError("Could not extract any text from the document.")
        
    # 2. Chunk text using RecursiveCharacterTextSplitter
    # Aiming for ~500 characters (roughly corresponds to similar tokens depending on text)
    # with 50 characters overlap to preserve context across chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_text(text)
    
    # 3. Embed chunks and populateFAISS index in one step
    # This automatically computes internal embeddings via our preloaded HuggingFace model
    global_vector_store = FAISS.from_texts(chunks, embedder)
    
    # Optional cleanup of the file if not needed anymore, 
    # but PRD doesn't explicitly restrict keeping it.
    
    return {
        "chunk_count": len(chunks),
        "word_count": len(text.split())
    }

def get_vector_store() -> FAISS:
    """
    Returns the populated global vector store.
    
    Returns:
        FAISS: The Langchain FAISS vector store object, or None if not initialized.
    """
    return global_vector_store
