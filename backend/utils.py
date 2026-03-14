import os
import shutil
import re
from fastapi import UploadFile

def save_upload(file: UploadFile) -> str:
    """
    Saves an uploaded file to the 'uploads' directory securely.
    
    Args:
        file: A FastAPI UploadFile object containing the uploaded user document.
        
    Returns:
        str: The absolute or relative path to the saved file on the underlying filesystem.
    """
    upload_dir = "uploads"
    os.makedirs(upload_dir, exist_ok=True)
    
    # Simple sanitization of the filename to avoid simple directory traversal
    safe_filename = os.path.basename(file.filename)
    file_path = os.path.join(upload_dir, safe_filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    return file_path

def clean_text(text: str) -> str:
    """
    Cleans raw extracted text by removing excessive whitespace and non-printable characters.
    
    Args:
        text (str): The raw text extracted from a parsed PDF or TXT file.
        
    Returns:
        str: Cleaned and normalized string suitable for chunking and embedding.
    """
    # Replace multiple spaces, tabs, or newlines with a single space
    cleaned = re.sub(r'\s+', ' ', text)
    # Strip leading/trailing whitespace
    return cleaned.strip()
