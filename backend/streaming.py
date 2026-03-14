import os
import json
import asyncio
from dotenv import load_dotenv

# We import the raw SDKs as specified in PRD for direct streaming
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic

from backend.rag_pipeline import get_vector_store

load_dotenv()

def format_sse(event: str, data: dict) -> str:
    """
    Formats an event and dataset into a Server-Sent Events (SSE) string payload.
    
    Args:
        event (str): The name of the event (e.g., 'status', 'token', 'done', 'error')
        data (dict): A JSON-serializable dictionary to embed in the event.
        
    Returns:
        str: A correctly formatted SSE packet ending with two newlines.
    """
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

async def generate_rag_answer(question: str):
    """
    Async Generator that:
    1. Sends initial SSE status
    2. Retrieves top 5 chunks from the global FAISS index
    3. Formats prompt
    4. Calls LLM via configured SDK with streaming=True
    5. Yields each token as an SSE 'token' event
    6. Yields 'done' event at the end
    7. Optionally returns source chunks inside the 'done' payload for frontend to display
    
    Args:
        question (str): The user's query string.
        
    Yields:
        str: Formatted SSE payload strings.
    """
    vector_store = get_vector_store()
    
    if not vector_store:
        yield format_sse("error", {"message": "No document uploaded yet! Please upload a document first."})
        return
        
    # Send searching status event (so UI shows immediate progress)
    yield format_sse("status", {"message": "Searching document..."})
    
    # Let the UI breathe and show status
    await asyncio.sleep(0.1)
    
    # Retrieve top 5 most relevant chunks
    docs = vector_store.similarity_search(question, k=5)
    
    # Send status event that generation is starting
    yield format_sse("status", {"message": "Found relevant sections, generating answer..."})
    
    context_text = "\n\n".join([f"Source {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
    
    prompt = f"""You are a helpful answering assistant. Use the following excerpts from a document to answer the user's question. 
If the answer is not contained within the text, say "I don't know based on the document."

Document Excerpts:
{context_text}

Question: {question}
Answer:"""

    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model_name = os.getenv("LLM_MODEL", "claude-3-haiku-20240307")
    
    source_chunks = [{"chunk": i+1, "text": doc.page_content} for i, doc in enumerate(docs[:3])] # Provide top 3
    
    try:
        if provider == "openai":
            client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            stream = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                stream=True
            )
            async for chunk in stream:
                token = chunk.choices[0].delta.content if chunk.choices[0].delta.content else ""
                if token:
                    yield format_sse("token", {"text": token})
                    
        elif provider == "anthropic":
            client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            async with client.messages.stream(
                max_tokens=1024,
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for text_str in stream.text_stream:
                    yield format_sse("token", {"text": text_str})
                    
        elif provider == "ollama":
            # Ollama provides an OpenAI compatible API at /v1
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            client = AsyncOpenAI(
                base_url=ollama_url,
                api_key="ollama" # required by SDK but ignored by Ollama
            )
            stream = await client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                stream=True
            )
            async for chunk in stream:
                token = chunk.choices[0].delta.content if chunk.choices[0].delta.content else ""
                if token:
                    yield format_sse("token", {"text": token})
                    
        else:
            yield format_sse("error", {"message": f"Invalid LLM_PROVIDER configured: {provider}"})
            return
            
    except Exception as e:
        yield format_sse("error", {"message": f"LLM Error: {str(e)}"})
        return
        
    # Send DONE event with source chunks attached
    yield format_sse("done", {"sources": source_chunks})
