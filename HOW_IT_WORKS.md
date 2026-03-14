# How It Works: A Beginner's Guide to RAG

This document explains exactly how this Mini Streaming RAG App functions, written in plain English.

## What is RAG? (Retrieval-Augmented Generation)
Large Language Models (LLMs) like ChatGPT or Claude only know the information they were trained on up to a certain date. They **don't know your private documents**.
Normally, if you ask an LLM about your company handbook, it will hallucinate or refuse to answer. 

**RAG** solves this problem by taking your document, searching it for relevant paragraphs, and literally pasting those paragraphs into the prompt alongside your question. It says: *"Use this exact text to answer the user's question."* This grounds the AI in your real data.

## 1. What is Chunking?
You can't usually paste a 500-page PDF directly into a prompt—LLMs have a **context window** limit. We need to split the document into smaller pieces called **chunks** (usually ~500 words each).

However, if you split a sentence directly in half, you lose its meaning. To solve this, we use an **overlap**. Chunk 2 overlaps the last 50 words of Chunk 1, ensuring the continuity of context is never broken at the boundaries.

## 2. What are Embeddings?
Once we have chunked the text, we need a way to mathematically search it. 
Think of **embeddings** as converting a paragraph into a point (coordinates) in a giant 3D space. 
Sentences that mean similar things will land geometrically close together in that space. For example, "Puppy" and "Dog" will have embeddings that are right next to each other, even though they share no identical letters. In this project, `sentence-transformers` creates these mathematical coordinates.

## 3. What is FAISS?
**FAISS** (Facebook AI Similarity Search) is a library that builds an index of those points in space. 
When you ask a question, we convert your question into its own point in space. Then, FAISS performs a "nearest-neighbor search". It looks at the 3D space and quickly finds the top 5 chunks closest to your question's coordinates.

## 4. What are Server-Sent Events (SSE)?
Most web requests wait until the server has the *entire* completed answer before sending it back. Because LLMs take a long time to generate a full answer, this looks like a frozen, broken screen to the user.

**Server-Sent Events (SSE)** open a one-way pipe from the server to the browser. As the LLM thinks of a single word (`token`), the backend instantly pipes it down the open SSE connection. The browser JavaScript catches it and paints it on the screen immediately. That's why you see typing instantly instead of a 10-second pause!

## 5. The Full Journey of a Query

Here's exactly what happens when you click "Ask" in your browser:
1. **Browser** opens an SSE connection to FastAPI (`GET /ask`).
2. **FastAPI** instantly sends a status event: `"Searching document..."` to the browser so the user knows something is happening.
3. **Backend** passes your question to the FAISS index to do the nearest-neighbor search. 
4. **FAISS** fetches the top 5 most relevant "chunks" of text.
5. **Backend** sends another status event to the browser: `"Found relevant sections, generating answer..."`. (This is why the status bar is so crucial—it guarantees the UI never stalls).
6. **Backend** constructs a prompt combining your question and the 5 text chunks, and sends it to the **LLM API** (OpenAI or Anthropic) with streaming enabled.
7. As the LLM yields text back to the backend word-by-word, the backend forwards it over the **SSE** pipe to the browser as a `token` event.
8. **Browser JavaScript** receives the tokens and appends them to the answer box continuously.
9. When finished, the Backend sends a `done` event, which contains the raw source chunks for the browser to display below the answer.

---

## Glossary

- **RAG**: Retrieval-Augmented Generation. Supplying an AI model with specific documents before it answers.
- **Embedding**: Converting text into a mathematical vector (point in space) that captures its semantic meaning.
- **Vector Store**: A specialized database (like FAISS) built to store embeddings and rapidly calculate distances between them.
- **Chunk**: A smaller, bite-sized segment of your original large document.
- **SSE**: Server-Sent Events. An older but extremely efficient HTTP standard for streaming continuous data from a server down to a client.
- **Token**: A sub-word unit of text. LLMs process text in tokens, not whole words. "Unbelievable" might be split into [Un] [believ] [able].
- **Context Window**: The maximum amount of text an LLM can hold in its "working memory" per query.
