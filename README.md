# Domain-Specific RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built using LangChain, FAISS, and OpenAI API.

## Tech Stack
Python | LangChain | FAISS | OpenAI API | FastAPI | Prompt Engineering

## Features
- Document ingestion and chunking
- Vector embeddings using OpenAI
- FAISS vector store for similarity search
- Multi-turn conversation memory
- REST API via FastAPI

## How to Run
1. Clone the repo
2. pip install -r requirements.txt
3. Add OPENAI_API_KEY in .env file
4. python ingest.py
5. python chatbot.py