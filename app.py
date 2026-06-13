from fastapi import FastAPI
from pydantic import BaseModel
from chatbot import chain

app = FastAPI(title="RAG Chatbot API")

class Query(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "RAG Chatbot is running!"}

@app.post("/chat")
def chat(query: Query):
    result = chain.invoke({"question": query.question})
    return {"answer": result["answer"]}