 
"""
main.py

FastAPI application exposing:
- POST /detect : classify raw text as SAFE or MALICIOUS
- POST /ask    : full RAG pipeline - question -> retrieve top_k chunks -> detect each
"""

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from services.injection_detector import predict, explain
from services.retrieval_service import RAGRetriever
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Indirect Prompt Injection Detector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build the RAG index ONCE when the server starts.
retriever = RAGRetriever()


class DetectRequest(BaseModel):
    text: str


class DetectResponse(BaseModel):
    prediction: str


class AskRequest(BaseModel):
    question: str
    top_k: int = 1  # optional - defaults to 1 if not provided


class RetrievedResult(BaseModel):
    retrieved_chunk: str
    source: str
    distance: float
    prediction: str
    top_words: list[str] = []


class AskResponse(BaseModel):
    question: str
    results: List[RetrievedResult]


@app.get("/")
def root():
    return {"message": "Prompt Injection Detector API is running."}


@app.post("/detect", response_model=DetectResponse)
def detect(request: DetectRequest):
    result = predict(request.text)
    return DetectResponse(prediction=result)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    # 1. RAG retrieval: find the top_k most relevant chunks for this question
    retrieved = retriever.retrieve(request.question, top_k=request.top_k)

    # 2. Run EACH retrieved chunk through the injection detector independently
    results = []
    for r in retrieved:
        verdict = predict(r["text"])
        words = explain(r["text"]) if verdict == "MALICIOUS" else []
        results.append(RetrievedResult(
            retrieved_chunk=r["text"],
            source=r["source"],
            distance=r["distance"],
            prediction=verdict,
            top_words=words
        ))
    return AskResponse(question=request.question, results=results)