"""PaymentOps RAG Copilot — FastAPI service.

Endpoints:
  GET  /health  -> service status
  POST /ask     -> {"question": "..."} answered from servicing policy docs
"""
from fastapi import FastAPI
from pydantic import BaseModel

from app.rag import ServicingCopilot

app = FastAPI(title="PaymentOps RAG Copilot", version="1.0.0")
copilot = ServicingCopilot()


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "paymentops-rag-copilot"}


@app.post("/ask")
def ask(req: AskRequest):
    return copilot.ask(req.question)
