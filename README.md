# PaymentOps RAG Copilot

A retrieval-augmented generation (RAG) copilot that helps auto-finance servicing and
collections teams answer account questions faster — payment posting, autopay, payoff
quotes, delinquency handling, and hardship options — grounded in servicing policy
documents instead of guesswork.

Built with **Python, FastAPI, LangChain, and Hugging Face embeddings**, packaged as a
microservice with Docker. The design mirrors production AI work in auto-finance
payment operations: secure APIs, low-latency retrieval, and full request logging for
auditability.

## What it does

- Ingests servicing policy documents and builds a searchable vector index
- Answers natural-language questions with the source passage it used
- Flags questions that fall outside policy coverage instead of hallucinating
- Exposes a clean REST API (`/ask`, `/health`) for integration with servicing tools

## Tech stack

Python · FastAPI · LangChain · Hugging Face · FAISS · Docker · pytest

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# POST /ask  {"question": "How many days after the due date is a late fee applied?"}
```

Or with Docker:

```bash
docker build -t paymentops-rag-copilot .
docker run -p 8000:8000 paymentops-rag-copilot
```

## Project structure

```
app/            FastAPI service and RAG pipeline
data/sample_docs/   Sample auto-finance servicing policy documents
tests/          API smoke tests
```

## Author

**Manoj Macha** — Senior AI/ML Engineer
Python · FastAPI · LangChain · RAG/LLMs · PyTorch · Docker · Kubernetes
[LinkedIn](https://www.linkedin.com/in/manoj-m-919749276)
