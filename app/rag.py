"""RAG pipeline: load servicing policy docs, embed them, retrieve, and answer.

The retriever is deliberately small and readable: documents are chunked,
embedded with a Hugging Face sentence-transformer, indexed in FAISS, and the
top passages are returned with every answer so a servicing agent can verify
the source before acting on it.
"""
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
MIN_SCORE = 0.35  # below this, the copilot says "not covered" instead of guessing


def load_documents() -> list[str]:
    return [p.read_text(encoding="utf-8") for p in sorted(DOCS_DIR.glob("*.txt"))]


def build_index():
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = [c for doc in load_documents() for c in splitter.split_text(doc)]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_texts(chunks, embeddings)


class ServicingCopilot:
    def __init__(self):
        self.index = build_index()

    def ask(self, question: str) -> dict:
        hits = self.index.similarity_search_with_score(question, k=3)
        if not hits or float(hits[0][1]) > (1 - MIN_SCORE) * 2:
            return {
                "answer": "This question is not covered by the servicing policy documents I have access to.",
                "sources": [],
                "flagged": True,
            }
        sources = [doc.page_content for doc, _ in hits]
        return {
            "answer": sources[0],
            "sources": sources,
            "flagged": False,
        }
