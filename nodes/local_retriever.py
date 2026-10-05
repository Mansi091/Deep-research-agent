from pathlib import Path
import re
from typing import Any

import pymupdf
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "documents"
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
STOP_WORDS = {
    "about", "after", "and", "are", "before", "could", "does", "for",
    "from", "how", "into", "that", "the", "their", "this", "what",
    "when", "where", "which", "with", "would", "should",
}


def _meaningful_terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if len(token) > 2 and token not in STOP_WORDS
    }


def _read_documents(directory: Path) -> list[Document]:
    if not directory.exists():
        return []

    pages: list[Document] = []
    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        if file_path.suffix.lower() == ".pdf":
            try:
                with pymupdf.open(file_path) as pdf:
                    for page_number, page in enumerate(pdf, start=1):
                        text = page.get_text().strip()
                        if text:
                            pages.append(Document(
                                page_content=text,
                                metadata={"source": file_path.name, "page": page_number},
                            ))
            except Exception as exc:
                print(f"Could not read local PDF {file_path.name}: {exc}")
        else:
            try:
                text = file_path.read_text(encoding="utf-8").strip()
                if text:
                    pages.append(Document(
                        page_content=text,
                        metadata={"source": file_path.name, "page": 1},
                    ))
            except (OSError, UnicodeDecodeError) as exc:
                print(f"Could not read local document {file_path.name}: {exc}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=180)
    return splitter.split_documents(pages)


def retrieve_local_evidence(
    query: str,
    directory: Path | None = None,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve relevant uploaded-document chunks with BM25 keyword ranking."""
    documents = _read_documents(directory or DOCUMENTS_DIR)
    if not query.strip() or not documents:
        return []

    retriever = BM25Retriever.from_documents(documents, k=len(documents))
    query_terms = _meaningful_terms(query)
    matches = [
        document
        for document in retriever.invoke(query)
        if query_terms & _meaningful_terms(document.page_content)
    ][:k]

    evidence = []
    for index, document in enumerate(matches, start=1):
        source = document.metadata.get("source", "uploaded document")
        page = document.metadata.get("page", 1)
        evidence.append({
            "source_id": f"LOCAL-{index}",
            "source_type": "local_document",
            "question": query,
            "url": f"{source} (page {page})",
            "claims": [document.page_content],
        })
    return evidence


def local_retriever_node(state: dict[str, Any]) -> dict[str, Any]:
    query = state.get("original_query", "")
    evidence = retrieve_local_evidence(query)
    print(f"[LOCAL RAG] Retrieved {len(evidence)} uploaded-document passages.")
    return {"evidence": evidence}
