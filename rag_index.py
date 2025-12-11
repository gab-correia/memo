import os
from typing import Tuple, List
from llama_index.core import Document, VectorStoreIndex
from llama_index.embeddings.openai import OpenAIEmbedding

MAX_CHARS = 1800  

def _chunk_markdown(text: str, filename: str) -> List[Document]:
    """
    Quebra o markdown em chunks menores, preservando seções básicas
    e incluindo metadados úteis.
    """
    lines = text.splitlines()
    docs: List[Document] = []

    current_lines: List[str] = []
    current_section = "unknown"
    current_page = 1  
    chunk_idx = 0

    def flush_chunk():
        nonlocal current_lines, chunk_idx
        if not current_lines:
            return
        chunk_text = "\n".join(current_lines).strip()
        if not chunk_text:
            current_lines = []
            return

        doc = Document(
            text=chunk_text,
            metadata={
                "filename": filename,
                "section": current_section,
                "page_number": current_page,
                "chunk_index": chunk_idx,
            },
        )
        docs.append(doc)
        chunk_idx += 1
        current_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("#"):
            flush_chunk()
            current_section = stripped.lstrip("#").strip().lower() or "unknown"

        if stripped.startswith("=== PAGE "):
            flush_chunk()
            try:
                current_page = int(stripped.replace("=== PAGE ", "").strip())
            except Exception:
                current_page += 1

        current_lines.append(line)

        if sum(len(l) for l in current_lines) > MAX_CHARS:
            flush_chunk()

    flush_chunk()
    return docs


def build_index_from_text(text: str, filename: str = "document") -> Tuple[VectorStoreIndex, int]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY não encontrada no .env")

    docs = _chunk_markdown(text, filename)

    embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        api_key=api_key,
    )

    index = VectorStoreIndex.from_documents(
        docs,
        embed_model=embed_model,
        show_progress=False,
    )

    return index, len(text)

def get_query_engine_from_text(
    text: str,
    filename: str = "document",
    top_k: int = 8,
):
    """
    Constrói um VectorStoreIndex e retorna um query_engine pronto para uso.

    Args:
        text: Texto parseado
        filename: Nome lógico do documento
        top_k: Número de chunks mais relevantes por query

    Returns:
        query_engine: index.as_query_engine(...)
    """
    index, _ = build_index_from_text(text, filename=filename)
    query_engine = index.as_query_engine(similarity_top_k=top_k)
    return query_engine
