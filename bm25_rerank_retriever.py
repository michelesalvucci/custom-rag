"""
Retriever with BM25 re-ranking: dense (FAISS) candidates are re-ordered by BM25 score (rank_bm25).
"""

import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import FAISS
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def code_aware_tokenize(text: str) -> list[str]:
  """Lowercase tokens; camelCase/PascalCase identifiers are kept whole and also split into parts."""
  tokens: list[str] = []
  for raw in _TOKEN_RE.findall(text):
    tokens.append(raw.lower())
    parts = _CAMEL_RE.findall(raw)
    if len(parts) > 1:
      tokens.extend(p.lower() for p in parts)
  return tokens


def _doc_key(doc: Document) -> str:
  m = doc.metadata
  return f"{m.get('source')}::{m.get('section_id')}::{m.get('chunk_in_section')}"


class BM25RerankRetriever(BaseRetriever):
  """Fetches candidates from the dense retriever, then re-ranks them with BM25."""

  model_config = ConfigDict(arbitrary_types_allowed=True)

  dense_retriever: BaseRetriever
  bm25: Any
  doc_positions: dict[str, int]
  top_k: int = 6

  def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
    candidates = self.dense_retriever.invoke(query, config={"callbacks": run_manager.get_child("dense")})
    if not candidates:
      return []

    positions = [self.doc_positions[_doc_key(d)] for d in candidates]
    scores = self.bm25.get_batch_scores(code_aware_tokenize(query), positions)

    # sorted() is stable: on equal BM25 scores the dense order is preserved
    ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
    result = []
    for doc, score in ranked[: self.top_k]:
      doc.metadata["bm25_score"] = float(score)
      result.append(doc)
    return result


def build_bm25_rerank_retriever(vectorstore: FAISS, top_k: int, candidates_k: int = 30) -> BM25RerankRetriever:
  # BM25 statistics (IDF) are computed on the whole corpus stored in the FAISS docstore
  documents = list(vectorstore.docstore._dict.values())
  bm25 = BM25Okapi([code_aware_tokenize(d.page_content) for d in documents])

  return BM25RerankRetriever(
    dense_retriever=vectorstore.as_retriever(search_kwargs={"k": candidates_k}),
    bm25=bm25,
    doc_positions={_doc_key(d): i for i, d in enumerate(documents)},
    top_k=top_k,
  )
