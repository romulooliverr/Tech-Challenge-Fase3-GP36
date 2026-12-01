"""Recuperador BM25 sobre os protocolos internos (base do explainability).

Cada trecho carrega metadados (arquivo + seção) que viram a citação da fonte.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .. import config

_STOP = {"de", "da", "do", "das", "dos", "para", "com", "que", "uma", "um", "em", "no", "na",
         "os", "as", "por", "ao", "se", "ou", "e", "a", "o", "qual", "quais", "como", "devo"}


def _tokens(text: str) -> List[str]:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in _STOP and len(t) > 1]


def chunks_from_text(name: str, text: str) -> List[Document]:
    """Divide um protocolo em markdown (# título, ## seções) em trechos com metadados de fonte."""
    m = re.search(r"^# (.+)$", text, re.M)
    sections = re.findall(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m or not sections:
        raise ValueError("Protocolo inválido: precisa de um título '# ...' e ao menos uma seção '## ...'.")
    title = m.group(1)
    return [Document(page_content=f"{title} — {section}: {body.strip()}",
                     metadata={"source": name, "section": section, "title": title}) for section, body in sections]


def load_protocol_texts(directory=None) -> dict:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted((directory or config.PROTOCOLS_DIR).glob("*.md"))}


def load_protocol_chunks(directory=None, overrides: Optional[dict] = None) -> List[Document]:
    """`overrides` {arquivo: texto} substitui o conteúdo em memória (demo de atualização do RAG)."""
    texts = {**load_protocol_texts(directory), **(overrides or {})}
    return [d for name in sorted(texts) for d in chunks_from_text(name, texts[name])]


class ProtocolRetriever:
    def __init__(self, docs: Optional[List[Document]] = None, k1: float = 1.5, b: float = 0.75):
        self.docs = docs if docs is not None else load_protocol_chunks()
        self.k1, self.b = k1, b
        self._toks = [_tokens(d.page_content) for d in self.docs]
        self._avg = sum(map(len, self._toks)) / max(1, len(self._toks))
        df = Counter(t for toks in self._toks for t in set(toks))
        n = len(self.docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _score(self, q: List[str], idx: int) -> float:
        toks, tf = self._toks[idx], Counter(self._toks[idx])
        s = 0.0
        for t in q:
            if t in tf:
                s += self._idf[t] * tf[t] * (self.k1 + 1) / (
                    tf[t] + self.k1 * (1 - self.b + self.b * len(toks) / self._avg))
        return s

    def search(self, query: str, k: int = 3, min_score: float = 0.5) -> List[Document]:
        q = _tokens(query)
        ranked = sorted(((self._score(q, i), i) for i in range(len(self.docs))), reverse=True)
        out = []
        for score, i in ranked[:k]:
            if score >= min_score:
                d = self.docs[i]
                out.append(Document(page_content=d.page_content, metadata={**d.metadata, "score": round(score, 3)}))
        return out


class LangChainProtocolRetriever(BaseRetriever):
    """Adaptador: expõe o índice BM25 como Retriever do LangChain (`.invoke(query)` -> Documents)."""

    index: Any
    k: int = 3

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> List[Document]:
        return self.index.search(query, k=self.k)


def _as_langchain(self: "ProtocolRetriever", k: int = 3) -> LangChainProtocolRetriever:
    return LangChainProtocolRetriever(index=self, k=k)


ProtocolRetriever.as_langchain = _as_langchain  # type: ignore[attr-defined]
