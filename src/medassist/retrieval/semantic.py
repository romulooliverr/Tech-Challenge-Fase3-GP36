"""RAG semântico: embeddings + banco vetorial (ChromaDB), e fusão híbrida com BM25.

- `vector`: só similaridade semântica (acha "infarto" para "síndrome coronariana").
- `hybrid`: fusão por rank recíproco (RRF) de BM25 + vetor; um trecho entra se passar no limiar
  de QUALQUER um dos dois (BM25 min_score ou cosseno mínimo), o que preserva a recusa de
  perguntas fora do escopo (nenhum dos dois encontra algo relevante).

Banco vetorial: ChromaDB persistente em `data/chroma/` (coleção nomeada pelo modelo de embedding
e por um hash do conteúdo dos protocolos, então editar um protocolo gera um índice novo e nunca
mistura versões). Se o `chromadb` não estiver instalado (ex.: Colab), usa o InMemoryVectorStore.
Embeddings: sentence-transformers multilíngue local (padrão) ou um modelo do Ollama (ex.: bge-m3).
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from .. import config
from .protocols import ProtocolRetriever


class SentenceTransformerEmbeddings(Embeddings):
    """Embeddings LangChain sobre sentence-transformers (modelo multilíngue, carregamento sob demanda)."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or config.EMBED_MODEL
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


_DEFAULT_EMB: Optional[Embeddings] = None


def default_embeddings() -> Embeddings:
    """Instância única (o modelo é carregado uma vez, mesmo ao reindexar protocolos)."""
    global _DEFAULT_EMB
    if _DEFAULT_EMB is None:
        if config.EMBED_PROVIDER == "ollama":
            from langchain_ollama import OllamaEmbeddings

            _DEFAULT_EMB = OllamaEmbeddings(model=config.OLLAMA_EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
        else:
            _DEFAULT_EMB = SentenceTransformerEmbeddings()
    return _DEFAULT_EMB


def _key(d: Document) -> str:
    return f"{d.metadata['source']}#{d.metadata['section']}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", text.split("/")[-1]).strip("-")[:30] or "emb"


def _digest(docs: List[Document]) -> str:
    h = hashlib.sha1()
    for d in docs:
        h.update(_key(d).encode() + b"\0" + d.page_content.encode() + b"\0")
    return h.hexdigest()[:10]


def build_vector_store(docs: List[Document], embeddings: Embeddings, persist: bool = True) -> Tuple[Any, str]:
    """Cria/reaproveita a coleção no ChromaDB. Retorna (store, backend)."""
    try:
        from langchain_chroma import Chroma
    except ImportError:
        return InMemoryVectorStore.from_documents(docs, embeddings), "memory"

    model = getattr(embeddings, "model_name", None) or str(getattr(embeddings, "model", "") or type(embeddings).__name__)
    name = f"{config.CHROMA_COLLECTION}-{_slug(model)}-{_digest(docs)}"
    store = Chroma(collection_name=name, embedding_function=embeddings,
                   persist_directory=str(config.CHROMA_DIR) if persist else None,
                   collection_metadata={"hnsw:space": "cosine"})
    if store._collection.count() != len(docs):  # coleção nova (ou incompleta): indexa
        store.reset_collection()
        store.add_documents(docs, ids=[_key(d) for d in docs])
    return store, "chroma"


class HybridRetriever:
    """Mesma interface de ProtocolRetriever (.search / .docs / .as_langchain), com modos bm25|vector|hybrid."""

    def __init__(self, mode: str = "hybrid", bm25: Optional[ProtocolRetriever] = None,
                 embeddings: Optional[Embeddings] = None, min_cosine: Optional[float] = None, rrf_k: int = 60,
                 persist: bool = True):
        assert mode in {"bm25", "vector", "hybrid"}, mode
        self.mode = mode
        self.bm25 = bm25 or ProtocolRetriever()
        self.docs = self.bm25.docs
        self.min_cosine = config.MIN_COSINE if min_cosine is None else min_cosine
        self.rrf_k = rrf_k
        self.store: Any = None
        self.vector_backend = "-"
        if mode != "bm25":
            self.store, self.vector_backend = build_vector_store(self.docs, embeddings or default_embeddings(), persist)

    @property
    def collection_name(self) -> Optional[str]:
        return getattr(getattr(self.store, "_collection", None), "name", None)

    def _vector(self, query: str, k: int) -> List[Document]:
        if self.vector_backend == "chroma":  # Chroma devolve distância de cosseno → similaridade = 1 - d
            pairs = [(d, 1.0 - dist) for d, dist in self.store.similarity_search_with_score(query, k=k)]
        else:  # InMemoryVectorStore já devolve a similaridade de cosseno
            pairs = self.store.similarity_search_with_score(query, k=k)
        out = []
        for d, cos in pairs:
            if cos >= self.min_cosine:
                out.append(Document(page_content=d.page_content, metadata={**d.metadata, "cosine": round(float(cos), 3)}))
        return out

    def search(self, query: str, k: int = 3, min_score: float = 0.5) -> List[Document]:
        if self.mode == "bm25":
            return self.bm25.search(query, k=k, min_score=min_score)
        vec = self._vector(query, k=len(self.docs))[:max(k, 5)]
        if self.mode == "vector":
            return [Document(page_content=d.page_content, metadata={**d.metadata, "score": d.metadata["cosine"]})
                    for d in vec[:k]]
        lex = self.bm25.search(query, k=max(k, 5), min_score=min_score)
        fused: Dict[str, Dict[str, Any]] = {}
        for ranking, label in ((lex, "bm25"), (vec, "cosine")):
            for rank, d in enumerate(ranking):
                e = fused.setdefault(_key(d), {"doc": d, "rrf": 0.0, "meta": {}})
                e["rrf"] += 1.0 / (self.rrf_k + rank + 1)
                e["meta"][label] = d.metadata.get("score") if label == "bm25" else d.metadata.get("cosine")
        top = sorted(fused.values(), key=lambda e: -e["rrf"])[:k]
        return [Document(page_content=e["doc"].page_content,
                         metadata={**{k_: v for k_, v in e["doc"].metadata.items() if k_ not in ("score", "cosine")},
                                   "score": round(e["rrf"] * 100, 3), **e["meta"]}) for e in top]

    def as_langchain(self, k: int = 3) -> BaseRetriever:
        from .protocols import LangChainProtocolRetriever

        return LangChainProtocolRetriever(index=self, k=k)


def get_retriever(mode: Optional[str] = None, docs: Optional[List[Document]] = None):
    """Fábrica: 'auto' = híbrido se houver embeddings disponíveis, senão BM25.

    `docs` (protocolos editados em memória) → índice vetorial efêmero, sem tocar no persistido."""
    mode = mode or config.RETRIEVER_MODE
    if mode == "auto":
        if config.EMBED_PROVIDER == "ollama":
            mode = "hybrid"
        else:
            try:
                import sentence_transformers  # noqa: F401
                mode = "hybrid"
            except ImportError:
                mode = "bm25"
    bm25 = ProtocolRetriever(docs=docs)
    if mode == "bm25":
        return bm25
    return HybridRetriever(mode, bm25=bm25, persist=docs is None)
