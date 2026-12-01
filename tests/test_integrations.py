"""ChromaDB (RAG), LangSmith (trace aninhado), Ollama e exportação — sem serviços externos."""
import hashlib
import re

import pytest
from langchain_core.embeddings import Embeddings

from medassist import observability


class HashEmbeddings(Embeddings):
    """Embedding determinístico (bag-of-words com hashing) no lugar do modelo real."""

    model_name = "hash-test"
    dim = 512

    def _vec(self, text):
        v = [0.0] * self.dim
        for w in re.findall(r"\w{3,}", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def hybrid():
    pytest.importorskip("langchain_chroma")
    from medassist.retrieval.semantic import HybridRetriever
    return HybridRetriever("hybrid", embeddings=HashEmbeddings(), min_cosine=0.1)


def test_chroma_is_the_vector_store_and_persists(hybrid):
    from medassist import config
    from medassist.retrieval.semantic import HybridRetriever
    assert hybrid.vector_backend == "chroma" and hybrid.store._collection.count() == len(hybrid.docs)
    assert (config.CHROMA_DIR / "chroma.sqlite3").exists()
    again = HybridRetriever("hybrid", embeddings=HashEmbeddings(), min_cosine=0.1)  # reaproveita a coleção
    assert again.collection_name == hybrid.collection_name


def test_hybrid_rag_with_chroma_cites_source(hybrid):
    top = hybrid.search("Em quanto tempo fazer ECG na dor torácica?", k=1)[0]
    assert top.metadata["source"] == "dor_toracica.md"
    assert "cosine" in top.metadata and 0 < top.metadata["cosine"] <= 1


def test_edited_protocols_get_their_own_ephemeral_index():
    pytest.importorskip("langchain_chroma")
    from medassist.retrieval.protocols import load_protocol_chunks, load_protocol_texts
    from medassist.retrieval.semantic import HybridRetriever
    from medassist.retrieval.protocols import ProtocolRetriever
    texts = load_protocol_texts()
    edited = texts["dor_toracica.md"].replace("10 minutos", "15 minutos")
    docs = load_protocol_chunks(overrides={"dor_toracica.md": edited})
    a = HybridRetriever("vector", embeddings=HashEmbeddings(), min_cosine=0.1)
    b = HybridRetriever("vector", bm25=ProtocolRetriever(docs=docs), embeddings=HashEmbeddings(),
                        min_cosine=0.1, persist=False)
    assert a.collection_name != b.collection_name


def test_assistant_trace_is_nested_under_one_root(assistant, monkeypatch):
    """Com LangSmith ativo, a pergunta vira UM trace com recuperação e LLM aninhados e o trace_id da auditoria."""
    from langchain_core.tracers.base import BaseTracer

    class Collect(BaseTracer):
        def __init__(self):
            super().__init__()
            self.roots = []

        def _persist_run(self, run):
            self.roots.append(run)

    t = Collect()
    monkeypatch.setattr(observability, "_SETTINGS", observability.LangSmithSettings(api_key="lsv2_pt_teste"))
    monkeypatch.setattr(observability, "make_tracer", lambda s=None: t)
    out = assistant.ask("Quais critérios de triagem para sepse?", "P001")
    assert len(t.roots) == 1
    root = t.roots[0]
    assert root.name == "medassist.ask" and root.extra["metadata"]["trace_id"] == out["trace_id"]
    assert "patient_id" not in root.extra["metadata"]
    assert {c.run_type for c in root.child_runs} >= {"retriever", "chain"}


def test_langsmith_off_without_key():
    assert not observability.settings().active
    assert "callbacks" not in observability.run_config("t", "x")
    with observability.trace_group("x", "t") as out:
        out["a"] = 1  # no-op sem chave
    assert observability.mask_key("lsv2_pt_0123456789abcdef_xyz").startswith("lsv2_pt_0")


def test_save_to_env(tmp_path):
    p = tmp_path / ".env"
    p.write_text("FOO=1\nLANGSMITH_API_KEY=old\n")
    observability.save_to_env({"LANGSMITH_API_KEY": "new", "LANGSMITH_PROJECT": "p"}, path=p)
    assert p.read_text() == "FOO=1\nLANGSMITH_API_KEY=new\nLANGSMITH_PROJECT=p\n"


def test_ollama_llm_uses_training_format_and_base_model_switch(monkeypatch):
    pytest.importorskip("langchain_ollama")
    import langchain_ollama
    from langchain_core.messages import AIMessage
    from medassist import config
    from medassist.assistant import PROMPT
    from medassist.llm import get_llm

    calls = []

    class FakeChat:
        def __init__(self, model, **kw):
            self.model = model

        def invoke(self, messages, config=None):
            calls.append((self.model, messages))
            return AIMessage(content=" resposta ")

    monkeypatch.setattr(langchain_ollama, "ChatOllama", FakeChat)
    llm = get_llm("ollama", model="medassist", base_model="qwen-base")
    prompt = PROMPT.format(patient="X", context="Y", question="Z")
    assert llm.invoke(prompt) == "resposta"
    assert llm.bind(adapter=False).invoke(prompt) == "resposta"
    (m1, msgs), (m2, _) = calls
    assert (m1, m2) == ("medassist", "qwen-base")
    assert msgs[0].content == config.SYSTEM_PROMPT
    assert msgs[1].content == config.USER_TEMPLATE.format(patient="X", context="Y", question="Z")


def test_modelfile_uses_chat_template_of_base():
    from medassist.finetune.export_ollama import modelfile
    mf = modelfile("medassist-q8_0.gguf", "Qwen/Qwen2.5-1.5B-Instruct")
    assert "FROM ./medassist-q8_0.gguf" in mf and "<|im_start|>assistant" in mf and 'stop "<|im_end|>"' in mf
    assert "<|assistant|>" in modelfile("x.gguf", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
