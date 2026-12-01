import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    from medassist import config
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(config, "RETRIEVER_MODE", "bm25")
    # testes nunca dependem do .env local (chave do LangSmith, Ollama, Chroma)
    from medassist import observability
    monkeypatch.setattr(observability, "_SETTINGS", observability.LangSmithSettings())
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")


@pytest.fixture
def db(tmp_path):
    from medassist.db import HospitalDB
    d = HospitalDB(tmp_path / "t.db")
    d.seed()
    return d


@pytest.fixture
def assistant(db):
    from medassist.assistant import MedicalAssistant
    from medassist.llm.factory import ExtractiveLLM
    return MedicalAssistant(db=db, llm=ExtractiveLLM())
