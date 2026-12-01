"""Configuração central (caminhos e variáveis de ambiente).

Valores podem vir do ambiente ou de um arquivo `.env` na raiz do projeto (ver `.env.example`).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"

try:  # .env é opcional (no Colab não existe)
    from dotenv import load_dotenv

    load_dotenv(ENV_FILE, override=False)
except ImportError:  # pragma: no cover
    pass

# Telemetria anônima do ChromaDB desligada.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

DATA_DIR = ROOT / "data"
PROTOCOLS_DIR = DATA_DIR / "protocols"
TEMPLATES_FILE = DATA_DIR / "templates" / "modelos_internos.json"
FAQ_FILE = DATA_DIR / "faq_medicos.jsonl"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_FILE = PROCESSED_DIR / "train.jsonl"
VAL_FILE = PROCESSED_DIR / "val.jsonl"
DB_PATH = Path(os.getenv("MEDASSIST_DB", DATA_DIR / "hospital.db"))
LOG_DIR = Path(os.getenv("MEDASSIST_LOG_DIR", ROOT / "logs"))
ADAPTER_DIR = Path(os.getenv("MEDASSIST_ADAPTER_DIR", ROOT / "models" / "lora-adapter"))
RESULTS_DIR = ROOT / "results"

# Modelo base (cabe em LoRA numa T4 do Colab e roda em fp16 no Mac). v2 usou TinyLlama-1.1B.
BASE_MODEL = os.getenv("MEDASSIST_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

# "auto": usa o adapter LoRA se existir, senão o fallback extrativo (sem GPU).
# "hf": força o modelo HF + adapter. "ollama": modelo fine-tunado servido pelo Ollama.
# "extractive": força o fallback.
LLM_BACKEND = os.getenv("MEDASSIST_LLM_BACKEND", "auto")

# ---- Ollama ----
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Modelo fine-tunado exportado do Colab (python -m medassist.finetune.export_ollama → ollama create).
OLLAMA_MODEL = os.getenv("MEDASSIST_OLLAMA_MODEL", "medassist")
# Mesmo modelo SEM fine-tuning, para a comparação "modelo base + RAG" (ollama pull qwen2.5:1.5b-instruct).
OLLAMA_BASE_MODEL = os.getenv("MEDASSIST_OLLAMA_BASE_MODEL", "qwen2.5:1.5b-instruct")
OLLAMA_NUM_PREDICT = int(os.getenv("MEDASSIST_OLLAMA_NUM_PREDICT", "300"))

# ---- LangSmith (a chave também pode ser informada na interface) ----
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "medassist-fase3")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

SYSTEM_PROMPT = (
    "Você é o MedAssist, assistente de apoio à decisão clínica de um hospital. "
    "Responda em português, baseando-se SOMENTE nos protocolos internos e nos dados "
    "do paciente fornecidos, citando a fonte. Você NUNCA prescreve: apresente apenas "
    "sugestões que dependem de validação do médico responsável."
)

# Formato da mensagem do usuário. Usado NO TREINO e NA INFERÊNCIA (não divergir!).
USER_TEMPLATE = (
    "DADOS ATUAIS DO PACIENTE:\n{patient}\n\n"
    "CONTEXTO DE PROTOCOLOS:\n{context}\n\n"
    "PERGUNTA: {question}"
)

# RAG: modo de recuperação (auto|bm25|vector|hybrid) e modelo de embeddings multilíngue.
RETRIEVER_MODE = os.getenv("MEDASSIST_RETRIEVER", "auto")
EMBED_MODEL = os.getenv("MEDASSIST_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
MIN_COSINE = float(os.getenv("MEDASSIST_MIN_COSINE", "0.45"))
# Provedor dos embeddings: "hf" (sentence-transformers local, padrão) ou "ollama" (ex.: bge-m3).
EMBED_PROVIDER = os.getenv("MEDASSIST_EMBED_PROVIDER", "hf")
OLLAMA_EMBED_MODEL = os.getenv("MEDASSIST_OLLAMA_EMBED_MODEL", "bge-m3")
# Banco vetorial: ChromaDB persistente (se instalado; senão InMemoryVectorStore do LangChain).
CHROMA_DIR = Path(os.getenv("MEDASSIST_CHROMA_DIR", DATA_DIR / "chroma"))
CHROMA_COLLECTION = os.getenv("MEDASSIST_CHROMA_COLLECTION", "protocolos")


def base_model_for_adapter() -> str:
    """Modelo base do adapter em uso (lido do adapter_config.json), senão BASE_MODEL.

    Evita carregar um adapter treinado em um modelo com um modelo base diferente."""
    import json

    cfg = ADAPTER_DIR / "adapter_config.json"
    if cfg.exists() and "MEDASSIST_BASE_MODEL" not in os.environ:
        try:
            return json.loads(cfg.read_text())["base_model_name_or_path"] or BASE_MODEL
        except (KeyError, ValueError):
            pass
    return BASE_MODEL
