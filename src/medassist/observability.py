"""Observabilidade: auditoria local + rastreamento no LangSmith.

- Auditoria local (sempre ligada): `logs/audit.jsonl`, via medassist.audit.
- LangSmith: ligado quando há uma API key — no `.env` (LANGSMITH_API_KEY), informada na interface
  (barra lateral → LangSmith) ou via `configure()`. Cada pergunta (`medassist.ask`), comparação e
  fluxo LangGraph vira UM trace aninhado (recuperação → prompt → LLM → ferramentas), com o mesmo
  `trace_id` do audit.jsonl nos metadados para cruzar os dois.
  Usamos um `LangChainTracer` explícito (não só variáveis de ambiente) para que a chave possa ser
  trocada pela interface sem reiniciar o processo. Se LANGSMITH_TRACING=true estiver no ambiente,
  o rastreamento nativo do LangChain é respeitado e não duplicamos traces.

    LANGSMITH_API_KEY=lsv2_pt_...           # no .env (nunca versionar)
    LANGSMITH_PROJECT=medassist-fase3
    LANGSMITH_HIDE_INPUTS=true              # recomendado com dados reais: não envia prompts
    LANGSMITH_HIDE_OUTPUTS=true

ATENÇÃO (LGPD): o LangSmith é um serviço externo; prompts contêm dados clínicos. Use apenas com dados
sintéticos/anonimizados ou com HIDE_INPUTS/OUTPUTS e contrato adequado. Não enviamos IDs de paciente
nos metadados.
"""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

from . import config


@dataclass
class LangSmithSettings:
    api_key: str = ""
    project: str = "medassist-fase3"
    endpoint: str = "https://api.smith.langchain.com"
    enabled: bool = True

    @property
    def active(self) -> bool:
        return self.enabled and bool(self.api_key.strip())

    @classmethod
    def from_env(cls) -> "LangSmithSettings":
        return cls(api_key=config.LANGSMITH_API_KEY, project=config.LANGSMITH_PROJECT,
                   endpoint=config.LANGSMITH_ENDPOINT)


_SETTINGS = LangSmithSettings.from_env()
_CLIENTS: Dict[Tuple[str, str], Any] = {}
_GROUP: ContextVar = ContextVar("medassist_langsmith_group", default=None)
_LAST: Dict[str, Any] = {"tracer": None}


def configure(api_key: Optional[str] = None, project: Optional[str] = None, endpoint: Optional[str] = None,
              enabled: bool = True) -> LangSmithSettings:
    """Define a chave/projeto em tempo de execução (usado pela interface)."""
    global _SETTINGS
    _SETTINGS = LangSmithSettings(api_key=(api_key or "").strip(), project=project or config.LANGSMITH_PROJECT,
                                  endpoint=(endpoint or config.LANGSMITH_ENDPOINT).strip(), enabled=enabled)
    return _SETTINGS


def settings() -> LangSmithSettings:
    return _SETTINGS


def _env_tracing() -> bool:
    return any(os.getenv(k, "").strip().lower() in {"1", "true"} for k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"))


def langsmith_enabled() -> bool:
    return _env_tracing() or _SETTINGS.active


def _explicit() -> bool:
    return _SETTINGS.active and not _env_tracing()


def mask_key(key: str) -> str:
    key = (key or "").strip()
    return f"{key[:9]}…{key[-4:]}" if len(key) > 16 else "•" * len(key)


def make_client(s: Optional[LangSmithSettings] = None):
    from langsmith import Client

    s = s or _SETTINGS
    k = (s.api_key.strip(), s.endpoint.strip())
    if k not in _CLIENTS:
        _CLIENTS[k] = Client(api_key=k[0], api_url=k[1])
    return _CLIENTS[k]


def make_tracer(s: Optional[LangSmithSettings] = None):
    from langchain_core.tracers.langchain import LangChainTracer

    s = s or _SETTINGS
    return LangChainTracer(project_name=s.project, client=make_client(s))


def run_config(trace_id: str, run_name: str, retriever_mode: str = None) -> Dict[str, Any]:
    """RunnableConfig com nome/tags/metadata para cada execução (sem identificadores de paciente).

    Dentro de `trace_group`, a execução fica aninhada no trace da pergunta/fluxo."""
    cfg: Dict[str, Any] = {
        "run_name": run_name,
        "tags": ["medassist", f"retriever:{retriever_mode or config.RETRIEVER_MODE}"],
        "metadata": {"trace_id": trace_id, "llm_backend": config.LLM_BACKEND},
    }
    group = _GROUP.get()
    if group is not None:
        cfg["callbacks"] = group
    elif _explicit():
        cfg["callbacks"] = [make_tracer()]
    return cfg


@contextmanager
def trace_group(name: str, trace_id: str, inputs: Optional[Dict[str, Any]] = None,
                retriever_mode: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    """Agrupa as etapas de uma interação num único trace do LangSmith.

    Uso:  with trace_group("medassist.ask", trace_id, {"question": q}) as outputs: ...; outputs["answer"] = ...
    Sem LangSmith ativo (ou já dentro de um grupo), é um no-op."""
    outputs: Dict[str, Any] = {}
    if not _explicit() or _GROUP.get() is not None:
        yield outputs
        return
    # Equivalente ao trace_as_chain_group do LangChain, que só funciona com LANGSMITH_TRACING=true no ambiente.
    from langchain_core.callbacks.manager import CallbackManager

    tracer = make_tracer()
    cm = CallbackManager.configure(
        inheritable_callbacks=[tracer],
        inheritable_tags=["medassist", f"retriever:{retriever_mode or config.RETRIEVER_MODE}"],
        inheritable_metadata={"trace_id": trace_id, "llm_backend": config.LLM_BACKEND})
    run = cm.on_chain_start({"name": name}, inputs or {}, name=name)
    token = _GROUP.set(run.get_child())
    try:
        yield outputs
    except BaseException as e:
        run.on_chain_error(e)
        raise
    else:
        run.on_chain_end(outputs)
    finally:
        _GROUP.reset(token)
        _LAST["tracer"] = tracer


def last_run_url() -> Optional[str]:
    """Link do último trace enviado (aguarda o envio). None se indisponível."""
    tracer = _LAST.get("tracer")
    if tracer is None:
        return None
    try:
        tracer.wait_for_futures()
        return tracer.get_run_url()
    except Exception:  # noqa: BLE001 — link é só conveniência
        return None


def test_connection(s: Optional[LangSmithSettings] = None) -> Tuple[bool, str]:
    s = s or _SETTINGS
    if not s.api_key.strip():
        return False, "Informe a API key do LangSmith."
    try:
        next(iter(make_client(s).list_projects(limit=1)), None)
        return True, f"Conectado (chave {mask_key(s.api_key)})."
    except Exception as e:  # noqa: BLE001
        return False, f"Falha ao conectar: {type(e).__name__}: {str(e)[:200]}"


def save_to_env(values: Dict[str, str], path=None) -> None:
    """Grava/atualiza chaves no .env (que está no .gitignore) com permissão só do usuário."""
    path = path or config.ENV_FILE
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for key, val in values.items():
        for i, line in enumerate(lines):
            if re.match(rf"^\s*{re.escape(key)}\s*=", line):
                lines[i] = f"{key}={val}"
                break
        else:
            lines.append(f"{key}={val}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:  # pragma: no cover
        pass
