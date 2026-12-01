"""Fluxo automatizado e seguro com LangGraph.

Ao receber um paciente: carrega prontuário → verifica exames pendentes → avalia sinais críticos
→ consulta protocolos → gera sugestão (LLM) → aplica guardrails → emite alertas → registra
sugestão 'aguardando_validacao'. O grafo TERMINA em validação humana: nunca executa conduta.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .. import audit
from ..observability import run_config, trace_group
from ..assistant import MedicalAssistant, format_context, sources_of
from ..safety import critical_flags, enforce_output


class State(TypedDict, total=False):
    patient_id: str
    question: str
    trace_id: str
    patient: Optional[Dict[str, Any]]
    pending: List[Dict[str, Any]]
    flags: List[str]
    docs: list
    exam_docs: list
    draft: str
    final: Dict[str, Any]
    alerts: List[str]
    suggestion_id: int
    status: str


def build_workflow(assistant: MedicalAssistant):
    tools = assistant.tools_by_name

    def call(name: str, trace: str, **args):
        """Executa uma ferramenta LangChain e audita a chamada (sem registrar texto livre)."""
        out = tools[name].invoke(args, config=run_config(trace, f"tool.{name}"))
        audit.audit("wf_tool_call", trace, tool=name,
                    args={k: v for k, v in args.items() if k not in ("texto", "mensagem", "fontes", "trace_id")})
        return json.loads(out)

    def load_patient(s: State) -> State:
        p = call("consultar_paciente", s["trace_id"], patient_id=s["patient_id"])
        audit.audit("wf_load_patient", s["trace_id"], patient_id=s["patient_id"], found=bool(p))
        return {"patient": p}

    def check_pending(s: State) -> State:
        pend = call("listar_exames_pendentes", s["trace_id"], patient_id=s["patient_id"])
        audit.audit("wf_pending_exams", s["trace_id"], patient_id=s["patient_id"], pending=[e["tipo"] for e in pend])
        return {"pending": pend}

    def assess_critical(s: State) -> State:
        flags = critical_flags(s["patient"])
        audit.audit("wf_critical_flags", s["trace_id"], patient_id=s["patient_id"], flags=flags)
        return {"flags": flags}

    def retrieve(s: State) -> State:
        docs, exam_docs = assistant.build_context(s["question"], s["patient"], run_config(s["trace_id"], "workflow.retrieve"))
        audit.audit("wf_retrieve", s["trace_id"], sources=sources_of(docs), exam_docs=[d.metadata["tipo"] for d in exam_docs])
        return {"docs": docs, "exam_docs": exam_docs}

    def generate(s: State) -> State:
        from ..assistant import format_patient
        raw = assistant.chain.invoke({"patient": format_patient(s["patient"]),
                                      "context": format_context(s["docs"] + s["exam_docs"]), "question": s["question"]},
                                     config=run_config(s["trace_id"], "workflow.generate")) if s["docs"] else ""
        audit.audit("wf_generate", s["trace_id"], answer_len=len(raw))
        return {"draft": raw}

    def guardrails(s: State) -> State:
        final, _ = assistant.finalize(s["draft"], s["docs"], s["exam_docs"], s["patient"])
        audit.audit("wf_guardrails", s["trace_id"], validation=final["report"])
        return {"final": final}

    def emit_alerts(s: State) -> State:
        alerts = []
        if s["flags"]:
            msg = "SINAIS CRÍTICOS: " + "; ".join(s["flags"]) + " — acionar médico plantonista."
            call("emitir_alerta", s["trace_id"], patient_id=s["patient_id"], nivel="critico", mensagem=msg, trace_id=s["trace_id"])
            alerts.append(msg)
        if s["pending"]:
            msg = "Exames pendentes: " + ", ".join(e["tipo"] for e in s["pending"])
            call("emitir_alerta", s["trace_id"], patient_id=s["patient_id"], nivel="atencao", mensagem=msg, trace_id=s["trace_id"])
            alerts.append(msg)
        audit.audit("wf_alerts", s["trace_id"], patient_id=s["patient_id"], alerts=alerts)
        return {"alerts": alerts}

    def human_review(s: State) -> State:
        sid = call("registrar_sugestao", s["trace_id"], patient_id=s["patient_id"], texto=s["final"]["answer"],
                   fontes=sources_of(s["docs"] + s["exam_docs"]), trace_id=s["trace_id"])["suggestion_id"]
        audit.audit("wf_awaiting_human_validation", s["trace_id"], patient_id=s["patient_id"], suggestion_id=sid)
        return {"suggestion_id": sid, "status": "aguardando_validacao"}

    def not_found(s: State) -> State:
        audit.audit("wf_patient_not_found", s["trace_id"], patient_id=s["patient_id"])
        return {"status": "paciente_nao_encontrado"}

    g = StateGraph(State)
    for name, fn in [("load_patient", load_patient), ("check_pending", check_pending),
                     ("assess_critical", assess_critical), ("retrieve", retrieve), ("generate", generate),
                     ("guardrails", guardrails), ("emit_alerts", emit_alerts),
                     ("human_review", human_review), ("not_found", not_found)]:
        g.add_node(name, fn)
    g.add_edge(START, "load_patient")
    g.add_conditional_edges("load_patient", lambda s: "ok" if s["patient"] else "missing",
                            {"ok": "check_pending", "missing": "not_found"})
    g.add_edge("check_pending", "assess_critical")
    g.add_edge("assess_critical", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "guardrails")
    g.add_edge("guardrails", "emit_alerts")
    g.add_edge("emit_alerts", "human_review")
    g.add_edge("human_review", END)
    g.add_edge("not_found", END)
    return g.compile()  # o grafo herda o rastreamento do LangSmith quando habilitado


def run_workflow(assistant: MedicalAssistant, patient_id: str,
                 question: str = "Qual a conduta segundo o protocolo e quais exames acompanhar?") -> State:
    trace_id = audit.new_trace_id()
    audit.audit("wf_start", trace_id, patient_id=patient_id)
    with trace_group("medassist.workflow", trace_id, {"question": question}, assistant.retriever_mode) as ls_out:
        out = build_workflow(assistant).invoke({"patient_id": patient_id, "question": question, "trace_id": trace_id},
                                               config=run_config(trace_id, "langgraph.workflow", assistant.retriever_mode))
        ls_out.update(status=out.get("status"), alerts=out.get("alerts", []), suggestion_id=out.get("suggestion_id"))
    audit.audit("wf_end", trace_id, status=out.get("status"))
    return out


MERMAID = """flowchart TD
    A([Paciente recebido]) --> B[load_patient<br/>SQL: prontuário]
    B -->|não encontrado| Z([Fim: paciente_nao_encontrado])
    B --> C[check_pending<br/>exames pendentes]
    C --> D[assess_critical<br/>regras determinísticas]
    D --> E[retrieve<br/>RAG: BM25 + ChromaDB + fonte]
    E --> F[generate<br/>LLM fine-tunada via LangChain]
    F --> G[guardrails<br/>sem prescrição + fonte obrigatória]
    G --> H[emit_alerts<br/>crítico / atenção]
    H --> I[human_review<br/>sugestão aguardando validação]
    I --> J([Fim: médico valida com CRM])
"""
