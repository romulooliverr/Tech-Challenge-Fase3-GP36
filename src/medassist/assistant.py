"""Assistente médico: pipeline LangChain (LCEL) + ferramentas.

Pipeline:  pergunta ─► guardrail de entrada ─► [dados do paciente (SQL) + protocolos (RAG: BM25 + ChromaDB)]
           ─► prompt ─► LLM fine-tunada ─► guardrail de saída (fontes + sem prescrição) ─► auditoria
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from . import audit, config
from .observability import langsmith_enabled, run_config, trace_group
from .db import HospitalDB
from .llm import get_llm
from .retrieval import get_retriever
from .retrieval.protocols import load_protocol_chunks
from .retrieval.patient_docs import search_exam_docs
from .safety import annotate_answer, best_match, censor_prescriptive, check_grounding, check_input, enforce_output

PROMPT = PromptTemplate.from_template(
    config.SYSTEM_PROMPT + "\n\n" + config.USER_TEMPLATE + "\n\nRESPOSTA:"
)


def format_patient(p: Optional[Dict[str, Any]]) -> str:
    if not p:
        return "(nenhum paciente selecionado)"
    v = p.get("sinais_vitais") or {}
    exames = "; ".join(f"{e['tipo']} [{e['status']}]" + (f": {e['resultado']}" if e["resultado"] else "") for e in p["exames"])
    return (f"ID {p['id']}, {p['idade']} anos, sexo {p['sexo']}. Diagnóstico: {p['diagnostico']}. "
            f"Alergias: {p['alergias']}. Comorbidades: {p['comorbidades']}. "
            f"Sinais vitais: T {v.get('temp')}°C, FC {v.get('fc')}, FR {v.get('fr')}, PAM {v.get('pam')}, SpO2 {v.get('spo2')}%. "
            f"Exames: {exames}.")


def format_context(docs) -> str:
    return "\n".join(f"[{d.metadata['source']}#{d.metadata['section']}] {d.page_content}" for d in docs)


def sources_of(docs) -> List[str]:
    seen, out = set(), []
    for d in docs:
        if d.metadata.get("kind") == "exame":
            s = f"prontuário {d.metadata['patient_id']} (exame: {d.metadata['tipo']})"
        else:
            s = f"{d.metadata['source']} (seção '{d.metadata['section']}')"
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


NO_CONTEXT = "(nenhum trecho recuperado)"



def retrieved_view(docs) -> List[Dict[str, Any]]:
    """Visão serializável dos trechos recuperados (para o 'raio-X' da interface)."""
    out = []
    for d in docs:
        m = d.metadata
        out.append({"tipo": "prontuário" if m.get("kind") == "exame" else "protocolo", "fonte": m["source"],
                    "secao": m["section"], "score": m.get("score"), "bm25": m.get("bm25"), "cosseno": m.get("cosine"),
                    "texto": d.page_content})
    return out


class MedicalAssistant:
    def __init__(self, db: Optional[HospitalDB] = None, llm=None, retriever=None):
        self.db = db or HospitalDB()
        self.llm = llm or get_llm()
        self.retriever = retriever or get_retriever()
        self.lc_retriever = self.retriever.as_langchain(k=3)  # Retriever LangChain sobre o BM25
        self._tools = None
        self.retriever_mode = getattr(self.retriever, "mode", "bm25")
        # Cadeia LCEL: prompt | llm | parser
        self.chain = PROMPT | self.llm | RunnableLambda(lambda x: str(x).strip())

    def build_context(self, question: str, patient: Optional[Dict[str, Any]], cfg=None):
        """RAG com dois corpora: protocolos (BM25/híbrido) + resultados de exames DO paciente.

        A consulta enriquecida (pergunta + diagnóstico + exames) traz os protocolos do paciente — um
        lactato alto puxa a seção de alerta da sepse mesmo que a pergunta não o mencione. Em seguida,
        `question_sections` acrescenta as seções que a pergunta pede dentro desses protocolos, para que o
        texto do paciente não abafe o que foi perguntado ("quando acionar a UTI?" → "Sinais de alerta").
        """
        query = self.effective_query(question, patient)
        docs = self.lc_retriever.invoke(query, config=cfg)
        if query != question and docs:
            docs = docs + self.question_sections(question, docs, cfg)
        return docs, search_exam_docs(patient, question)

    def question_sections(self, question: str, docs, cfg=None, max_extra: int = 2):
        """Seções que a PERGUNTA pede, dentro dos protocolos que o contexto do paciente já selecionou.

        O paciente define QUAIS protocolos (sepse, dor torácica…); a pergunta define QUAL seção
        ("quando acionar a UTI?" → "Sinais de alerta"). Buscar só dentro desses protocolos evita que uma
        pergunta vaga ("qual a conduta?") traga seções de outro protocolo."""
        files = {d.metadata["source"] for d in docs}
        have = {(d.metadata["source"], d.metadata["section"]) for d in docs}
        ranked = RunnableLambda(lambda q: self.retriever.search(q, k=len(self.retriever.docs)),
                                name="question_sections").invoke(question, config=cfg)
        return [d for d in ranked if d.metadata["source"] in files
                and (d.metadata["source"], d.metadata["section"]) not in have][:max_extra]

    @staticmethod
    def effective_query(question: str, patient: Optional[Dict[str, Any]]) -> str:
        """Consulta de recuperação: pergunta + diagnóstico + resultados de exames já liberados."""
        exam_text = " ".join(f"{e['tipo']} {e['resultado']}" for e in (patient or {}).get("exames", [])
                             if e["status"] == "realizado" and e.get("resultado"))
        return " ".join(x for x in (question, patient["diagnostico"] if patient else "", exam_text) if x)

    def finalize(self, raw: str, docs, exam_docs, patient, redirected: bool = False):
        """Guardrails de saída + checagem de fundamentação. Devolve (final, grounding)."""
        all_docs = docs + exam_docs
        final = enforce_output(raw, sources_of(all_docs) if docs else [], redirected=redirected)
        core, grounding = final["answer"], None
        if docs and not final["report"].get("refused"):
            grounding = check_grounding(raw, [d.page_content for d in all_docs] + [format_patient(patient)])
            best = docs[best_match(raw, [d.page_content for d in docs])]
            final["answer"] = annotate_answer(core, grounding, best.page_content)
        final["report"]["grounding_ok"] = grounding["ok"] if grounding else None
        final["core"] = core
        return final, grounding

    def ask(self, question: str, patient_id: Optional[str] = None, trace_id: Optional[str] = None) -> Dict[str, Any]:
        trace_id = trace_id or audit.new_trace_id()
        with trace_group("medassist.ask", trace_id, {"question": question}, self.retriever_mode) as ls_out:
            out = self._ask(question, patient_id, trace_id)
            ls_out.update(answer=out["answer"], sources=out["sources"], validation=out["validation"])
        return out

    def _ask(self, question: str, patient_id: Optional[str], trace_id: str) -> Dict[str, Any]:
        audit.audit("question_received", trace_id, patient_id=patient_id, question_len=len(question),
                    retriever=self.retriever_mode, langsmith=langsmith_enabled())
        cfg = run_config(trace_id, "medassist.ask", self.retriever_mode)
        redirected, _ = check_input(question)
        if redirected:
            audit.audit("guardrail_input_redirect", trace_id, patient_id=patient_id)

        patient = self.db.get_patient(patient_id) if patient_id else None
        audit.audit("patient_context_loaded", trace_id, patient_id=patient_id, found=bool(patient))
        docs, exam_docs = self.build_context(question, patient, cfg)
        all_docs = docs + exam_docs
        audit.audit("protocols_retrieved", trace_id, sources=sources_of(docs),
                    scores=[d.metadata["score"] for d in docs], exam_docs=[d.metadata["tipo"] for d in exam_docs])

        variables = {"patient": format_patient(patient), "context": format_context(all_docs), "question": question}
        with audit.Timer() as t:
            raw = self.chain.invoke(variables, config=cfg) if docs else ""
        final, grounding = self.finalize(raw, docs, exam_docs, patient, redirected)
        audit.audit("answer_generated", trace_id, patient_id=patient_id, latency_ms=getattr(t, "ms", None),
                    validation=final["report"], sources=sources_of(all_docs))
        return {"trace_id": trace_id, "answer": final["answer"], "answer_core": final["core"], "raw_answer": raw,
                "sources": sources_of(all_docs) if docs else [], "validation": final["report"], "patient": patient,
                "query": self.effective_query(question, patient), "retrieved": retrieved_view(all_docs),
                "prompt": PROMPT.format(**variables), "grounding": grounding}

    def compare(self, question: str, patient_id: Optional[str] = None) -> Dict[str, Any]:
        trace_id = audit.new_trace_id()
        with trace_group("medassist.compare", trace_id, {"question": question}, self.retriever_mode) as ls_out:
            out = self._compare(question, patient_id, trace_id)
            ls_out.update({k: out[k]["text"] for k in ("com_rag", "sem_rag", "base_com_rag")})
        return out

    def _compare(self, question: str, patient_id: Optional[str], trace_id: str) -> Dict[str, Any]:
        """Mesma pergunta em 3 configurações: fine-tunado COM RAG, fine-tunado SEM RAG (sem trechos de protocolo)
        e modelo base COM RAG (adapter desligado). Todas passam pela censura de prescrição e pela checagem de fundamentação
        contra o contexto recuperado."""
        patient = self.db.get_patient(patient_id) if patient_id else None
        docs, exam_docs = self.build_context(question, patient, run_config(trace_id, "compare.retrieve", self.retriever_mode))
        all_docs = docs + exam_docs
        pat = format_patient(patient)
        with_ctx = {"patient": pat, "context": format_context(all_docs) if docs else NO_CONTEXT, "question": question}
        no_ctx = {"patient": pat, "context": NO_CONTEXT, "question": question}
        parser = RunnableLambda(lambda x: str(x).strip())
        base_chain = PROMPT | self.llm.bind(adapter=False) | parser
        raws = {"com_rag": self.chain.invoke(with_ctx, config=run_config(trace_id, "compare.com_rag", self.retriever_mode)),
                "sem_rag": self.chain.invoke(no_ctx, config=run_config(trace_id, "compare.sem_rag", self.retriever_mode)),
                "base_com_rag": base_chain.invoke(with_ctx, config=run_config(trace_id, "compare.base_com_rag", self.retriever_mode))}
        ground_ctx = [d.page_content for d in all_docs] + [pat]
        out: Dict[str, Any] = {}
        for k, raw in raws.items():
            text, _ = censor_prescriptive(raw)
            out[k] = {"text": text, "grounding": check_grounding(raw, ground_ctx)}
        out["retrieved"] = retrieved_view(all_docs)
        out["had_docs"] = bool(docs)
        return out

    # ---- atualização do conhecimento (RAG ao vivo) ----
    def set_retriever(self, retriever) -> None:
        self.retriever = retriever
        self.lc_retriever = retriever.as_langchain(k=3)
        self.retriever_mode = getattr(retriever, "mode", "bm25")
        self._tools = None

    def reindex_protocols(self, overrides: Optional[Dict[str, str]] = None, trace_id: Optional[str] = None) -> int:
        """Reconstrói os índices (BM25 + vetores) com os protocolos editados em memória. Sem retreinar."""
        docs = load_protocol_chunks(overrides=overrides)
        self.set_retriever(get_retriever(self.retriever_mode, docs=docs))
        audit.audit("protocols_reindexed", trace_id or audit.new_trace_id(), files=sorted(overrides or {}), chunks=len(docs))
        return len(docs)

    # ---- ferramentas LangChain (ver tools.py) ----
    @property
    def tools_by_name(self):
        if self._tools is None:
            from .tools import make_tools
            self._tools = make_tools(self.db, self.retriever)
        return self._tools

    def tools(self):
        return list(self.tools_by_name.values())
