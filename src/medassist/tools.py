"""Ferramentas LangChain (@tool) — a ÚNICA porta de acesso do fluxo aos dados do hospital.

Por segurança, o conjunto de ferramentas é fechado e deliberadamente NÃO inclui nenhuma
ação de aprovar/prescrever: sugestões só são registradas como 'aguardando_validacao' e a
aprovação é exclusiva do médico (HospitalDB.review_suggestion exige CRM).
"""
from __future__ import annotations

import json
from typing import Dict, List

from langchain_core.tools import BaseTool, tool

NIVEIS_ALERTA = {"critico", "atencao"}


def make_tools(db, retriever) -> Dict[str, BaseTool]:
    @tool
    def consultar_paciente(patient_id: str) -> str:
        """Retorna (JSON) os dados atuais do prontuário: sinais vitais, exames, alergias e medicações."""
        return json.dumps(db.get_patient(patient_id), ensure_ascii=False, default=str)

    @tool
    def listar_exames_pendentes(patient_id: str) -> str:
        """Retorna (JSON) a lista de exames pendentes do paciente."""
        return json.dumps(db.pending_exams(patient_id), ensure_ascii=False)

    @tool
    def buscar_protocolo(consulta: str) -> str:
        """Busca trechos dos protocolos internos do hospital e devolve o texto com a fonte [arquivo#seção]."""
        from .assistant import format_context

        return format_context(retriever.search(consulta, k=3)) or "sem resultados"

    @tool
    def emitir_alerta(patient_id: str, nivel: str, mensagem: str, trace_id: str) -> str:
        """Emite um alerta para a equipe médica. nivel: 'critico' ou 'atencao'."""
        if nivel not in NIVEIS_ALERTA:
            return json.dumps({"erro": f"nivel inválido: {nivel}"})
        return json.dumps({"alert_id": db.add_alert(patient_id, nivel, mensagem, trace_id)})

    @tool
    def registrar_sugestao(patient_id: str, texto: str, fontes: List[str], trace_id: str) -> str:
        """Registra a sugestão do assistente como 'aguardando_validacao'. NÃO aprova nem prescreve."""
        return json.dumps({"suggestion_id": db.add_suggestion(patient_id, texto, fontes, trace_id)})

    return {t.name: t for t in (consultar_paciente, listar_exames_pendentes, buscar_protocolo,
                                emitir_alerta, registrar_sugestao)}
