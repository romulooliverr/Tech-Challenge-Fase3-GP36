"""Índice de resultados de exames do PACIENTE (segundo corpus do RAG, ao lado dos protocolos).

Isolamento: os documentos são construídos SOMENTE a partir do prontuário do paciente informado,
então nunca há mistura entre pacientes (há teste automatizado para isso).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from .protocols import ProtocolRetriever


def exam_documents(patient: Optional[Dict[str, Any]]) -> List[Document]:
    if not patient:
        return []
    return [
        Document(
            page_content=f"Exame {e['tipo']} (resultado em {str(e.get('ts') or '')[:16]}): {e['resultado']}",
            metadata={"source": "prontuario", "section": f"exame {e['tipo']}", "kind": "exame",
                      "patient_id": patient["id"], "tipo": e["tipo"]})
        for e in patient.get("exames", []) if e["status"] == "realizado" and e.get("resultado")
    ]


def search_exam_docs(patient: Optional[Dict[str, Any]], query: str, k: int = 5) -> List[Document]:
    docs = exam_documents(patient)
    if not docs:
        return []
    return ProtocolRetriever(docs=docs).search(query, k=k, min_score=-1.0)
