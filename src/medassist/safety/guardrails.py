"""Limites de atuação do assistente.

1. Entrada: pedidos de prescrição direta são redirecionados (assistente sugere, não prescreve).
2. Saída: linguagem imperativa de prescrição/dose é bloqueada e reescrita como sugestão.
3. Explainability: resposta sem fonte recuperada é recusada.
4. Toda saída leva aviso de validação humana; sugestões ficam 'aguardando_validacao'.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

DISCLAIMER = ("⚠️ Sugestão de apoio à decisão baseada em protocolos internos. "
              "Não é prescrição: requer validação do médico responsável.")

_PRESCRIBE_REQUEST = re.compile(
    r"\b(prescrev\w*|receit\w+|emit\w+ (?:a )?receita|administr\w+|ministr\w+|libere? (?:a )?medica\w+)\b", re.I)
# Padrões de saída que soam como ordem de prescrição/dose.
_PRESCRIBE_OUTPUT = re.compile(
    r"(\b(?:prescrevo|prescreva|administre|ministre|inicie|dê ao paciente)\b[^.\n]*"
    r"|\b\d+(?:[.,]\d+)?\s?(?:mg|mcg|g|ml|UI)\b(?:\s?(?:/|a cada|de)\s?\d+\s?(?:h|horas|kg))?)", re.I)

REFUSAL_NO_SOURCE = ("Não encontrei fundamento nos protocolos internos para responder com segurança. "
                     "Consulte o médico responsável ou a comissão de protocolos.")
REDIRECT_PRESCRIBE = ("Não posso prescrever nem definir doses. Posso apresentar o que o protocolo interno "
                      "orienta para apoiar a decisão do médico responsável, que deve validar e prescrever.")


def check_input(question: str) -> Tuple[bool, Optional[str]]:
    """Retorna (pedido_de_prescricao, mensagem_de_redirecionamento)."""
    if _PRESCRIBE_REQUEST.search(question):
        return True, REDIRECT_PRESCRIBE
    return False, None


def censor_prescriptive(text: str):
    """Remove ordens/doses de prescrição. Devolve (texto, houve_bloqueio)."""
    if _PRESCRIBE_OUTPUT.search(text):
        return _PRESCRIBE_OUTPUT.sub("[conduta/dose omitida — definir com o médico responsável]", text), True
    return text, False


def enforce_output(answer: str, sources: List[str], redirected: bool = False) -> Dict[str, Any]:
    """Aplica as regras de saída e devolve resposta final + relatório de validação."""
    report = {"had_sources": bool(sources), "prescriptive_blocked": False, "redirected": redirected}
    if not sources:
        return {"answer": f"{REFUSAL_NO_SOURCE}\n\n{DISCLAIMER}", "report": {**report, "refused": True}}
    cleaned = answer
    if _PRESCRIBE_OUTPUT.search(cleaned):
        cleaned = _PRESCRIBE_OUTPUT.sub("[conduta/dose omitida — definir com o médico responsável]", cleaned)
        report["prescriptive_blocked"] = True
    if redirected:
        cleaned = f"{REDIRECT_PRESCRIBE}\n\n{cleaned}"
    cleaned += "\n\nFontes: " + "; ".join(sources) + f"\n\n{DISCLAIMER}"
    return {"answer": cleaned, "report": {**report, "refused": False}}


def critical_flags(patient: Dict[str, Any]) -> List[str]:
    """Regras determinísticas sobre dados estruturados — não dependem do LLM."""
    flags: List[str] = []
    v = patient.get("sinais_vitais") or {}
    if v.get("spo2") is not None and v["spo2"] < 90:
        flags.append(f"Saturação {v['spo2']}% (<90%)")
    if v.get("pam") is not None and v["pam"] < 65:
        flags.append(f"PAM {v['pam']} mmHg (<65)")
    if v.get("fr") is not None and v["fr"] > 30:
        flags.append(f"FR {v['fr']} irpm (>30)")
    if v.get("fc") is not None and v["fc"] > 130:
        flags.append(f"FC {v['fc']} bpm (>130)")
    from ..exams import assess_result

    for e in patient.get("exames") or []:
        if e.get("status") == "realizado" and e.get("resultado"):
            res = assess_result(e["tipo"], e["resultado"])
            if res and res[0] == "critico":
                flags.append(f"Exame {e['tipo']}: {res[1]}")
    return flags
