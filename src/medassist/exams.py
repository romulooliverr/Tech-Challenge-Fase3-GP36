"""Simulação de exames ficando prontos + regras DETERMINÍSTICAS de criticidade.

A liberação de resultado é uma ação do "sistema de laboratório" simulado (UI/CLI), NÃO uma
ferramenta do assistente: o assistente nunca escreve resultados de exame.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from . import audit

# tipo (trecho, minúsculo) -> cenários (rótulo, texto do resultado)
SCENARIOS: Dict[str, List[Tuple[str, str]]] = {
    "lactato": [("Lactato 4,8 mmol/L (alto)", "lactato 4,8 mmol/L"), ("Lactato 1,2 mmol/L (normal)", "lactato 1,2 mmol/L")],
    "hemocultura": [("Positiva (Gram-negativo)", "positiva: crescimento de bacilo Gram-negativo"),
                    ("Negativa", "negativa: sem crescimento em 48 h")],
    "troponina": [("Em ascensão", "troponina em ascensão: 0,9 ng/mL (anterior 0,2 ng/mL)"),
                  ("Normal", "troponina normal: <0,04 ng/mL")],
    "ureia": [("Elevada (68 mg/dL)", "ureia 68 mg/dL"), ("Normal (30 mg/dL)", "ureia 30 mg/dL")],
    "tomografia": [("Hipodensidade em território de ACM", "hipodensidade em território da artéria cerebral média esquerda, sem sangramento"),
                   ("Sem alterações agudas", "sem sinais de sangramento ou hipodensidade aguda")],
}
GENERIC = [("Sem alterações", "sem alterações"), ("Alterado (requer avaliação)", "alterado, requer avaliação médica")]


def scenarios_for(tipo: str) -> List[Tuple[str, str]]:
    t = tipo.lower()
    for key, sc in SCENARIOS.items():
        if key in t:
            return sc
    return GENERIC


def _num(text: str, unit: str) -> Optional[float]:
    m = re.search(r"([\d]+(?:[.,]\d+)?)\s*" + unit, text)
    return float(m.group(1).replace(",", ".")) if m else None


def _fmt(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def assess_result(tipo: str, resultado: str) -> Optional[Tuple[str, str]]:
    """Regras determinísticas (sintéticas) -> (nivel, mensagem) ou None. Não dependem do LLM."""
    t, r = tipo.lower(), (resultado or "").lower()
    if "lactato" in t:
        v = _num(r, "mmol")
        if v is not None and v > 4:
            return "critico", f"lactato {_fmt(v)} mmol/L (>4): acionar plantonista/UTI"
        if v is not None and v > 2:
            return "atencao", f"lactato {_fmt(v)} mmol/L (>2): reavaliar"
    if "troponina" in t and ("ascens" in r or "ascend" in r):
        return "critico", "troponina em ascensão: acionar plantonista"
    if "hemocultura" in t and r.startswith("positiva"):
        return "critico", "hemocultura positiva: revisar antibioticoterapia com o médico"
    if "tomografia" in t and "hipodensidade" in r and "sem sinais" not in r:
        return "critico", "tomografia com hipodensidade: acionar neurologista"
    if "ureia" in t:
        v = _num(r, "mg/dl")
        if v is not None and v > 50:
            return "atencao", f"ureia {_fmt(v)} mg/dL elevada"
    return None


def release_exam(db, patient_id: str, tipo: str, resultado: str, trace_id: str) -> Optional[Tuple[str, str]]:
    """Libera o resultado, audita (sem registrar o texto do resultado) e alerta se crítico/atenção."""
    db.release_exam(patient_id, tipo, resultado)
    assessed = assess_result(tipo, resultado)
    audit.audit("exam_released", trace_id, patient_id=patient_id, tipo=tipo, nivel=assessed[0] if assessed else None)
    if assessed:
        db.add_alert(patient_id, assessed[0], f"Resultado de {tipo}: {assessed[1]}", trace_id)
    return assessed
