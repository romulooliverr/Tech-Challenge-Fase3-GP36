"""Anonimização de texto clínico (LGPD) baseada em regras.

Cobre identificadores diretos comuns no Brasil. Para produção, combine com NER
(ex.: Presidio/spaCy) e revisão humana — regex sozinha não garante 100%.
"""
from __future__ import annotations

import re
from typing import Iterable, Tuple

_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("[CPF]", re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")),
    ("[CNPJ]", re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")),
    ("[EMAIL]", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("[TELEFONE]", re.compile(r"(?:\+?55\s?)?\(?\b\d{2}\)?\s?9?\d{4}[-\s]?\d{4}\b")),
    ("[PRONTUARIO]", re.compile(r"\b(?:prontu[aá]rio|MRN|pront\.?)\s*[:#]?\s*\d{4,}\b", re.I)),
    ("[DATA]", re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")),
    ("[CEP]", re.compile(r"\b\d{5}-?\d{3}\b")),
)
# Nomes após marcadores comuns ("Paciente João Silva", "Sr. Fulano de Tal").
_NAME_AFTER_MARKER = re.compile(
    r"\b(Paciente|Sr\.?|Sra\.?|Dr\.?|Dra\.?)\s+([A-ZÀ-Ú][a-zà-ú]+(?:\s+(?:d[aeo]s?\s+)?[A-ZÀ-Ú][a-zà-ú]+){0,3})"
)


def anonymize_text(text: str, known_names: Iterable[str] = ()) -> str:
    """Substitui identificadores por marcadores. `known_names` troca nomes exatos."""
    # Ordem importa: CPF/CNPJ/prontuário antes de telefone para evitar colisões.
    for name in sorted({n for n in known_names if n}, key=len, reverse=True):
        text = re.sub(re.escape(name), "[NOME]", text, flags=re.I)
    text = _NAME_AFTER_MARKER.sub(lambda m: f"{m.group(1)} [NOME]", text)
    for placeholder, pattern in _PATTERNS:
        text = pattern.sub(placeholder, text)
    return text


def contains_pii(text: str) -> bool:
    """True se ainda restar algum padrão de PII (usado como checagem de curadoria)."""
    return any(p.search(text) for _, p in _PATTERNS)
