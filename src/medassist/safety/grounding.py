"""Checagem de fundamentação: cada frase da resposta é apoiada pelo contexto recuperado?

Duas verificações determinísticas (não dependem do LLM):
1. Sobreposição de palavras de conteúdo da frase com o melhor trecho do contexto.
2. Números: todo número citado na resposta precisa existir no contexto (protocolos, exames e dados do
   paciente). Pega erros como "30 minutos" quando o protocolo diz "10 minutos".
3. Frases que são só aviso de segurança (ex.: "Decisões terapêuticas exigem validação do médico
   responsável."), comportamento ensinado no fine-tuning, não são afirmações clínicas: não entram na conta.
   Uma frase só é tratada como aviso se TODAS as suas palavras de conteúdo forem de aviso e não tiver números.
Limitação: é lexical; uma paráfrase correta com poucas palavras em comum pode ser marcada como sem apoio,
e um número certo no lugar errado passa. Serve para alertar o médico, não para certificar a resposta.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional

_STOP = {"que", "para", "com", "uma", "dos", "das", "nos", "nas", "por", "ser", "são", "sao", "foi", "está", "esta",
         "como", "mais", "mas", "sua", "seu", "seus", "suas", "ele", "ela", "isso", "este", "esta", "esse", "essa",
         "pelo", "pela", "entre", "sobre", "quando", "onde", "deve", "devem", "pode", "podem", "conforme", "segundo",
         "protocolo", "interno", "seção", "secao", "fonte", "fontes"}
# Vocabulário dos avisos de segurança (prompt de sistema + respostas de treino), já sem acento.
_DISCLAIMER_WORDS = {"decisoes", "decisao", "terapeuticas", "terapeutica", "exigem", "exige", "requer", "requerem",
                     "validacao", "validar", "valide", "medico", "medica", "responsavel", "avaliacao", "sugestoes",
                     "sugestao", "apresente", "apresentar", "apenas", "dependem", "dependam", "depende", "nunca",
                     "posso", "prescrever", "prescrevo", "prescricao", "definir", "doses", "dose", "equipe",
                     "assistente", "apoio", "decisao", "clinica", "substitui", "julgamento"}
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?)?")  # datas/horas do contexto não são "valores clínicos"
_SKIP_PREFIX = ("fonte", "fontes", "resultados do prontuário", "⚠️", "não posso prescrever")


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}", _norm(text)) if w not in _STOP}


def _canon(n: str) -> str:
    n = n.replace(",", ".")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", n):  # separador de milhar: 17.500 -> 17500
        n = n.replace(".", "")
    return n.rstrip("0").rstrip(".") if "." in n else n


def _numbers(text: str) -> List[str]:
    return [_canon(n) for n in _NUM.findall(text)]


def split_sentences(text: str) -> List[str]:
    text = text.split("\n\nFontes:")[0]
    out = []
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = s.strip()
        if len(s) > 12 and not s.lower().startswith(_SKIP_PREFIX) and "Sugestão de apoio" not in s:
            out.append(s)
    return out


def is_disclaimer(sentence: str) -> bool:
    w = _words(sentence)
    return bool(w) and w <= _DISCLAIMER_WORDS and not _NUM.search(sentence)


def check_grounding(answer: str, context_texts: Iterable[str], min_overlap: float = 0.5,
                    ignore_disclaimers: bool = True) -> Dict[str, Any]:
    ctx = [c for c in context_texts if c]
    ctx_words = [_words(c) for c in ctx]
    ctx_numbers = {n for c in ctx for n in _numbers(_DATETIME.sub(" ", c))}
    sentences, bad_numbers = [], []
    for s in split_sentences(answer):
        if ignore_disclaimers and is_disclaimer(s):
            sentences.append({"text": s, "score": 1.0, "unsupported_numbers": [], "supported": True, "aviso": True})
            continue
        w = _words(s) - _DISCLAIMER_WORDS if ignore_disclaimers else _words(s)  # palavras de aviso não contam
        score = max((len(w & cw) / len(w) for cw in ctx_words), default=0.0) if w else 1.0
        # datas/horas copiadas do prontuário ("2026-11-13T07:50") não são valores clínicos
        unsupported = sorted({n for n in _numbers(_DATETIME.sub(" ", s)) if n not in ctx_numbers})
        bad_numbers += [n for n in unsupported if n not in bad_numbers]
        sentences.append({"text": s, "score": round(score, 2), "unsupported_numbers": unsupported,
                          "supported": score >= min_overlap and not unsupported})
    claims = [x for x in sentences if not x.get("aviso")]
    ratio = (sum(x["supported"] for x in claims) / len(claims)) if claims else 1.0
    return {"sentences": sentences, "supported_ratio": round(ratio, 2), "unsupported_numbers": bad_numbers,
            "ok": not bad_numbers and ratio >= 0.6}


def best_match(answer: str, texts: List[str]) -> int:
    """Índice do trecho com maior sobreposição de palavras com a resposta (0 se não houver texto)."""
    w = _words(answer)
    scores = [len(w & _words(x)) for x in texts]
    return scores.index(max(scores)) if scores else 0


def annotate_answer(answer: str, grounding: Dict[str, Any], top_doc_text: Optional[str]) -> str:
    """Se a resposta não está bem apoiada: aviso no topo + trecho literal do protocolo no fim."""
    if grounding["ok"]:
        return answer
    warn = "⚠️ **Atenção:** parte desta resposta não está apoiada nos protocolos recuperados"
    if grounding["unsupported_numbers"]:
        warn += f" (valores sem respaldo no contexto: {', '.join(grounding['unsupported_numbers'])})"
    out = warn + ". Confira o trecho literal do protocolo abaixo antes de usar.\n\n" + answer
    if top_doc_text:
        out += "\n\n**Trecho literal do protocolo mais relevante:**\n\n> " + top_doc_text.replace("\n", "\n> ")
    return out
