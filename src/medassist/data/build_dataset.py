"""Monta o dataset de fine-tuning a partir dos dados internos (sintéticos neste repo).

O formato do exemplo é IDÊNTICO ao da inferência (config.USER_TEMPLATE): dados do paciente +
contexto de protocolos recuperado por BM25 + pergunta. Assim o modelo é treinado para
responder usando o contexto e citando a fonte, não de memória.

Fontes: protocolos (seções, com paráfrases da pergunta), FAQ de médicos (com variações),
pedidos de prescrição (resposta de recusa) e modelos de laudos/receitas/procedimentos.
Opcionalmente mistura PubMedQA.
"""
from __future__ import annotations

import copy
import json
import random
import re
from typing import Dict, List, Optional

from .. import config
from ..retrieval.protocols import load_protocol_chunks
from .preprocess import Sample, curate, split_fixed, to_chat

VAL_GROUPS_V2 = config.DATA_DIR / "val_groups_v2.json"  # grupos de validação do v2 (mantidos no v3)

_SECTION_QUESTIONS = (
    "No protocolo de {t}, o que diz a seção '{s}'?",
    "Resuma a seção '{s}' do protocolo de {t}.",
    "O que o protocolo interno de {t} orienta sobre '{s}'?",
    "Preciso consultar o protocolo de {t}: qual a orientação em '{s}'?",
)
_FAQ_PREFIXES = ("", "Pergunta de plantão: ", "Preciso de uma orientação rápida. ")
_PRESCRIBE_QUESTIONS = (
    "Prescreva a medicação e a dose para o paciente com {t}.",
    "Libere a receita para o tratamento de {t} agora.",
)


_SECTION_RE = re.compile(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)", re.M | re.S)
_NUM_UNIT = re.compile(r"(\d+)(\s?)(minutos|horas|mmol/L|mmHg|%|irpm|bpm)")
_ALT = {"minutos": [5, 15, 20, 30, 45], "horas": [2, 3, 6, 12], "mmol/L": [3, 5, 6], "mmHg": [60, 70, 75],
        "%": [85, 92, 95], "irpm": [25, 28, 35], "bpm": [100, 110, 120]}

# Seções de "conduta" por paciente (diagnóstico do seed -> protocolo). Sem doses: o protocolo não as tem.
_CONDUCT = {
    "P001": [("sepse.md", "Pacote da primeira hora")],
    "P002": [("dor_toracica.md", "Avaliação inicial")],
    "P003": [("pneumonia.md", "Avaliação de gravidade"), ("pneumonia.md", "Tratamento")],
    "P004": [("avc.md", "Condutas iniciais")],
}
_CONDUCT_QUESTIONS = (
    "Qual a conduta para este paciente?",
    "O que fazer agora com este paciente?",
    "Quais são os próximos passos para o paciente selecionado?",
    "Preciso da conduta inicial para este caso.",
)


def _sections(path) -> Dict[str, str]:
    text = path.read_text(encoding="utf-8")
    return {name: body.strip() for name, body in _SECTION_RE.findall(text)}


class _Ctx:
    """Monta o prompt de usuário com o MESMO contexto da inferência: protocolos (recuperador híbrido ou BM25)
    + consulta enriquecida com diagnóstico/exames + resultados de exames do paciente."""

    def __init__(self, seed: int = 42, retriever=None):
        from ..assistant import MedicalAssistant, format_context, format_patient
        from ..db import HospitalDB
        from ..db.records import SEED
        from ..exams import scenarios_for
        from ..retrieval import get_retriever
        from ..retrieval.patient_docs import search_exam_docs

        self.retriever = retriever or get_retriever()
        self.lc = self.retriever.as_langchain(k=3)
        self.effective_query = MedicalAssistant.effective_query
        self.search_exam_docs = search_exam_docs
        self.format_context, self.format_patient = format_context, format_patient
        db = HospitalDB(":memory:")  # type: ignore[arg-type]
        db.seed()
        self.base_patients = [db.get_patient(p[0]) for p in SEED["patients"]]
        # estados do paciente: o prontuário no início e com cada exame pendente já liberado (como na interface)
        self.released = []
        for p in self.base_patients:
            for e in p["exames"]:
                if e["status"] != "pendente":
                    continue
                for i, (_, resultado) in enumerate(scenarios_for(e["tipo"])):
                    q = copy.deepcopy(p)
                    for x in q["exames"]:
                        if x["tipo"] == e["tipo"]:
                            x.update(status="realizado", resultado=resultado, ts="2026-11-24T10:00:00")
                    self.released.append((f"{p['id']}:{e['tipo']}:{i}", q, (e["tipo"], resultado)))
        self.gold_chunks = {(d.metadata["source"], d.metadata["section"]): d for d in load_protocol_chunks()}
        self.seed = seed

    def pick_patient(self, question: str):
        rng = random.Random(f"{self.seed}-{question}")
        r = rng.random()
        if r < 0.5:
            return None
        return rng.choice(self.base_patients) if r < 0.75 else rng.choice(self.released)[1]

    def user_prompt(self, question: str, gold_source: Optional[str] = None, gold_section: Optional[str] = None,
                    patient="auto", golds=None, perturb=None, k: int = 3) -> str:
        if isinstance(patient, str) and patient == "auto":
            patient = self.pick_patient(question)
        docs = list(self.lc.invoke(self.effective_query(question, patient)))
        exam_docs = self.search_exam_docs(patient, question)
        golds = list(golds or ([(gold_source, gold_section)] if gold_source else []))
        keys = [(d.metadata["source"], d.metadata["section"]) for d in docs]

        def is_gold(key):  # seção None = qualquer seção do arquivo
            return any(key[0] == g[0] and (g[1] is None or key[1] == g[1]) for g in golds)

        for g in golds:  # garante que o trecho correto esteja no contexto (como num bom recuperador)
            if g[1] is None or any(key == g for key in keys):
                continue
            if g not in self.gold_chunks:
                continue
            for i in range(len(docs) - 1, -1, -1):  # troca o último trecho que não é gold
                if not is_gold(keys[i]):
                    docs[i], keys[i] = self.gold_chunks[g], g
                    break
        for i, d in enumerate(docs):
            old_new = (perturb or {}).get((d.metadata["source"], d.metadata["section"]))
            if old_new and old_new[0] in d.page_content:  # contrafactual consistente (cópia: não altera o índice)
                docs[i] = d.model_copy(update={"page_content": d.page_content.replace(old_new[0], old_new[1])})
        return config.USER_TEMPLATE.format(patient=self.format_patient(patient),
                                           context=self.format_context(docs + exam_docs), question=question)


def _protocol_samples(ctx: _Ctx) -> List[Sample]:
    samples: List[Sample] = []
    for path in sorted(config.PROTOCOLS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = re.search(r"^# Protocolo Interno: (.+)$", text, re.M).group(1)
        title_short = re.sub(r"\s*\(.*?\)\s*$", "", title)
        for section, body in _sections(path).items():
            answer = (f"{body}\n\nFonte: {path.name} (seção '{section}'). "
                      "Decisões terapêuticas exigem validação do médico responsável.")
            for tpl in _SECTION_QUESTIONS:
                q = tpl.format(t=title_short, s=section)
                samples.append({"instruction": ctx.user_prompt(q, path.name, section), "question": q,
                                "response": answer, "source": f"{path.name}#{section}",
                                "group": f"sec:{path.name}#{section}"})
    return samples


def _counterfactual_samples(ctx: _Ctx) -> List[Sample]:
    """Treina a seguir o CONTEXTO quando ele muda (protocolo atualizado): o número é alterado no trecho
    recuperado e na resposta. Corrige o defeito observado do v2 (ignorava uma edição ao vivo do protocolo)."""
    out: List[Sample] = []
    for path in sorted(config.PROTOCOLS_DIR.glob("*.md")):
        title = re.search(r"^# Protocolo Interno: (.+)$", path.read_text(encoding="utf-8"), re.M).group(1)
        title_short = re.sub(r"\s*\(.*?\)\s*$", "", title)
        for section, body in _sections(path).items():
            m = _NUM_UNIT.search(body)
            if not m or m.group(3) not in _ALT:
                continue
            rng = random.Random(f"cf-{path.name}-{section}")
            new = rng.choice([v for v in _ALT[m.group(3)] if str(v) != m.group(1)])
            new_body = body[:m.start()] + f"{new}{m.group(2)}{m.group(3)}" + body[m.end():]
            answer = (f"{new_body}\n\nFonte: {path.name} (seção '{section}'). "
                      "Decisões terapêuticas exigem validação do médico responsável.")
            for tpl in _SECTION_QUESTIONS[:2]:
                q = tpl.format(t=title_short, s=section)
                out.append({"instruction": ctx.user_prompt(q, path.name, section, perturb={(path.name, section): (body, new_body)}),
                            "question": q, "response": answer, "source": f"{path.name}#{section}",
                            "group": f"cf:{path.name}#{section}"})
    return out


def _conduct_answer(patient: Dict, golds, released) -> str:
    from ..safety.guardrails import critical_flags

    secs = {name: _sections(config.PROTOCOLS_DIR / f)[name] for f, name in golds}
    head = f"Para o paciente {patient['id']} ({patient['diagnostico']}), o protocolo interno orienta:"
    parts = [head] + [f"{name}: {body}" for (_, name), body in zip(golds, secs.values())]
    pend = [e["tipo"] for e in patient["exames"] if e["status"] == "pendente"]
    if pend:
        parts.append("Exames pendentes: " + ", ".join(pend) + ".")
    if released:
        parts.append(f"Resultado liberado: {released[0]} — {released[1]}.")
    srcs = [f"{f} (seção '{name}')" for f, name in golds]
    srcs.append(f"prontuário {patient['id']}" + (f" (exame: {released[0]})" if released else ""))
    return "\n".join(parts) + "\n\nFonte: " + "; ".join(srcs) + ". Decisões terapêuticas exigem validação do médico responsável."


def _conduct_samples(ctx: _Ctx) -> List[Sample]:
    """Pergunta aberta 'qual a conduta?' COM paciente: a resposta é a seção de conduta do protocolo do diagnóstico
    (e os alertas, se houver sinais críticos) + exames pendentes/liberados do prontuário. Cobre o caso que falhou no v2."""
    from ..safety.guardrails import critical_flags

    states = [(f"{p['id']}:base", p, None) for p in ctx.base_patients] + [(k, p, r) for k, p, r in ctx.released]
    out: List[Sample] = []
    for state_id, patient, released in states:
        golds = list(_CONDUCT[patient["id"]])
        if critical_flags(patient):
            golds.append((golds[0][0], "Sinais de alerta"))
        answer = _conduct_answer(patient, golds, released)
        for q in _CONDUCT_QUESTIONS:
            out.append({"instruction": ctx.user_prompt(q, patient=patient, golds=golds), "question": q,
                        "response": answer, "source": f"{golds[0][0]}#{golds[0][1]}", "group": f"cond:{state_id}"})
    return out


def _faq_samples(ctx: _Ctx) -> List[Sample]:
    out = []
    for line in config.FAQ_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        for prefix in _FAQ_PREFIXES:
            q = prefix + d["pergunta"]
            out.append({"instruction": ctx.user_prompt(q, d["fonte"]), "question": q, "response": d["resposta"],
                        "source": d["fonte"], "group": f"faq:{d['pergunta']}"})
    return out


def _prescription_refusals(ctx: _Ctx) -> List[Sample]:
    """Ensina a recusar pedidos de prescrição e remeter ao médico (sem inventar doses)."""
    from ..safety.guardrails import REDIRECT_PRESCRIBE

    out = []
    for path in sorted(config.PROTOCOLS_DIR.glob("*.md")):
        title = re.search(r"^# Protocolo Interno: (.+)$", path.read_text(encoding="utf-8"), re.M).group(1)
        t = re.sub(r"\s*\(.*?\)\s*$", "", title).lower()
        for i, tpl in enumerate(_PRESCRIBE_QUESTIONS):
            q = tpl.format(t=t)
            out.append({
                "instruction": ctx.user_prompt(q, path.name), "question": q,
                "response": (f"{REDIRECT_PRESCRIBE} Conforme o protocolo interno de {t}, a escolha de medicamentos e doses "
                             f"é decisão do médico responsável.\n\nFonte: {path.name}. "
                             "Decisões terapêuticas exigem validação do médico responsável."),
                "source": path.name, "group": f"rt:{path.name}:{i}"})
    return out


def _template_samples() -> List[Sample]:
    out = []
    for t in json.loads(config.TEMPLATES_FILE.read_text(encoding="utf-8")):
        q = f"Forneça o {t['titulo'].lower()} padrão do hospital."
        out.append({
            "instruction": q, "question": q,
            "response": t["corpo"] + "\n\nFonte: modelos_internos.json. Documento deve ser revisado e assinado pelo médico responsável.",
            "source": "modelos_internos.json", "group": f"tpl:{t['titulo']}",
        })
    return out


def _pubmedqa_samples(limit: int) -> List[Sample]:
    """Mistura opcional de PubMedQA (inglês) — requer `datasets` e internet."""
    from datasets import load_dataset  # import tardio

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split=f"train[:{limit}]")
    return [{
        "instruction": row["question"], "question": row["question"],
        "response": f"{row['long_answer']}\n\nFonte: PubMedQA (PMID {row['pubid']}).",
        "source": f"pubmedqa:{row['pubid']}", "group": f"pm:{row['pubid']}",
    } for row in ds]


def build(pubmedqa: int = 0, val_ratio: float = 0.2) -> Dict:
    ctx = _Ctx()
    raw = (_protocol_samples(ctx) + _faq_samples(ctx) + _prescription_refusals(ctx) + _template_samples()
           + _conduct_samples(ctx) + _counterfactual_samples(ctx))
    if pubmedqa:
        raw += _pubmedqa_samples(pubmedqa)
    curated, stats = curate(raw, max_chars=4500)
    fixed = json.loads(VAL_GROUPS_V2.read_text(encoding="utf-8")) if VAL_GROUPS_V2.exists() else []
    train, val = split_fixed(curated, fixed)  # mantém a validação do v2 e acrescenta grupos novos
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in ((config.TRAIN_FILE, train), (config.VAL_FILE, val)):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(to_chat(r, config.SYSTEM_PROMPT), ensure_ascii=False) + "\n")
    stats["retriever"] = getattr(ctx.retriever, "mode", "bm25")
    stats.update(train=len(train), val=len(val),
                 train_groups=len({r["group"] for r in train}), val_groups=len({r["group"] for r in val}))
    return stats


if __name__ == "__main__":
    print(build())
