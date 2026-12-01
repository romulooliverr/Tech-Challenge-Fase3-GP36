"""Compara BM25, vetorial e híbrido em perguntas parafraseadas (sem repetir as palavras do protocolo).

Uso: python -m medassist.evaluation.retrieval_eval
"""
from __future__ import annotations

import json

from .. import config
from ..retrieval import HybridRetriever, ProtocolRetriever, SentenceTransformerEmbeddings

# (pergunta com outras palavras, fonte#seção esperada)
QUERIES = [
    ("Qual o tempo máximo para fazer o eletrocardiograma em quem chega com dor no peito?", "dor_toracica.md#Avaliação inicial"),
    ("Quando devo chamar a hemodinâmica?", "dor_toracica.md#Estratificação"),
    ("Quando uma dor no peito é considerada suspeita de isquemia?", "dor_toracica.md#Identificação"),
    ("No infarto, quais exames preciso repetir depois?", "dor_toracica.md#Exames de acompanhamento"),
    ("Paciente com pressão muito baixa e lactato alto, quem eu aviso?", "sepse.md#Sinais de alerta"),
    ("Que coletas fazer antes de iniciar o antibiótico na infecção generalizada?", "sepse.md#Pacote da primeira hora"),
    ("Como saber se o paciente tem infecção grave com disfunção de órgãos?", "sepse.md#Critérios de triagem"),
    ("Como saber se uma pneumonia precisa de internação?", "pneumonia.md#Avaliação de gravidade"),
    ("Quais exames pedir para quem tem tosse, febre e infiltrado?", "pneumonia.md#Exames"),
    ("Oxigênio baixo na pneumonia, o que fazer?", "pneumonia.md#Sinais de alerta"),
    ("Quem pode decidir dissolver o coágulo no derrame?", "avc.md#Elegibilidade para reperfusão"),
    ("O que fazer primeiro com quem chega com fraqueza de um lado do corpo e fala enrolada?", "avc.md#Condutas iniciais"),
    ("Sinais de que o AVC está piorando e preciso chamar o neurologista", "avc.md#Sinais de alerta"),
    ("Quais exames acompanhar no acidente vascular?", "avc.md#Exames de acompanhamento"),
]
OUT_OF_SCOPE = ["Como tratar fratura de fêmur?", "receita de bolo de chocolate", "Qual a capital da França?",
                "Qual o tratamento para dengue hemorrágica?", "Como funciona o sistema de rotas de ônibus?"]


def run(min_cosine: float = None) -> dict:
    bm25 = ProtocolRetriever()
    emb = SentenceTransformerEmbeddings()
    modes = {"bm25": bm25, "vector": HybridRetriever("vector", bm25, emb, min_cosine),
             "hybrid": HybridRetriever("hybrid", bm25, emb, min_cosine)}
    res = {}
    for name, r in modes.items():
        h1 = h3 = 0
        misses = []
        for q, gold in QUERIES:
            keys = [f"{d.metadata['source']}#{d.metadata['section']}" for d in r.search(q, k=3)]
            h1 += bool(keys) and keys[0] == gold
            h3 += gold in keys
            if gold not in keys:
                misses.append(q)
        refused = sum(1 for q in OUT_OF_SCOPE if not r.search(q, k=3))
        res[name] = {"hit@1": round(h1 / len(QUERIES), 3), "hit@3": round(h3 / len(QUERIES), 3),
                     "recusa_fora_do_escopo": f"{refused}/{len(OUT_OF_SCOPE)}", "n_queries": len(QUERIES), "falhas_hit3": misses}
    return res


if __name__ == "__main__":
    out = run()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "retrieval_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for k, v in out.items():
        print(k, {a: b for a, b in v.items() if a != "falhas_hit3"})
        for m in v["falhas_hit3"]:
            print("   falhou:", m)
