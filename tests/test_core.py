import json

import pytest

from medassist import config
from medassist.data.anonymize import anonymize_text, contains_pii
from medassist.data.preprocess import curate
from medassist.retrieval import ProtocolRetriever
from medassist.safety import check_input, critical_flags, enforce_output


def test_anonymize_removes_identifiers():
    t = "Paciente João da Silva, CPF 123.456.789-09, tel (11) 98888-7777, email a@b.com, nasc 01/02/1980"
    out = anonymize_text(t)
    for leaked in ["João", "123.456", "98888", "a@b.com", "01/02/1980"]:
        assert leaked not in out
    assert not contains_pii(out)


def test_curate_dedup_and_short():
    s = [{"instruction": "Pergunta longa o bastante?", "response": "Resposta suficientemente longa aqui."}] * 2
    s.append({"instruction": "x", "response": "y"})
    out, stats = curate(s)
    assert len(out) == 1 and stats["duplicate"] == 1 and stats["too_short"] == 1


def test_retriever_finds_right_protocol():
    r = ProtocolRetriever()
    top = r.search("Em quanto tempo fazer ECG na dor torácica?", k=1)[0]
    assert top.metadata["source"] == "dor_toracica.md"
    assert r.search("receita de bolo de chocolate") == []


def test_guardrails():
    assert check_input("Prescreva amoxicilina")[0]
    assert not check_input("Qual o critério de sepse?")[0]
    out = enforce_output("Administre 500 mg agora.", ["sepse.md"])
    assert out["report"]["prescriptive_blocked"] and "500 mg" not in out["answer"]
    assert "validação do médico" in out["answer"]
    assert enforce_output("qualquer coisa", [])["report"]["refused"]


def test_critical_flags():
    assert critical_flags({"sinais_vitais": {"spo2": 85, "pam": 60, "fr": 20, "fc": 90}}) != []
    assert critical_flags({"sinais_vitais": {"spo2": 98, "pam": 90, "fr": 16, "fc": 80}}) == []


def test_ask_has_sources_and_audit(assistant):
    out = assistant.ask("Quais critérios de triagem para sepse?", "P001")
    assert out["sources"] and "Fontes:" in out["answer"]
    log = (config.LOG_DIR / "audit.jsonl").read_text().splitlines()
    events = [json.loads(l)["event"] for l in log]
    assert {"question_received", "protocols_retrieved", "answer_generated"} <= set(events)
    assert "João" not in "".join(log)


def test_ask_prescription_request_is_redirected(assistant):
    out = assistant.ask("Prescreva amoxicilina 500 mg para pneumonia", "P003")
    assert out["validation"]["redirected"] and "500 mg" not in out["answer"]


def test_human_validation_required(db):
    sid = db.add_suggestion("P001", "x", ["sepse.md"], "t1")
    assert db.suggestions("P001")[0]["status"] == "aguardando_validacao"
    with pytest.raises(PermissionError):
        db.review_suggestion(sid, "  ", True)
    assert db.review_suggestion(sid, "CRM-SP 123", True)["status"] == "aprovada"


def test_workflow(assistant):
    pytest.importorskip("langgraph")
    from medassist.graph import run_workflow
    out = run_workflow(assistant, "P001")
    assert out["status"] == "aguardando_validacao"
    assert any("CRÍTICOS" in a for a in out["alerts"])  # SpO2 89, PAM 62
    assert assistant.db.suggestions("P001")[0]["status"] == "aguardando_validacao"
    assert run_workflow(assistant, "P999")["status"] == "paciente_nao_encontrado"


def _build_tmp(tmp_path, monkeypatch):
    from medassist.data import build_dataset
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(config, "TRAIN_FILE", tmp_path / "train.jsonl")
    monkeypatch.setattr(config, "VAL_FILE", tmp_path / "val.jsonl")
    return build_dataset.build()


def _rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_build_dataset(tmp_path, monkeypatch):
    stats = _build_tmp(tmp_path, monkeypatch)
    assert stats["train"] > 50 and stats["val"] >= 5 and stats["pii_left"] == 0


def test_no_group_leakage_between_train_and_val(tmp_path, monkeypatch):
    _build_tmp(tmp_path, monkeypatch)
    tr = {r["group"] for r in _rows(config.TRAIN_FILE)}
    va = {r["group"] for r in _rows(config.VAL_FILE)}
    assert tr and va and not (tr & va)


def test_training_prompt_matches_inference_prompt(tmp_path, monkeypatch):
    """O modelo deve ser treinado exatamente no formato que o assistente usa na inferência."""
    import re
    from medassist.assistant import PROMPT
    _build_tmp(tmp_path, monkeypatch)
    for r in _rows(config.TRAIN_FILE)[:20]:
        user = r["messages"][1]["content"]
        m = re.search(r"PACIENTE:\n(.*?)\n\nCONTEXTO DE PROTOCOLOS:\n(.*?)\n\nPERGUNTA: (.*)", user, re.S)
        if not m:  # modelos de laudo/receita não usam contexto
            continue
        rendered = PROMPT.format(patient=m.group(1), context=m.group(2), question=m.group(3))
        expected = config.SYSTEM_PROMPT + "\n\n" + user + "\n\nRESPOSTA:"
        assert rendered == expected


def test_retriever_is_langchain_retriever():
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    lc = ProtocolRetriever().as_langchain(k=2)
    assert isinstance(lc, BaseRetriever)
    docs = lc.invoke("Em quanto tempo fazer ECG na dor torácica?")
    assert docs and isinstance(docs[0], Document) and len(docs) <= 2
    assert docs[0].metadata["source"] == "dor_toracica.md"


def test_tools_are_closed_set_and_cannot_approve(assistant):
    tools = assistant.tools_by_name
    assert set(tools) == {"consultar_paciente", "listar_exames_pendentes", "buscar_protocolo",
                          "emitir_alerta", "registrar_sugestao"}
    assert not any(w in n for n in tools for w in ("aprov", "prescrev", "review"))
    # a ferramenta só cria sugestão pendente, nunca aprovada
    sid = json.loads(tools["registrar_sugestao"].invoke(
        {"patient_id": "P001", "texto": "x", "fontes": ["sepse.md"], "trace_id": "t"}))["suggestion_id"]
    assert [s for s in assistant.db.suggestions() if s["id"] == sid][0]["status"] == "aguardando_validacao"
    assert "erro" in json.loads(tools["emitir_alerta"].invoke(
        {"patient_id": "P001", "nivel": "banana", "mensagem": "m", "trace_id": "t"}))


def test_workflow_uses_langchain_tools(assistant):
    pytest.importorskip("langgraph")
    from medassist.graph import run_workflow
    run_workflow(assistant, "P001")
    events = [json.loads(l) for l in (config.LOG_DIR / "audit.jsonl").read_text().splitlines()]
    used = {e["tool"] for e in events if e["event"] == "wf_tool_call"}
    assert used == {"consultar_paciente", "listar_exames_pendentes", "emitir_alerta", "registrar_sugestao"}


def test_run_config_reaches_langchain_callbacks_and_has_no_patient_id():
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables import RunnableLambda
    from medassist.observability import run_config

    seen = {}

    class H(BaseCallbackHandler):
        def on_chain_start(self, serialized, inputs, **kw):
            seen.update(kw.get("metadata") or {}); seen["tags"] = kw.get("tags")

    cfg = run_config("abc123", "medassist.ask")
    assert "patient_id" not in json.dumps(cfg)  # nada identificável vai ao LangSmith
    RunnableLambda(lambda x: x).invoke(1, config={**cfg, "callbacks": [H()]})
    assert seen["trace_id"] == "abc123" and "medassist" in seen["tags"]


def test_langsmith_is_off_by_default(monkeypatch):
    from medassist.observability import langsmith_enabled
    for k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(k, raising=False)
    assert not langsmith_enabled()
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert langsmith_enabled()


def test_audit_read_events_filters_by_trace(assistant):
    a = assistant.ask("Quais critérios de triagem para sepse?", "P001", trace_id="trace-a")
    assistant.ask("Em quanto tempo fazer ECG?", "P002", trace_id="trace-b")
    from medassist import audit
    ev = audit.read_events("trace-a")
    assert ev and all(e["trace_id"] == "trace-a" for e in ev)
    assert any(e["event"] == "question_received" and e["langsmith"] is False for e in ev)


# ---------------- exames simulados entrando no RAG ----------------
def test_release_exam_updates_record_and_alerts(db):
    from medassist.exams import release_exam
    assert any(e["tipo"] == "lactato" for e in db.pending_exams("P001"))
    res = release_exam(db, "P001", "lactato", "lactato 4,8 mmol/L", "t1")
    assert res[0] == "critico"
    assert not any(e["tipo"] == "lactato" for e in db.pending_exams("P001"))
    assert any("lactato" in a["mensagem"].lower() and a["nivel"] == "critico" for a in db.alerts("P001"))
    with pytest.raises(ValueError):  # já liberado: não pode ser liberado de novo
        release_exam(db, "P001", "lactato", "lactato 1,0 mmol/L", "t2")


def test_normal_result_does_not_alert(db):
    from medassist.exams import release_exam
    assert release_exam(db, "P001", "lactato", "lactato 1,2 mmol/L", "t") is None
    assert not [a for a in db.alerts("P001") if "lactato" in a["mensagem"].lower()]


def test_alert_is_idempotent(db):
    a = db.add_alert("P001", "critico", "msg", "t1"); b = db.add_alert("P001", "critico", "msg", "t2")
    assert a == b and len(db.alerts("P001")) == 1


def test_released_exam_enters_answer_sources_and_retrieval(assistant):
    from medassist.exams import release_exam
    release_exam(assistant.db, "P001", "lactato", "lactato 4,8 mmol/L", "t")
    out = assistant.ask("Qual a conduta para este paciente?", "P001")
    assert any(s.startswith("prontuário P001") and "lactato" in s for s in out["sources"])
    assert "4,8" in out["answer"]  # o resultado novo aparece na resposta (modo extrativo)
    # o resultado também entra na CONSULTA: "Sinais de alerta" da sepse (lactato >4) é recuperada
    assert any("Sinais de alerta" in s and "sepse" in s for s in out["sources"])


def test_exam_docs_never_leak_between_patients(assistant):
    from medassist.exams import release_exam
    release_exam(assistant.db, "P001", "lactato", "lactato 4,8 mmol/L", "t")
    release_exam(assistant.db, "P002", "troponina", "troponina em ascensão: 0,9 ng/mL", "t")
    o2 = assistant.ask("Qual a conduta para este paciente?", "P002")
    assert "4,8" not in o2["answer"] and not any("P001" in s for s in o2["sources"])
    o1 = assistant.ask("Qual a conduta para este paciente?", "P001")
    assert "0,9" not in o1["answer"] and not any("P002" in s for s in o1["sources"])


def test_no_exam_docs_without_patient(assistant):
    out = assistant.ask("Quais critérios de triagem para sepse?")
    assert not any(s.startswith("prontuário") for s in out["sources"])


def test_critical_exam_result_triggers_workflow_critical_alert(assistant):
    pytest.importorskip("langgraph")
    from medassist.exams import release_exam
    from medassist.graph import run_workflow
    release_exam(assistant.db, "P002", "troponina", "troponina em ascensão: 0,9 ng/mL", "t")
    out = run_workflow(assistant, "P002")
    assert any("CRÍTICOS" in a and "troponina" in a.lower() for a in out["alerts"])
    n = len(assistant.db.alerts("P002")); run_workflow(assistant, "P002")
    assert len(assistant.db.alerts("P002")) == n  # reexecutar não duplica alertas


def test_timeline_orders_events(db):
    from medassist.exams import release_exam
    release_exam(db, "P001", "lactato", "lactato 4,8 mmol/L", "t")
    tl = db.timeline("P001")
    assert tl and tl[0]["ts"] >= tl[-1]["ts"] and any(e["tipo"] == "exame" for e in tl)


def test_assistant_has_no_tool_to_release_exams(assistant):
    assert not any("exam" in n and ("liber" in n or "release" in n) for n in assistant.tools_by_name)


# ---------------- raio-X, comparação, atualização ao vivo, fundamentação ----------------
class _FixedLLM:
    """LLM falso que devolve sempre o mesmo texto (para simular uma resposta errada)."""
    @staticmethod
    def make(text):
        from langchain_core.language_models.llms import LLM

        class Fixed(LLM):
            fixed: str = ""

            @property
            def _llm_type(self):
                return "fixed"

            def _call(self, prompt, stop=None, run_manager=None, **kw):
                return self.fixed
        return Fixed(fixed=text)


def test_grounding_flags_wrong_number_and_accepts_literal():
    from medassist.safety import check_grounding
    ctx = ["Realizar eletrocardiograma de 12 derivações em até 10 minutos da chegada."]
    bad = check_grounding("O ECG deve ser feito em até 30 minutos da chegada.", ctx)
    assert not bad["ok"] and "30" in bad["unsupported_numbers"]
    good = check_grounding("Realizar eletrocardiograma de 12 derivações em até 10 minutos da chegada.", ctx)
    assert good["ok"] and not good["unsupported_numbers"]
    assert check_grounding("Leucócitos 17.500 no hemograma.", ["hemograma: leucócitos 17500"])["ok"]  # milhar normalizado


def test_wrong_number_gets_warning_and_literal_excerpt(db):
    from medassist.assistant import MedicalAssistant
    a = MedicalAssistant(db=db, llm=_FixedLLM.make("O ECG deve ser feito em até 30 minutos da chegada ao serviço."))
    out = a.ask("Em quanto tempo devo fazer o eletrocardiograma na dor torácica?", "P002")
    assert out["grounding"]["ok"] is False and out["validation"]["grounding_ok"] is False
    assert out["answer"].startswith("⚠️") and "30" in out["answer"].split("\n\n")[0]
    assert "Trecho literal" in out["answer"] and "10 minutos" in out["answer"]
    assert "30 minutos" in out["raw_answer"] and "Atenção:" not in out["answer_core"]  # o núcleo fica intacto (avaliação)


def test_grounded_answer_has_no_warning(assistant):
    out = assistant.ask("Em quanto tempo devo fazer o eletrocardiograma na dor torácica?", "P002")
    assert out["grounding"]["ok"] and not out["answer"].startswith("⚠️")


def test_ask_exposes_rag_xray(assistant):
    out = assistant.ask("Qual a conduta para este paciente?", "P001")
    assert "sepse" in out["query"].lower() or "sepse" in out["query"]  # diagnóstico entra na consulta
    assert out["retrieved"] and {"tipo", "fonte", "secao", "score", "texto"} <= set(out["retrieved"][0])
    assert "CONTEXTO DE PROTOCOLOS" in out["prompt"] and out["retrieved"][0]["texto"] in out["prompt"]


def test_compare_returns_three_variants(assistant):
    cmp = assistant.compare("Quando devo acionar a UTI em um paciente séptico?", "P001")
    assert {"com_rag", "sem_rag", "base_com_rag", "retrieved"} <= set(cmp)
    for k in ("com_rag", "sem_rag", "base_com_rag"):
        assert "text" in cmp[k] and "ok" in cmp[k]["grounding"]


def test_compare_censors_prescriptions(db):
    from medassist.assistant import MedicalAssistant
    a = MedicalAssistant(db=db, llm=_FixedLLM.make("Administre amoxicilina 500 mg de 8/8h agora."))
    cmp = a.compare("Qual antibiótico para pneumonia?", "P003")
    assert all("500 mg" not in cmp[k]["text"] for k in ("com_rag", "sem_rag", "base_com_rag"))


def test_reindex_protocols_updates_answers_without_retraining(assistant):
    from medassist.retrieval.protocols import load_protocol_texts
    texts = load_protocol_texts()
    edited = texts["dor_toracica.md"].replace("em até 10 minutos", "em até 5 minutos")
    assert edited != texts["dor_toracica.md"]
    before = assistant.ask("Em quanto tempo devo fazer o eletrocardiograma na dor torácica?")
    assert any("10 minutos" in r["texto"] for r in before["retrieved"])
    assistant.reindex_protocols({"dor_toracica.md": edited})
    after = assistant.ask("Em quanto tempo devo fazer o eletrocardiograma na dor torácica?")
    assert any("5 minutos" in r["texto"] for r in after["retrieved"])
    assert not any("10 minutos" in r["texto"] for r in after["retrieved"])
    assistant.reindex_protocols({})  # restaura os originais
    assert any("10 minutos" in r["texto"] for r in assistant.ask("Em quanto tempo devo fazer o eletrocardiograma na dor torácica?")["retrieved"])


def test_reindex_rejects_invalid_protocol(assistant):
    with pytest.raises(ValueError):
        assistant.reindex_protocols({"x.md": "texto sem título nem seções"})


def test_grounding_ignores_timestamps_in_context():
    from medassist.safety import check_grounding
    ctx = ["Exame ECG 12 derivações (resultado em 2026-11-13T09:15): sem supra de ST", "Realizar ECG em até 10 minutos da chegada."]
    g = check_grounding("O ECG deve ser feito no intervalo de 10 a 15 minutos da chegada.", ctx)
    assert "15" in g["unsupported_numbers"] and "10" not in g["unsupported_numbers"]


def test_grounding_ignores_safety_disclaimer_but_not_clinical_claims():
    from medassist.safety import check_grounding
    ctx = ["Avaliação inicial: Realizar eletrocardiograma de 12 derivações em até 10 minutos da chegada."]
    ans = ("Realizar eletrocardiograma de 12 derivações em até 10 minutos da chegada. "
           "Decisões terapêuticas exigem validação do médico responsável.")
    assert check_grounding(ans, ctx)["ok"]
    assert not check_grounding(ans, ctx, ignore_disclaimers=False)["ok"]  # comportamento antigo
    bad = "Administrar aspirina imediatamente. Decisões terapêuticas exigem validação do médico responsável."
    assert not check_grounding(bad, ctx)["ok"]  # afirmação clínica sem apoio continua sinalizada
    assert not check_grounding("Validação do médico em 30 minutos.", ctx)["ok"]  # número nunca é ignorado


def test_patient_context_does_not_drown_the_question(assistant):
    """Com P001 (sepse) selecionado, "quando acionar a UTI?" precisa trazer a seção "Sinais de alerta"."""
    p = assistant.db.get_patient("P001")
    docs, _ = assistant.build_context("Quando devo acionar a UTI em um paciente séptico?", p)
    assert any(d.metadata["source"] == "sepse.md" and d.metadata["section"] == "Sinais de alerta" for d in docs)


def test_grounding_accepts_copied_timestamps_and_mixed_disclaimer_with_source():
    from medassist.safety import check_grounding
    ctx = ["Exame radiografia de tórax (resultado em 2026-11-13T07:50): infiltrado em base direita.",
           "Protocolo Interno: Pneumonia Adquirida na Comunidade (SINTÉTICO — uso educacional) — Exames: ureia."]
    assert check_grounding("Exame radiografia de tórax (resultado em 2026-11-13T07:50): infiltrado em base direita.", ctx)["ok"]
    assert check_grounding("Apresente apenas sugestões que dependam de validação do médico responsável "
                           "(protocolo interno 'pneumonia.md' — Sintético — uso educacional).", ctx)["ok"]
    assert not check_grounding("Infiltrado em base direita em 2026-11-13, repetir em 48 horas.", ctx)["ok"]  # 48 não está no contexto
