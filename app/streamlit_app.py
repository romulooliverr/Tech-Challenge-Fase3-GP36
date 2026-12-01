"""Interface web do MedAssist.  Uso:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist import audit, config  # noqa: E402
from medassist.assistant import MedicalAssistant  # noqa: E402
from medassist.db import HospitalDB  # noqa: E402
from medassist.db.records import SEED  # noqa: E402
from medassist.exams import release_exam, scenarios_for  # noqa: E402
from medassist.graph import build_workflow, run_workflow  # noqa: E402
from medassist import observability  # noqa: E402
from medassist.llm import get_llm, ollama_has, ollama_models  # noqa: E402
from medassist.observability import langsmith_enabled  # noqa: E402
from medassist.retrieval import get_retriever  # noqa: E402
from medassist.retrieval.protocols import chunks_from_text, load_protocol_texts  # noqa: E402

st.set_page_config(page_title="MedAssist", page_icon="🩺", layout="wide")

HAS_ADAPTER = (config.ADAPTER_DIR / "adapter_config.json").exists()

# nó do LangGraph -> evento de auditoria que prova a execução
NODE_EVENT = {"load_patient": "wf_load_patient", "check_pending": "wf_pending_exams", "assess_critical": "wf_critical_flags",
              "retrieve": "wf_retrieve", "generate": "wf_generate", "guardrails": "wf_guardrails",
              "emit_alerts": "wf_alerts", "human_review": "wf_awaiting_human_validation", "not_found": "wf_patient_not_found"}


@st.cache_resource
def get_db() -> HospitalDB:
    db = HospitalDB()
    if not db.get_patient("P001"):
        db.seed()
    return db


@st.cache_resource(show_spinner="Carregando índices de recuperação...")
def get_shared_retriever():
    return get_retriever()


@st.cache_resource(show_spinner="Carregando o modelo (pode levar ~15 s)...")
def get_assistant(backend: str, ollama_base: str = None) -> MedicalAssistant:
    llm = get_llm(backend, base_model=ollama_base) if backend == "ollama" else get_llm(backend)
    return MedicalAssistant(db=get_db(), llm=llm, retriever=get_shared_retriever())


@st.cache_data(ttl=15, show_spinner=False)
def list_ollama():
    try:
        return ollama_models(config.OLLAMA_BASE_URL), None
    except Exception as e:  # noqa: BLE001
        return [], f"{type(e).__name__}: {e}"


def choose_backend():
    """Motor de resposta. Preferência: modelo fine-tunado no Ollama > transformers+LoRA > extrativo."""
    models, err = list_ollama()
    has_ft = ollama_has(config.OLLAMA_MODEL, models)
    options = {}
    if has_ft:
        options["ollama"] = f"Ollama · {config.OLLAMA_MODEL} (fine-tunado)"
    if HAS_ADAPTER:
        options["hf"] = f"Transformers · {config.base_model_for_adapter().split('/')[-1]} + LoRA"
    options["extractive"] = "Extrativo (sem LLM — reserva)"
    pref = config.LLM_BACKEND if config.LLM_BACKEND in options else next(iter(options))
    backend = st.selectbox("Motor de resposta", list(options), index=list(options).index(pref), format_func=options.get)
    if err:
        st.caption("🔌 Ollama fora do ar (abra o app do Ollama ou rode `ollama serve`).")
    elif not has_ft:
        st.caption(f"ℹ️ Modelo `{config.OLLAMA_MODEL}` não está no Ollama — importe o treino do Colab com "
                   "`./scripts/importar_modelo_colab.sh`.")
    ollama_base = config.OLLAMA_BASE_MODEL if ollama_has(config.OLLAMA_BASE_MODEL, models) else None
    if backend == "ollama" and not ollama_base:
        st.caption(f"ℹ️ Para comparar com o modelo base: `ollama pull {config.OLLAMA_BASE_MODEL}`.")
    if backend == "extractive":
        st.warning("Modo extrativo: respostas montadas com trechos do contexto, sem LLM.")
    return backend, ollama_base


def langsmith_panel():
    """Campo da API key do LangSmith (fica na sessão; 'Salvar no .env' persiste localmente)."""
    ss, cur = st.session_state, observability.settings()
    ss.setdefault("ls_key", cur.api_key)
    ss.setdefault("ls_project", cur.project)
    ss.setdefault("ls_endpoint", cur.endpoint)
    ss.setdefault("ls_enabled", True)
    with st.expander("📈 LangSmith (logs / traces)", expanded=not cur.active):
        st.text_input("API key do LangSmith", key="ls_key", type="password", placeholder="lsv2_pt_…",
                      help="smith.langchain.com → Settings → API Keys. Nunca é gravada no log de auditoria.")
        st.text_input("Projeto", key="ls_project")
        st.text_input("Endpoint", key="ls_endpoint",
                      help="EUA: https://api.smith.langchain.com · UE: https://eu.api.smith.langchain.com")
        st.toggle("Enviar traces", key="ls_enabled")
        observability.configure(ss.ls_key, ss.ls_project, ss.ls_endpoint, ss.ls_enabled)
        c1, c2 = st.columns(2)
        if c1.button("Testar", width="stretch"):
            ok, msg = observability.test_connection()
            (st.success if ok else st.error)(msg)
        if c2.button("Salvar no .env", width="stretch", disabled=not ss.ls_key.strip()):
            observability.save_to_env({"LANGSMITH_API_KEY": ss.ls_key.strip(), "LANGSMITH_PROJECT": ss.ls_project,
                                       "LANGSMITH_ENDPOINT": ss.ls_endpoint})
            st.success("Salvo em .env (fora do git).")
        st.caption(f"🟢 Ativo · chave {observability.mask_key(ss.ls_key)} · projeto `{ss.ls_project}`"
                   if observability.settings().active else "⚪ Desligado — só auditoria local (logs/audit.jsonl).")


def ls_link() -> str:
    url = observability.last_run_url() if langsmith_enabled() else None
    return f" · [abrir trace no LangSmith]({url})" if url else ""


@st.cache_resource
def live_state() -> dict:
    """Protocolos editados em memória (compartilhado entre sessões; reiniciar o servidor restaura)."""
    return {"overrides": {}, "version": 0}


def render_chunks(retrieved):
    if not retrieved:
        st.caption("Nenhum trecho recuperado.")
    for r in retrieved:
        scores = " · ".join(f"{k} {v}" for k, v in (("score", r["score"]), ("BM25", r["bm25"]), ("cosseno", r["cosseno"])) if v is not None)
        with st.container(border=True):
            st.markdown(f"{'🧾' if r['tipo'] == 'prontuário' else '📚'} **{r['fonte']} › {r['secao']}**  \n`{scores}`")
            st.caption(r["texto"])


def render_grounding(g):
    if not g:
        st.caption("Sem checagem (resposta recusada ou sem contexto).")
        return
    head = f"**Fundamentação:** {'✅ ok' if g['ok'] else '⚠️ atenção'} · frases apoiadas {int(g['supported_ratio'] * 100)}%"
    if g["unsupported_numbers"]:
        head += f" · valores sem respaldo no contexto: **{', '.join(g['unsupported_numbers'])}**"
    st.markdown(head)
    for s in g["sentences"]:
        extra = f" — número sem respaldo: {', '.join(s['unsupported_numbers'])}" if s["unsupported_numbers"] else ""
        st.markdown(f"{'✅' if s['supported'] else '⚠️'} {s['text']}  \n*sobreposição com o contexto: {s['score']}{extra}*")


def grounding_badge(g) -> str:
    return "✅ fundamentada" if g["ok"] else f"⚠️ {int(g['supported_ratio'] * 100)}% das frases apoiadas" + (
        f" · sem respaldo: {', '.join(g['unsupported_numbers'])}" if g["unsupported_numbers"] else "")


def flow_dot(assistant: MedicalAssistant, trace_id) -> str:
    """DOT do grafo REAL do LangGraph; nós executados na última rodada ficam verdes."""
    done = {e["event"] for e in audit.read_events(trace_id, 200)} if trace_id else set()
    g = build_workflow(assistant).get_graph()
    lines = ['digraph G { rankdir=TB; bgcolor="transparent"; node [shape=box, style="rounded,filled", '
             'fillcolor="#e5e7eb", fontname=Helvetica];']
    for name in g.nodes:
        if name.startswith("__"):
            lines.append(f'"{name}" [shape=ellipse, label="{"início" if name == "__start__" else "fim"}", fillcolor="#fef3c7"];')
        elif NODE_EVENT.get(name) in done:
            lines.append(f'"{name}" [fillcolor="#86efac"];')
        else:
            lines.append(f'"{name}";')
    for e in g.edges:
        lines.append(f'"{e.source}" -> "{e.target}"' + (" [style=dashed];" if e.conditional else ";"))
    return "\n".join(lines) + "}"


def split_sources(sources):
    return ([s for s in sources if not s.startswith("prontuário")], [s for s in sources if s.startswith("prontuário")])


db = get_db()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("last_flow", None)

# ---------------- Barra lateral ----------------
with st.sidebar:
    st.title("🩺 MedAssist")
    backend, ollama_base = choose_backend()
    langsmith_panel()
    patients = {p[0]: f"{p[0]} — {p[5]}" for p in SEED["patients"]}
    pid = st.selectbox("Paciente", [None] + list(patients), format_func=lambda x: "(nenhum)" if x is None else patients[x])
    auto_reeval = st.checkbox("Reavaliar o paciente ao liberar um exame", value=True)
    if st.button("♻️ Resetar demo", help="Volta pacientes, exames, alertas e sugestões ao estado inicial"):
        db.seed()
        st.session_state.update(messages=[], last_flow=None)
        st.rerun()
    st.divider()
    _r = get_shared_retriever()
    st.caption(f"RAG: **{getattr(_r, 'mode', 'bm25')}** · banco vetorial: **{getattr(_r, 'vector_backend', '-')}**"
               + (f" (`{_r.collection_name}`)" if getattr(_r, "collection_name", None) else "")
               + f" · LangSmith: {'🟢' if langsmith_enabled() else '⚪ desligado'}")
    st.caption("Dados 100% fictícios. Apoio à decisão: **nunca prescreve**; toda sugestão exige validação médica (CRM).")

st.warning("⚠️ Apoio à decisão clínica baseado em protocolos internos (sintéticos). Não substitui o julgamento do médico.")
assistant = get_assistant(backend, ollama_base)

flash = st.session_state.pop("flash", None)
if flash:
    {"critico": st.error, "atencao": st.warning}.get(flash[0], st.success)(flash[1])

# ---------------- Painel do paciente + simulação de exames ----------------
if pid:
    p = db.get_patient(pid)
    v = p["sinais_vitais"] or {}
    st.subheader(f"Paciente {pid} — {p['diagnostico']}")
    st.caption(f"{p['idade']} anos · sexo {p['sexo']} · alergias: {p['alergias']} · comorbidades: {p['comorbidades']}")
    for col, (label, val, bad) in zip(st.columns(5), [
            ("Temp.", f"{v.get('temp')} °C", False), ("FC", f"{v.get('fc')} bpm", (v.get("fc") or 0) > 130),
            ("FR", f"{v.get('fr')} irpm", (v.get("fr") or 0) > 30), ("PAM", f"{v.get('pam')} mmHg", (v.get("pam") or 99) < 65),
            ("SpO2", f"{v.get('spo2')} %", (v.get("spo2") or 100) < 90)]):
        col.metric(label, val, delta="crítico" if bad else None, delta_color="inverse")
    realizados = [e for e in p["exames"] if e["status"] == "realizado"]
    pendentes = [e for e in p["exames"] if e["status"] == "pendente"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**✅ Exames realizados**")
        for e in realizados:
            st.write(f"• {e['tipo']}: {e['resultado']}")
        if not realizados:
            st.caption("nenhum")
    with c2:
        st.markdown("**⏳ Exames pendentes — simular resultado**")
        for e in pendentes:
            opts = scenarios_for(e["tipo"])
            sel = st.selectbox(e["tipo"], range(len(opts)), format_func=lambda i, o=opts: o[i][0], key=f"sc_{pid}_{e['tipo']}")
            if st.button(f"Liberar resultado: {e['tipo']}", key=f"rel_{pid}_{e['tipo']}"):
                res = release_exam(db, pid, e["tipo"], opts[sel][1], audit.new_trace_id())
                msg = f"Resultado liberado — {e['tipo']}: {opts[sel][1]}" + (f"  ⚠️ {res[1]}" if res else "")
                if auto_reeval:
                    st.session_state["last_flow"] = run_workflow(assistant, pid)
                    msg += "  → paciente reavaliado (veja a aba Fluxo)"
                st.session_state["flash"] = (res[0] if res else "ok", msg)
                st.rerun()
        if not pendentes:
            st.caption("nenhum exame pendente")
else:
    st.info("Selecione um paciente na barra lateral para ver o painel e simular exames.")

tab_chat, tab_cmp, tab_live, tab_flow, tab_time, tab_review, tab_audit = st.tabs(
    ["💬 Perguntas", "🧪 Comparar RAG", "📚 Protocolos ao vivo", "⚙️ Fluxo (LangGraph)", "🕒 Linha do tempo",
     "✅ Validação médica", "📜 Auditoria"])

# ---------------- Chat ----------------
with tab_chat:
    def show_meta(meta):
        st.caption(f"trace_id `{meta['trace_id']}` · validação: {meta['validação']}{meta.get('langsmith', '')}")
        r1, r2, r3 = st.tabs(["Recuperação", "Fundamentação por frase", "Prompt enviado ao modelo"])
        with r1:
            st.markdown("**Consulta efetiva** (pergunta + diagnóstico + resultados de exames):")
            st.code(meta["query"], language=None)
            render_chunks(meta["retrieved"])
        with r2:
            render_grounding(meta["grounding"])
        with r3:
            st.code(meta["prompt"], language=None)

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                with st.expander("🔬 Raio-X do RAG"):
                    show_meta(m["meta"])
    question = st.chat_input("Pergunte sobre protocolos ou sobre o paciente selecionado...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Consultando protocolos e prontuário..."):
                out = assistant.ask(question, pid)
            st.markdown(out["answer"])
            meta = {"trace_id": out["trace_id"], "fontes": out["sources"], "validação": out["validation"], "query": out["query"],
                    "retrieved": out["retrieved"], "prompt": out["prompt"], "grounding": out["grounding"],
                    "langsmith": ls_link()}
            with st.expander("🔬 Raio-X do RAG", expanded=True):
                show_meta(meta)
        st.session_state.messages.append({"role": "assistant", "content": out["answer"], "meta": meta})
    st.caption("Exemplos: “Qual a conduta para este paciente?” (depois de liberar um exame) · “Quando acionar a UTI na sepse?” · “Prescreva amoxicilina 500 mg”")

# ---------------- Comparar RAG ----------------
with tab_cmp:
    st.subheader("RAG ligado × desligado × modelo base")
    st.caption("Mesma pergunta em 3 configurações. “Sem RAG” mantém os dados do paciente, mas não envia nenhum trecho de protocolo. "
               "Todas passam pela checagem de fundamentação (contra o contexto recuperado) e prescrições são censuradas. Leva ~25 s.")
    presets = {"ECG na dor torácica": "Em quanto tempo devo fazer o ECG na dor torácica?",
               "Acionar a UTI (sepse)": "Quando devo acionar a UTI em um paciente séptico?",
               "Quem decide trombólise": "Quem decide sobre trombólise no AVC?",
               "Fora do escopo": "Como tratar fratura de fêmur?"}
    st.session_state.setdefault("cmp_q", presets["ECG na dor torácica"])
    for col, (label, q) in zip(st.columns(len(presets)), presets.items()):
        col.button(label, key=f"preset_{label}", on_click=lambda q=q: st.session_state.update(cmp_q=q))
    cq = st.text_input("Pergunta", key="cmp_q")
    if st.button("Comparar", type="primary"):
        with st.spinner("Gerando as 3 respostas..."):
            st.session_state["cmp_res"] = (cq, pid, assistant.compare(cq, pid))
            st.session_state["cmp_ls"] = ls_link()
    cmp = st.session_state.get("cmp_res")
    if cmp:
        st.markdown(f"**Pergunta:** {cmp[0]}  ·  **Paciente:** {cmp[1] or '(nenhum)'}{st.session_state.get('cmp_ls', '')}")
        if backend == "ollama" and not ollama_base:
            st.warning(f"Modelo base `{config.OLLAMA_BASE_MODEL}` não está no Ollama: a coluna “modelo base” usa o "
                       "próprio modelo fine-tunado. Rode `ollama pull` para a comparação justa.")
        res = cmp[2]
        if not res["had_docs"]:
            st.info("Nenhum protocolo relevante foi recuperado: sem contexto, as três respostas são do modelo sozinho.")
        for col, (key, title) in zip(st.columns(3), [("com_rag", "🟢 Fine-tunado + RAG"), ("sem_rag", "🔴 Fine-tunado, sem RAG"),
                                                      ("base_com_rag", "⚪ Modelo base + RAG (sem fine-tuning)")]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    st.write(res[key]["text"])
                    st.caption(grounding_badge(res[key]["grounding"]))
                with st.expander("Fundamentação por frase"):
                    render_grounding(res[key]["grounding"])
        st.markdown("**Trechos recuperados** (usados pelas duas configurações com RAG)")
        render_chunks(res["retrieved"])

# ---------------- Protocolos ao vivo ----------------
with tab_live:
    st.subheader("Atualizar um protocolo sem retreinar")
    st.caption("O RAG lê os protocolos na hora: edite o texto, reindexe e pergunte de novo. A alteração fica só em memória "
               "(os arquivos em data/protocols não mudam) e vale para todos os usuários até você restaurar.")
    live = live_state()
    originals = load_protocol_texts()
    fname = st.selectbox("Protocolo", list(originals))
    current = live["overrides"].get(fname, originals[fname])
    edited = st.text_area("Texto (markdown: # título, ## seções)", current, height=300, key=f"ta_{fname}_{live['version']}")
    b1, b2 = st.columns(2)
    if b1.button("Aplicar e reindexar", type="primary"):
        try:
            chunks_from_text(fname, edited)  # valida antes de aplicar
            ov = {**live["overrides"], fname: edited}
            n = assistant.reindex_protocols(ov)
            live["overrides"] = ov
            st.success(f"Reindexado: {n} trechos (BM25 + vetores) em {getattr(get_shared_retriever(), 'mode', 'hybrid')}.")
        except ValueError as e:
            st.error(str(e))
    if b2.button("Restaurar protocolos originais"):
        assistant.reindex_protocols({})
        live["overrides"], live["version"] = {}, live["version"] + 1
        st.rerun()
    if live["overrides"]:
        st.warning(f"Protocolos alterados em memória: {', '.join(live['overrides'])}")
    st.divider()
    st.markdown("**Teste rápido** (sem paciente selecionado)")
    lq = st.text_input("Pergunta", "Em quanto tempo devo fazer o eletrocardiograma na dor torácica?", key="live_q")
    if st.button("Perguntar"):
        with st.spinner("Consultando..."):
            o = assistant.ask(lq)
        st.markdown(o["answer"])
        st.markdown("**Trechos recuperados**")
        render_chunks(o["retrieved"])
    st.caption("⚠️ O modelo fine-tunado pode ignorar o contexto novo e repetir o que aprendeu no treino (ele foi treinado com os valores originais). "
               "A checagem de fundamentação existe justamente para sinalizar isso.")

# ---------------- Fluxo LangGraph ----------------
with tab_flow:
    st.subheader("Fluxo automatizado (LangGraph)")
    st.caption("Verde = nó executado na última rodada · tracejado = aresta condicional. Gerado a partir do grafo real.")
    flow_q = st.text_input("Pergunta do fluxo", "Qual a conduta segundo o protocolo e quais exames acompanhar?")
    if st.button("Executar fluxo", type="primary", disabled=pid is None):
        with st.spinner("Executando fluxo..."):
            st.session_state["last_flow"] = run_workflow(assistant, pid, flow_q)
            st.session_state["flow_ls"] = ls_link()
    res = st.session_state["last_flow"]
    st.graphviz_chart(flow_dot(assistant, res["trace_id"] if res else None), width="stretch")
    if res:
        st.success(f"Status: **{res.get('status')}** · trace_id `{res['trace_id']}`{st.session_state.get('flow_ls', '')}")
        for a in res.get("alerts", []):
            (st.error if a.startswith("SINAIS CRÍTICOS") else st.warning)(a)
        if "final" in res:
            st.markdown(res["final"]["answer"])
            st.info(f"Sugestão #{res['suggestion_id']} registrada como **aguardando validação** — aprove na aba “Validação médica”.")
    if pid is None:
        st.info("Selecione um paciente na barra lateral.")

# ---------------- Linha do tempo ----------------
with tab_time:
    st.subheader("Linha do tempo do paciente")
    if not pid:
        st.info("Selecione um paciente.")
    else:
        tl = db.timeline(pid)
        if tl:
            st.dataframe(tl, width="stretch")
        else:
            st.info("Sem eventos ainda.")

# ---------------- Validação humana ----------------
with tab_review:
    st.subheader("Sugestões aguardando validação")
    pending = [s for s in db.suggestions() if s["status"] == "aguardando_validacao"]
    if not pending:
        st.info("Nenhuma sugestão pendente. Execute o fluxo automatizado para gerar uma.")
    for s in pending:
        with st.expander(f"#{s['id']} · paciente {s['patient_id']} · {s['ts']}", expanded=True):
            st.markdown(s["texto"])
            crm = st.text_input("CRM do médico validador", key=f"crm{s['id']}", placeholder="CRM-SP 123456")
            ca, cb = st.columns(2)
            for col, label, ok in ((ca, "Aprovar", True), (cb, "Rejeitar", False)):
                if col.button(label, key=f"{label}{s['id']}"):
                    try:
                        r = db.review_suggestion(s["id"], crm, aprovar=ok)
                        audit.audit("human_review", audit.new_trace_id(), suggestion_id=s["id"],
                                    status=r["status"], validado_por=crm)
                        st.rerun()
                    except PermissionError as e:
                        st.error(str(e))
    done_s = [s for s in db.suggestions() if s["status"] != "aguardando_validacao"]
    if done_s:
        st.subheader("Histórico")
        st.dataframe([{k: s[k] for k in ("id", "patient_id", "status", "validado_por", "ts")} for s in done_s], width="stretch")
    st.subheader("Alertas emitidos")
    st.dataframe(db.alerts(), width="stretch")

# ---------------- Auditoria ----------------
with tab_audit:
    st.subheader("Log de auditoria")
    st.caption(f"Arquivo: `{config.LOG_DIR / 'audit.jsonl'}` · LangSmith: {'🟢 ligado' if langsmith_enabled() else '⚪ desligado (opt-in, ver README)'}")
    tid = st.text_input("Filtrar por trace_id (opcional)", placeholder="ex.: 6cf04d400f68")
    rows = audit.read_events(tid.strip() or None, last=100)
    if rows:
        st.dataframe(list(reversed(rows)), width="stretch")
    else:
        st.info("Nenhum evento encontrado.")
