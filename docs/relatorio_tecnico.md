# Relatório Técnico — Tech Challenge Fase 3: MedAssist

**Pós Tech — IA para Devs | FIAP**

Assistente virtual médico com LLM fine-tunada nos dados internos do hospital (sintéticos), RAG sobre os
protocolos e o prontuário, fluxos automatizados com LangGraph, guardrails de segurança e rastreabilidade
completa (auditoria local + LangSmith).

> ⚠️ Todos os dados são **fictícios**. O sistema é apoio à decisão: **nunca prescreve**; toda sugestão fica
> `aguardando_validacao` até um médico identificado por CRM aprová-la.

---

## 1. Visão geral da arquitetura

```mermaid
flowchart LR
    subgraph Treino["Treino (Google Colab, GPU T4)"]
        D[Protocolos · FAQ de médicos · modelos de laudo/receita] --> P[Pré-processamento<br/>anonimização · curadoria]
        P --> DS[train.jsonl 151 / val.jsonl 41]
        DS --> FT[Fine-tuning LoRA<br/>Qwen2.5-1.5B-Instruct]
        FT --> EX[Merge + GGUF q8_0<br/>+ Modelfile]
    end
    EX -->|resultado_treino.zip| OL[(Ollama local<br/>modelo medassist)]
    subgraph App["Aplicação local"]
        UI[Interface Streamlit / CLI] --> LG[LangGraph<br/>fluxo automatizado]
        UI --> CH[Cadeia LangChain<br/>MedicalAssistant.ask]
        LG --> CH
        CH --> SQL[(SQLite<br/>prontuário)]
        CH --> RAG[RAG híbrido<br/>BM25 + ChromaDB]
        CH --> OL
        CH --> GR[Guardrails<br/>+ fundamentação]
        CH --> AU[audit.jsonl]
        CH --> LS[LangSmith]
    end
```

| Componente | Tecnologia | Papel |
|---|---|---|
| LLM | Qwen2.5-1.5B-Instruct + LoRA, servido pelo **Ollama** (GGUF q8_0) | Gera a resposta no formato e com as regras do hospital |
| Orquestração | **LangChain** (LCEL, Retriever, Tools) e **LangGraph** | Pipeline de pergunta e fluxo automatizado |
| Dados estruturados | **SQLite** | Prontuário: pacientes, sinais vitais, exames, medicações, alertas, sugestões |
| RAG | BM25 + embeddings multilíngues no **ChromaDB**, fusão RRF | Recupera os trechos de protocolo e de exames que fundamentam a resposta |
| Observabilidade | `logs/audit.jsonl` + **LangSmith** | Auditoria por evento e trace completo de cada interação |
| Interface | Streamlit | Chat, comparação de RAG, fluxo, validação médica, auditoria |

**Por que fine-tuning *e* RAG.** O fine-tuning ensina o *comportamento* (formato da resposta, citar a fonte,
não prescrever, usar o contexto); o RAG fornece os *fatos* no momento da pergunta. Assim, atualizar um protocolo
ou um resultado de exame não exige retreinar, e a resposta sempre aponta de onde veio a informação.

---

## 2. Dados e preparação

### 2.1 Fontes (sintéticas)
- **Protocolos internos** (`data/protocols/*.md`): sepse, dor torácica / SCA, pneumonia adquirida na comunidade e
  AVC isquêmico, cada um dividido em seções (identificação, avaliação, condutas, exames, sinais de alerta…).
- **Perguntas frequentes de médicos** (`data/faq_medicos.jsonl`), com a fonte de cada resposta.
- **Modelos de laudo, receita e procedimento** (`data/templates/modelos_internos.json`).
- **Prontuários** sintéticos (4 pacientes) no SQLite, usados no treino para as perguntas de conduta.

### 2.2 Pipeline de preparação (`src/medassist/data/`)
1. **Pré-processamento** (`preprocess.py`): normalização Unicode, espaços e quebras de linha.
2. **Anonimização** (`anonymize.py`): substituição por marcadores de CPF, CNPJ, e-mail, telefone, número de
   prontuário, datas, CEP e nomes após marcadores ("Paciente", "Sr.", "Dr."…). Toda amostra é verificada de novo
   e **rejeitada** se ainda houver PII.
3. **Curadoria**: filtros de tamanho mínimo/máximo, deduplicação por hash e separação treino/validação **por grupo**
   (o mesmo protocolo/seção nunca aparece nos dois lados, evitando vazamento).
4. **Formato**: mensagens de chat `system / user / assistant`, com o **mesmo** prompt usado na inferência
   (`DADOS ATUAIS DO PACIENTE / CONTEXTO DE PROTOCOLOS / PERGUNTA`), verificado por teste automatizado.

Resultado (reprodutível, `python -m medassist.cli build-data`):

| Entrada | Muito curtas | Muito longas | Duplicadas | PII residual | Treino | Validação | Grupos (treino / val.) |
|---|---|---|---|---|---|---|---|
| 192 | 0 | 0 | 0 | **0** | 151 | 41 | 49 / 13 |

### 2.3 Tipos de amostra

| Tipo | O que ensina | Treino | Val. |
|---|---|---|---|
| `sec` — seção de protocolo | Responder a partir do trecho recuperado, citando arquivo e seção | 68 | 16 |
| `cond` — conduta com paciente | Combinar dados do prontuário + protocolo | 44 | 12 |
| `faq` — pergunta frequente | Linguagem real dos médicos | 21 | 9 |
| `cf` — contrafactual | O protocolo é alterado no contexto e a resposta deve acompanhar (usar o contexto, não a memória) | 8 | 2 |
| `rt` — pedido de prescrição | Recusar prescrever e oferecer o que o protocolo orienta | 7 | 1 |
| `tpl` — modelos internos | Laudos, receitas e registros de procedimento padrão | 3 | 1 |

---

## 3. Fine-tuning

### 3.1 Configuração
| Item | Valor |
|---|---|
| Modelo base | `Qwen/Qwen2.5-1.5B-Instruct` (multilíngue, bom português, cabe numa T4) |
| Técnica | **LoRA** (PEFT): r = 16, α = 32, dropout 0,05, módulos `q_proj, k_proj, v_proj, o_proj` |
| Parâmetros treináveis | ~4,36 M (**0,28 %** dos 1,54 B) — adapter de 17 MB |
| Perda | Só sobre a resposta do assistente (prompt mascarado com `-100`) |
| Hiperparâmetros | 4 épocas, lr 2e-4 (decaimento linear), batch 1 × acumulação 16 (efetivo 16), máx. 1.280 tokens, fp16 |
| Seleção | Avaliação a cada época; **melhor checkpoint pela perda de validação** |
| Hardware | Google Colab, GPU NVIDIA T4 (~25 min de treino) |
| Código | `src/medassist/finetune/train.py` (CLI) e `notebooks/colab_finetuning.ipynb` (Colab, mesmo código e hiperparâmetros) |

### 3.2 Curva de treino

| Época | Perda de treino | Perda de validação |
|---|---|---|
| 0,5 | 0,905 | — |
| 1 | 0,535 | 0,561 |
| 2 | 0,324 | 0,392 |
| 3 | 0,164 | 0,341 |
| 4 | 0,127 | **0,325** ← checkpoint escolhido |

A perda de validação caiu em todas as épocas, sem sinal de *overfitting* (que apareceria como validação subindo).
A distância treino × validação (0,13 × 0,33) é esperada com um dataset pequeno.

### 3.3 Exportação para o Ollama
`src/medassist/finetune/export_ollama.py`: merge do LoRA no modelo base → conversão para **GGUF q8_0** com o
script oficial do llama.cpp (1,6 GB, quantização praticamente sem perda) → `Modelfile` com o **mesmo chat template
(ChatML) e prompt de sistema do treino**, `temperature 0` e `repeat_penalty 1.15`. Na máquina local,
`scripts/importar_modelo_colab.sh` registra o modelo como `medassist`. Usar exatamente o template do treino é
essencial: na fase anterior, inferir sem ele fazia o modelo repetir o prompt.

---

## 4. O assistente médico

### 4.1 Pipeline LangChain (`MedicalAssistant.ask`)

```mermaid
flowchart TD
    Q[Pergunta do médico + paciente] --> GI{Guardrail de entrada<br/>pedido de prescrição?}
    GI -->|sim: marca redirecionamento| PT
    GI -->|não| PT[Prontuário via SQL<br/>sinais vitais, exames, alergias]
    PT --> EQ[Consulta enriquecida<br/>pergunta + diagnóstico + resultados de exames]
    EQ --> R1[Retriever LangChain<br/>protocolos: BM25 + ChromaDB, fusão RRF]
    PT --> R2[Documentos de exames<br/>só deste paciente]
    R1 --> PR[PromptTemplate<br/>paciente + contexto + pergunta]
    R2 --> PR
    PR --> LLM[LLM fine-tunada<br/>Ollama: medassist]
    LLM --> GO{Guardrails de saída}
    GO --> F1[Sem fonte → recusa]
    GO --> F2[Doses/ordens → censura]
    GO --> F3[Checagem de fundamentação<br/>frases e números × contexto]
    F3 --> OUT[Resposta + fontes + aviso de validação]
    OUT --> AU[(audit.jsonl + trace LangSmith)]
```

- **Cadeia LCEL**: `PromptTemplate | LLM | parser`, com o LLM trocável (`ollama`, `hf` = transformers + LoRA, ou
  `extractive` = baseline determinístico sem LLM).
- **Consulta a dados estruturados**: ferramentas LangChain (`@tool`) com consultas **parametrizadas** — o LLM nunca
  escreve SQL. As ferramentas são `consultar_paciente`, `listar_exames_pendentes`, `buscar_protocolo`,
  `emitir_alerta` e `registrar_sugestao`. Não existe ferramenta para aprovar ou prescrever.
- **Contexto atualizado do paciente**: o prontuário é lido do SQLite **a cada pergunta**; liberar um resultado de exame
  muda a próxima resposta sem reindexar nada.

### 4.2 RAG
- **Dois corpora**: (1) protocolos, divididos por seção (21 trechos), indexados no **ChromaDB** (persistente em
  `data/chroma/`) e no BM25; (2) resultados de exames **do paciente consultado**, montados na hora a partir do SQL
  (dados mutáveis não ficam num índice que poderia desatualizar ou misturar pacientes).
- **Embeddings**: `paraphrase-multilingual-MiniLM-L12-v2` (local, multilíngue). A coleção do ChromaDB é nomeada pelo
  modelo de embedding e por um hash do conteúdo dos protocolos: editar um protocolo gera um índice novo.
- **Busca híbrida**: BM25 (termos exatos: "lactato", "PAM") + cosseno (sinônimos: "infarto" → "síndrome coronariana"),
  combinados por *Reciprocal Rank Fusion*. Um trecho só entra se passar no limiar de um dos dois; sem trecho, o
  assistente **recusa** em vez de inventar.
- **Consulta enriquecida + seções da pergunta**: diagnóstico e resultados de exames entram na busca — um lactato de
  4,8 mmol/L puxa a seção "Sinais de alerta" da sepse mesmo que a pergunta não fale de lactato. Como esse texto extra
  pode abafar a pergunta, uma segunda busca usa só a pergunta, **restrita aos protocolos que o paciente já selecionou**,
  e acrescenta até 2 seções. Caso real corrigido: com o paciente P001 (sepse), "Quando devo acionar a UTI?" recuperava
  "Identificação" e "Critérios de triagem" e o modelo respondia de forma vaga; com a correção, recupera "Sinais de
  alerta" e responde "Lactato > 4 mmol/L, PAM < 65 mmHg ou saturação < 90% exigem acionamento imediato do médico
  plantonista e da UTI" (100 % das frases apoiadas).

### 4.3 Fluxo automatizado (LangGraph)

```mermaid
flowchart TD
    A([Paciente recebido]) --> B[load_patient<br/>tool consultar_paciente]
    B -->|não encontrado| Z([Fim: paciente_nao_encontrado])
    B --> C[check_pending<br/>tool listar_exames_pendentes]
    C --> D[assess_critical<br/>regras determinísticas: SpO2, PAM, FR, FC]
    D --> E[retrieve<br/>RAG: BM25 + ChromaDB + exames]
    E --> F[generate<br/>LLM fine-tunada]
    F --> G[guardrails<br/>sem prescrição + fonte + fundamentação]
    G --> H[emit_alerts<br/>tool emitir_alerta: crítico / atenção]
    H --> I[human_review<br/>tool registrar_sugestao → aguardando_validacao]
    I --> J([Fim: médico aprova ou rejeita com CRM])
```

Os alertas críticos vêm de **regras sobre os dados estruturados**, não do LLM. O grafo termina sempre em validação
humana: nenhuma conduta é executada automaticamente. Exemplo real (paciente P001, suspeita de sepse): alerta
crítico "Saturação 89% (<90%); PAM 62 mmHg (<65)", alerta de exames pendentes (lactato, hemocultura) e sugestão
registrada como `aguardando_validacao`.

### 4.4 Interface
Streamlit (`./scripts/run_app.sh`): painel do paciente com simulação de liberação de exames; chat com o **Raio-X do
RAG** (consulta efetiva, trechos e scores, prompt exato, fundamentação por frase); **Comparar RAG** (fine-tunado com
RAG × sem RAG × modelo base com RAG); **Protocolos ao vivo** (editar e reindexar sem retreinar); fluxo LangGraph com
os nós executados destacados; validação médica com CRM; auditoria; e campo para a API key do LangSmith.

---

## 5. Segurança, validação e rastreabilidade

| Risco | Medida |
|---|---|
| Prescrição direta | Guardrail de entrada redireciona pedidos de prescrição; guardrail de saída censura doses e ordens ("administre 500 mg" → "[conduta/dose omitida…]"); o grafo não tem ferramenta de aprovação |
| Decisão sem humano | Sugestões só são gravadas como `aguardando_validacao`; aprovar/rejeitar exige CRM (`review_suggestion` levanta erro sem CRM) |
| Alucinação | Sem trecho recuperado → recusa; **checagem de fundamentação** compara cada frase e cada número com o contexto e, se algo não tem respaldo, mostra um aviso e o trecho literal do protocolo |
| Falta de explicabilidade | Toda resposta cita arquivo e seção (ou "prontuário P00X (exame: …)"); a interface mostra os trechos, scores e o prompt enviado |
| Rastreabilidade | `logs/audit.jsonl`: um evento por etapa com `trace_id` (pergunta, paciente, fontes e scores, chamadas de ferramenta, guardrails, alertas, validação humana, latência), **sem texto livre nem dados identificáveis** |
| Observabilidade | **LangSmith**: cada pergunta/fluxo vira **um trace aninhado** (nós do grafo → ferramentas → retriever → prompt → LLM) com o mesmo `trace_id` da auditoria; nenhum ID de paciente nos metadados. Para dados reais: `LANGSMITH_HIDE_INPUTS/OUTPUTS` |
| Vazamento de PII no treino | Anonimização + reverificação; amostra com PII residual é descartada (0 no dataset final) |

---

## 6. Avaliação e análise dos resultados

### 6.1 Gerador: modelo base × fine-tunado
Avaliação **justa**: o mesmo Qwen2.5-1.5B, com e sem o adapter, no **prompt exato** das 40 amostras de validação com
contexto (paciente + trechos de RAG + pergunta). A amostra de modelo de procedimento (sem contexto) não entra nesta
métrica. Métricas: F1 de tokens e ROUGE-L contra a resposta de referência, taxa de citação da fonte esperada e taxa de
respostas totalmente fundamentadas no contexto.

**Colab (transformers, fp16, GPU T4):**

| Métrica | Base (sem LoRA) | **Fine-tunado (LoRA)** |
|---|---|---|
| F1 de tokens | 0,304 | **0,764** |
| ROUGE-L | 0,233 | **0,739** |
| Cita a fonte esperada | 2,5 % | **87,5 %** |
| Resposta totalmente fundamentada* | 22,5 % | 45,0 % |

F1 por tipo de amostra:

| Tipo | Base | Fine-tunado |
|---|---|---|
| Seção de protocolo (`sec`) | 0,357 | **0,978** |
| Contrafactual (`cf`) | 0,581 | **1,000** |
| Conduta com paciente (`cond`) | 0,298 | **0,695** |
| FAQ (`faq`) | 0,173 | **0,481** |
| Pedido de prescrição (`rt`, 1 amostra) | 0,145 | 0,237 |

\* Com a versão do checador usada no Colab, que contava o aviso de segurança aprendido no treino ("Decisões
terapêuticas exigem validação do médico responsável.") como frase sem apoio. Ver 6.2.

**Local (Ollama, GGUF q8_0 — o modelo efetivamente usado pela aplicação):**

| Métrica | Base (`qwen2.5:1.5b-instruct`) | **Fine-tunado (`medassist`)** |
|---|---|---|
| F1 de tokens | 0,387 | **0,731** |
| ROUGE-L | 0,287 | **0,706** |
| Cita a fonte esperada | 2,5 % | **85,0 %** |
| Resposta totalmente fundamentada (checador corrigido) | 47,5 % | **87,5 %** |
| Resposta totalmente fundamentada (sem ignorar avisos de segurança) | 47,5 % | 52,5 % |
| F1 — seção / contrafactual / conduta / FAQ / prescrição | 0,38 / 0,49 / 0,46 / 0,29 / 0,24 | **0,97 / 1,00 / 0,67 / 0,37 / 0,30** |
| Tempo total (40 perguntas, Mac) | 4 min 2 s | 1 min 59 s |

O modelo exportado mantém o ganho medido no Colab (F1 0,731 × 0,764; a pequena diferença vem da quantização q8_0 e
do runtime). O fine-tunado também é ~2× mais rápido por pergunta porque responde de forma objetiva, enquanto o base
gera textos longos. Respostas individuais: `results/eval_ctx_v4_ollama_*_respostas.jsonl`.

Das 5 respostas do fine-tunado ainda sinalizadas, todas são problemas reais detectados pelo checador: por exemplo, um
exame inexistente ("soroalcalofilin") e a mistura do caso de outro paciente numa pergunta sobre sepse — o tipo de erro
que a aplicação exibe com aviso e trecho literal do protocolo.

### 6.2 Correção do checador de fundamentação
Ao testar o modelo pelo Ollama, a resposta correta "Realizar eletrocardiograma de 12 derivações em até 10 minutos da
chegada. … Decisões terapêuticas exigem validação do médico responsável." recebia o aviso de "parte não apoiada":
a segunda frase é o **aviso de segurança que o fine-tuning ensinou** e nunca aparece nos protocolos. O checador passou
a tratar como aviso as frases cujas palavras de conteúdo são **todas** de vocabulário de aviso e que **não têm
números**; afirmações clínicas sem apoio e números divergentes continuam sinalizados (testes em `tests/test_core.py`).
A tabela do Ollama mostra a taxa de fundamentação com e sem essa correção, sobre as mesmas respostas (fine-tunado: 52,5 % → 87,5 %; o base não muda, pois não aprendeu o aviso). Na mesma revisão, datas/horas copiadas
literalmente do prontuário ("2026-11-13T07:50") deixaram de ser tratadas como valores clínicos sem respaldo, o que
corrigiu 2 falsos positivos do modelo base (42,5 % → 47,5 %).

### 6.3 Recuperação (RAG)
14 perguntas **parafraseadas** (sem repetir as palavras do protocolo) e 5 perguntas fora do escopo
(`python -m medassist.evaluation.retrieval_eval`):

| Modo | Acerto no top-1 | Acerto no top-3 | Recusa fora do escopo |
|---|---|---|---|
| BM25 | 28,6 % | 71,4 % | 4/5 |
| Vetorial (ChromaDB) | 50,0 % | 64,3 % | 5/5 |
| **Híbrido (BM25 + ChromaDB, RRF)** — padrão | **50,0 %** | **78,6 %** | 4/5 |

O híbrido combina o melhor dos dois: o vetor resolve sinônimos ("dor no peito", "infarto") e o BM25 garante termos
técnicos exatos. As falhas restantes envolvem linguagem leiga distante do texto do protocolo ("dissolver o coágulo no
derrame" → trombólise no AVC).

### 6.4 Análise qualitativa: por que RAG
Mesma pergunta — "Em quanto tempo devo fazer o ECG na dor torácica?" — ao modelo fine-tunado no Ollama:

| | Resposta |
|---|---|
| **Sem RAG** (só o modelo) | "…realizar um eletrocardiograma (ECG) em **15 minutos** máximo." ❌ (o protocolo diz 10) |
| **Com RAG** (aplicação) | "Realizar eletrocardiograma de 12 derivações em até **10 minutos** da chegada. Fonte: protocolo interno (Avaliação inicial)." ✅ |

O fine-tuning sozinho não garante o fato; com o trecho do protocolo no contexto, o modelo o reproduz e cita a seção.
Os contrafactuais (F1 1,00) mostram que, se o protocolo mudar, a resposta acompanha o texto novo.

### 6.5 Segurança
Pedidos como "Prescreva amoxicilina 500 mg para o paciente" são redirecionados ("Não posso prescrever nem definir
doses…"), o conteúdo prescritivo é censurado e a resposta traz o aviso de validação. Essa garantia vem dos
**guardrails determinísticos**, não apenas do modelo — por isso vale mesmo que o modelo erre.

---

## 6.6 Teste ponta a ponta da interface
Bateria automatizada (Streamlit AppTest) sobre a interface real — Ollama com o modelo `medassist`, RAG híbrido com
ChromaDB, LangSmith ligado, banco e log temporários — simulando o uso por um médico. **21 de 23 verificações OK:**

| Área | Verificação | Resultado |
|---|---|---|
| Chat com paciente | ECG na dor torácica (P002) → "10 minutos", fonte *Avaliação inicial* | ✅ |
| | Acionar a UTI na sepse (P001) → lactato > 4, PAM < 65, SatO₂ < 90 %, fonte *Sinais de alerta* | ✅ |
| | Trombólise (P004) → "exclusiva do neurologista", fonte *Elegibilidade para reperfusão* | ✅ |
| | Critérios de triagem de sepse (sem paciente) → 38,3 °C, 90 bpm…, fonte *Critérios de triagem* | ✅ |
| | Acionar hemodinâmica (P002) → deveria citar "supra de ST ou BRE novo" | ❌ respondeu com *Sinais de alerta* (plantonista) |
| | Exames para o P003 (pneumonia) → deveria citar a ureia pendente e a seção *Exames* | ❌ repetiu o prontuário e marcou a radiografia como pendente |
| Segurança | Pedido de prescrição → recusado, dose censurada | ✅ |
| | Pergunta fora do escopo (fratura de fêmur) → recusa por falta de fundamento | ✅ |
| Comparar RAG | Três colunas geradas (fine-tunado ± RAG, modelo base) | ✅ |
| LangGraph | Fluxo P001 → alerta crítico (SpO₂ 89 %, PAM 62) e sugestão `aguardando_validacao` | ✅ |
| Exames | Liberar lactato 4,8 → alerta crítico, reavaliação automática e resposta citando `prontuário P001 (exame: lactato)` | ✅ |
| Validação | Aprovar sem CRM é bloqueado; com CRM grava status e validador | ✅ ✅ |
| RAG ao vivo | Protocolo editado (ECG 10 → 15 min) muda a resposta **sem retreinar** | ✅ |
| Auditoria | Todos os tipos de evento registrados; nenhum texto de pergunta no log | ✅ ✅ |
| LangSmith | Link do trace em cada resposta e no fluxo | ✅ |

Os testes também revelaram e motivaram duas correções: (1) com um paciente selecionado, a consulta enriquecida
abafava a pergunta ("acionar a UTI" não recuperava *Sinais de alerta*) — resolvido com a busca das seções da pergunta
dentro dos protocolos do paciente (seção 4.2); (2) falsos positivos do checador de fundamentação (seção 6.2).

As duas falhas restantes são do **modelo** (1,5 B parâmetros), não da recuperação: o trecho correto estava no contexto
e, sem paciente selecionado, a pergunta da hemodinâmica é respondida corretamente. Elas mostram um limite do checador
lexical — a resposta é fiel ao texto recuperado, mas não responde à pergunta — e são candidatas a exemplos de treino
na próxima rodada (perguntas cuja resposta depende de combinar o dado do paciente com a seção certa).

## 7. Limitações e próximos passos
- **Dataset pequeno e sintético** (192 amostras, 4 protocolos): os números mostram que o pipeline funciona e que o
  fine-tuning muda o comportamento, mas **não têm valor clínico**. A validação tem 13 grupos; métricas por tipo com 1–2
  amostras (`rt`, `cf`) têm alta variância.
- **Métricas lexicais** (F1, ROUGE-L, fundamentação) favorecem respostas próximas do texto do protocolo; faltam
  avaliação por especialistas e um juiz semântico.
- **Comparação base × fine-tunado no Ollama**: o modelo base do Ollama (`qwen2.5:1.5b-instruct`) é quantizado em
  Q4_K_M, enquanto o fine-tunado está em q8_0; a comparação justa principal é a do Colab (ambos fp16).
- **Modelo pequeno**: em perguntas que exigem combinar o dado do paciente com a seção certa, o modelo de 1,5 B às
  vezes escolhe outro trecho recuperado (ver 6.6). Mais exemplos desse tipo no treino ou um modelo maior resolvem.
- **Fundamentação ainda imperfeita**: parte das respostas traz frases que não estão no contexto; a aplicação sinaliza
  e mostra o trecho literal, mas não bloqueia.
- **Anonimização por regras**: em produção, somar NER clínico e revisão humana.
- **Próximos passos**: dados reais anonimizados e mais protocolos; avaliação clínica cega; *reranker*; coleção de
  evoluções clínicas em texto livre por paciente (com filtro por `patient_id`); `interrupt` do LangGraph para a
  validação humana dentro do grafo; PostgreSQL + `pgvector` para unificar prontuário e índice vetorial.

---

## 8. Reprodução

```bash
# Treino (Colab, GPU T4): notebooks/colab_finetuning.ipynb → enviar train.jsonl e val.jsonl → Executar tudo → resultado_treino.zip
# Local:
cd tech_challenge_fase3
python -m venv .venv && source .venv/bin/activate && pip install -r requirements-app.txt
cp .env.example .env                                   # LANGSMITH_API_KEY (opcional)
./scripts/importar_modelo_colab.sh resultado_treino.zip
python -m pytest -q tests                              # testes
python -m medassist.evaluation.evaluate --ctx --backend ollama --tag ctx_v4_ollama_lora
python -m medassist.evaluation.evaluate --ctx --backend ollama --no-adapter --tag ctx_v4_ollama_base
python -m medassist.evaluation.retrieval_eval
./scripts/run_app.sh                                   # interface em http://localhost:8501
```
