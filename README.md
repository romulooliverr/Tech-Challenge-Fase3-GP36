# Tech Challenge – Fase 3 | MedAssist: assistente médico com LLM fine-tunada, LangChain e LangGraph

**Pós Tech — IA para Devs | FIAP**

Assistente virtual médico treinado com dados internos (sintéticos neste repositório) que responde dúvidas
clínicas com base nos protocolos do hospital, consulta dados estruturados do paciente e executa fluxos
automatizados e seguros coordenados por LangGraph.

> ⚠️ **Todos os dados são FICTÍCIOS/sintéticos e educacionais. O sistema é apoio à decisão: nunca prescreve.
> Toda sugestão fica `aguardando_validacao` até um médico (CRM) aprová-la.**

## Como rodar (passo a passo)

Requisitos: **Python 3.11+**, **[Ollama](https://ollama.com/download)** instalado e aberto, `git`, `curl` e `unzip`.

```bash
git clone https://github.com/romulooliverr/Tech-Challenge-Fase3-GP36.git
cd Tech-Challenge-Fase3-GP36
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-app.txt

./scripts/baixar_modelo.sh      # baixa o modelo fine-tunado (~1,6 GB) do Release e registra "medassist" no Ollama
./scripts/run_app.sh            # interface em http://localhost:8501
```

- O **modelo fine-tunado** (Qwen2.5-1.5B + LoRA, em GGUF) não cabe no git: fica no
  [Release `modelo-v4`](https://github.com/romulooliverr/Tech-Challenge-Fase3-GP36/releases/tag/modelo-v4).
  O script baixa, registra no Ollama e também baixa o modelo base `qwen2.5:1.5b-instruct` (usado na aba *Comparar RAG*).
- **LangSmith é opcional**: para ver os traces, copie `.env.example` para `.env` e preencha `LANGSMITH_API_KEY`
  (ou informe a chave na barra lateral da interface).
- **Sem o modelo** (ou sem Ollama), a interface funciona no modo **Extrativo** (selecione na barra lateral).
- Testes: `PYTHONPATH=src python -m pytest -q tests`. Manual da interface: [manual_interface.pdf](manual_interface.pdf).

## Arquitetura

```
data/ (protocolos, FAQ, modelos)  ─► anonimização/curadoria ─► train.jsonl/val.jsonl ─► LoRA fine-tuning ─► adapter
                                                                                                             │
pergunta ─► guardrail entrada ─► SQL (prontuário) + RAG (BM25 + ChromaDB) ─► prompt ─► LLM fine-tunada (Ollama/HF) ─► guardrail saída ─► resposta + fontes
                                                                                                             │
                                                              auditoria JSONL (logs/audit.jsonl) + traces no LangSmith
```

Fluxo LangGraph (também em `python -m medassist.cli diagram`): ver [docs/relatorio_tecnico.md](docs/relatorio_tecnico.md).

## Estrutura

```
src/medassist/
  config.py            # caminhos, modelo base, backend
  audit.py             # logging de auditoria (JSON Lines, trace_id)
  data/                # anonymize.py, preprocess.py, build_dataset.py
  finetune/train.py    # fine-tuning LoRA (transformers + peft)
  llm/factory.py       # LLM: Ollama (GGUF fine-tunado), HF+adapter ou fallback extrativo (sem GPU)
  retrieval/           # RAG: BM25 + embeddings no ChromaDB (fusão RRF), com metadados de fonte
  finetune/export_ollama.py # merge LoRA → GGUF + Modelfile para o Ollama
  db/records.py        # SQLite: prontuários sintéticos, exames, alertas, sugestões
  safety/guardrails.py # limites de atuação, fonte obrigatória, sem prescrição
  observability.py     # LangSmith: chave via .env ou interface, um trace aninhado por interação
  assistant.py         # pipeline LangChain (LCEL): prompt | LLM | parser
  tools.py             # ferramentas LangChain (@tool) usadas pelo fluxo LangGraph
  graph/workflow.py    # fluxo LangGraph
  evaluation/evaluate.py
  cli.py
data/                  # dados sintéticos (protocolos, faq_medicos.jsonl, modelos_internos.json, processed/)
tests/                 # pytest
docs/relatorio_tecnico.md
```

## Fluxo completo: treino no Colab → Ollama local → interface

```
Colab (GPU T4)                                   Máquina local
notebooks/colab_finetuning.ipynb                 tech_challenge_fase3/
  upload: train.jsonl + val.jsonl                  ./scripts/importar_modelo_colab.sh resultado_treino.zip
  treino LoRA (Qwen2.5-1.5B)            ──zip──►     → models/lora-adapter, models/ollama/*.gguf, results/
  merge + GGUF q8_0 + Modelfile                      → ollama create medassist
                                                   avaliação: python -m medassist.evaluation.evaluate --ctx --backend ollama
                                                   ./scripts/run_app.sh  (RAG + ChromaDB + LangSmith)
```

1. **Colab**: abra [`notebooks/colab_finetuning.ipynb`](notebooks/colab_finetuning.ipynb), ative a GPU T4 e
   *Executar tudo*. Quando pedido, envie `data/processed/train.jsonl` e `data/processed/val.jsonl`. O notebook treina o
   LoRA, faz um teste rápido, exporta o modelo para o Ollama (GGUF + Modelfile), testa o GGUF no próprio Colab e salva
   `resultado_treino.zip` no Google Drive (`MeuDrive/medassist/`) e/ou faz o download. Os parâmetros (modelo base,
   épocas, quantização…) ficam na primeira célula.
2. **Local** (uma vez):
   ```bash
   # Ollama: https://ollama.com/download (deixe o app aberto)
   cd tech_challenge_fase3
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements-app.txt
   cp .env.example .env                  # cole a LANGSMITH_API_KEY (ou informe na barra lateral)
   ./scripts/importar_modelo_colab.sh ~/Downloads/resultado_treino.zip
   ```
   O script extrai o adapter, o GGUF e as métricas, roda `ollama create medassist` e baixa `qwen2.5:1.5b-instruct`
   (o mesmo modelo **sem** fine-tuning, usado na aba *Comparar RAG*).
3. **Interface**: `./scripts/run_app.sh` → http://localhost:8501. Na barra lateral, *Motor de resposta* = **Ollama · medassist**.

## Interface web

```bash
pip install -r requirements-app.txt
./scripts/run_app.sh        # abre em http://localhost:8501
```

Barra lateral: **motor de resposta** (Ollama com o modelo fine-tunado, transformers + LoRA, ou extrativo),
**LangSmith** (campo para a API key, projeto, endpoint, botões *Testar* e *Salvar no .env*) e o status do RAG
(modo e coleção do ChromaDB). Cada resposta e cada execução do fluxo trazem o link do trace no LangSmith.

Painel do paciente (sinais vitais, exames realizados e pendentes) e abas: **Perguntas** (chat; fontes separadas em *protocolos* e *prontuário*), **Fluxo (LangGraph)** (diagrama do grafo real com os nós executados em verde), **Linha do tempo**, **Validação médica** (aprovar/rejeitar com CRM) e **Auditoria**.

### Demonstrando o RAG
- **🔬 Raio-X do RAG** (em cada resposta): consulta efetiva enviada à recuperação, trechos recuperados com scores (BM25, cosseno, fusão), prompt exato enviado ao modelo e **fundamentação por frase** (✅/⚠️).
- **🧪 Comparar RAG**: a mesma pergunta em 3 configurações: fine-tunado **com** RAG, fine-tunado **sem** RAG e **modelo base** com RAG (adapter desligado).
- **📚 Protocolos ao vivo**: edite um protocolo, reindexe e pergunte de novo, sem retreinar (a alteração fica só em memória; os arquivos não mudam).
- **Checagem de fundamentação** (`safety/grounding.py`): compara cada frase e cada número da resposta com o contexto recuperado; se algo não tem respaldo (ex.: “30 minutos” quando o protocolo diz 10), a resposta recebe um aviso no topo e o **trecho literal** do protocolo mais parecido. É lexical e serve para alertar, não para certificar.

### Simulação de exames entrando no RAG
Em *Exames pendentes* escolha um cenário (ex.: lactato 4,8 mmol/L) e clique em **Liberar resultado**. O que acontece:
1. O exame passa de `pendente` para `realizado` no banco e o evento é auditado (`exam_released`, sem o texto do resultado).
2. Regras **determinísticas** (`exams.assess_result`) classificam o resultado e geram alerta *crítico/atenção* (o LLM não decide isso).
3. O resultado entra no RAG por dois caminhos: vira **documento do prontuário** daquele paciente (segundo corpus, ao lado dos protocolos) e entra na **consulta** de recuperação (um lactato alto puxa a seção "Sinais de alerta" da sepse).
4. Com “Reavaliar ao liberar” ligado, o fluxo LangGraph roda de novo e a resposta passa a citar `prontuário P001 (exame: lactato)`.

Garantias: os documentos de exame são montados só do prontuário do paciente consultado (testes de isolamento entre pacientes); o assistente **não** tem ferramenta para liberar exames (é uma ação do “laboratório” simulado); alertas idênticos não se duplicam. **♻️ Resetar demo** devolve tudo ao estado inicial.

## Como executar

```bash
cd tech_challenge_fase3
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # execução leve (fallback extrativo, sem GPU)
export PYTHONPATH=src

python -m pytest -q tests                  # testes
python -m medassist.cli build-data         # anonimiza, cura e gera data/processed/{train,val}.jsonl
python -m medassist.cli seed-db            # cria o banco sintético de pacientes
python -m medassist.cli ask "Em quanto tempo fazer ECG na dor torácica?" --patient P002
python -m medassist.cli workflow P001      # fluxo automatizado (alertas + sugestão aguardando validação)
python -m medassist.cli review 1 --crm "CRM-SP 123456"   # validação humana (ou --reject)
python -m medassist.evaluation.evaluate --backend extractive
```

### Fine-tuning (GPU; ex.: Google Colab T4)

```bash
pip install -r requirements-train.txt
export PYTHONPATH=src
python -m medassist.cli build-data --pubmedqa 200   # opcional: mistura PubMedQA (inglês)
python -m medassist.finetune.train --epochs 3       # salva LoRA em models/lora-adapter
MEDASSIST_LLM_BACKEND=hf python -m medassist.cli ask "..." --patient P001
MEDASSIST_LLM_BACKEND=hf python -m medassist.evaluation.evaluate --backend hf
```

Variáveis (ver `.env.example`): `MEDASSIST_BASE_MODEL` (padrão Qwen2.5-1.5B-Instruct), `MEDASSIST_LLM_BACKEND`
(`auto|ollama|hf|extractive`), `MEDASSIST_OLLAMA_MODEL`, `MEDASSIST_OLLAMA_BASE_MODEL`, `OLLAMA_BASE_URL`,
`MEDASSIST_RETRIEVER`, `MEDASSIST_EMBED_PROVIDER`, `MEDASSIST_ADAPTER_DIR`, `MEDASSIST_DB`, `MEDASSIST_LOG_DIR`,
`LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`.

Exportação manual para o Ollama (o notebook v4 já faz isto):
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp && pip install ./llama.cpp/gguf-py
python -m medassist.finetune.export_ollama --gguf --llama-cpp llama.cpp --outtype q8_0
ollama create medassist -f models/ollama/Modelfile
```

## RAG (recuperação)

O assistente combina **fine-tuning** (o modelo aprende o formato, o tom e as regras do hospital) com **RAG** (os fatos
vêm dos protocolos na hora da pergunta, com a fonte citada). Assim, atualizar um protocolo não exige retreinar.

- **Corpora**: protocolos internos (`data/protocols/*.md`, divididos por seção) e resultados de exames **do paciente**
  consultado (prontuário).
- **Banco vetorial: ChromaDB** persistente em `data/chroma/`. A coleção é nomeada pelo modelo de embedding e por um hash
  do conteúdo dos protocolos: editar um protocolo gera um índice novo (sem misturar versões); edições feitas na aba
  *Protocolos ao vivo* usam um índice efêmero. Sem `chromadb` instalado (ex.: Colab), cai para o `InMemoryVectorStore`.
- **Embeddings**: `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers, local, multilíngue) ou um modelo do
  Ollama (`MEDASSIST_EMBED_PROVIDER=ollama`, ex.: `bge-m3`).
- **Busca**: `MEDASSIST_RETRIEVER=auto|bm25|vector|hybrid`. O **híbrido** (padrão) funde BM25 + cosseno por RRF; um
  trecho só conta se passar no limiar de um dos dois, então perguntas fora do escopo são recusadas.
- Comparação dos modos: `python -m medassist.evaluation.retrieval_eval`.

## Logs e observabilidade

- **Auditoria local (sempre ligada):** `logs/audit.jsonl`, um evento por etapa com `trace_id` (pergunta, paciente, fontes e scores, chamadas de ferramenta, guardrails, alertas, validação humana, latência). Sem texto de pergunta nem dados identificáveis, só IDs.
  - Ver: `python -m medassist.cli logs --last 30` ou `--trace <id>` (linha do tempo de uma interação); na interface, aba **Auditoria** (com filtro por `trace_id`).
- **LangSmith (ligado quando há API key):** coloque `LANGSMITH_API_KEY` no `.env` (fora do git) ou cole a chave
  na barra lateral da interface. Cada pergunta (`medassist.ask`), comparação e fluxo (`medassist.workflow`) vira **um
  trace aninhado** (nós do LangGraph → ferramentas → recuperação → prompt → LLM), com o `trace_id` do `audit.jsonl`
  nos metadados. A CLI imprime o link do trace.
  ```bash
  LANGSMITH_HIDE_INPUTS=true LANGSMITH_HIDE_OUTPUTS=true   # no .env: recomendado com dados reais
  ```
  ⚠️ É um serviço externo e os prompts têm dados clínicos: use só com dados sintéticos/anonimizados ou com `HIDE_INPUTS/OUTPUTS`. Não enviamos IDs de paciente.

## Segurança e validação

- **Sem prescrição direta**: pedidos de prescrição são redirecionados; saídas com doses/ordens são censuradas; sugestões só saem de `aguardando_validacao` via `review` com CRM.
- **Explainability**: toda resposta cita arquivo e seção do protocolo; sem fonte recuperada → recusa.
- **Auditoria**: `logs/audit.jsonl` com `trace_id`, fontes, scores, resultado dos guardrails e latência (apenas IDs, sem dados identificáveis).
- **Alertas determinísticos**: sinais críticos (SpO2, PAM, FR, FC) vêm de regras sobre dados estruturados, não do LLM.

## Status e limitações

- Fine-tuning v4 (LoRA r=16 no Qwen2.5-1.5B-Instruct, Colab T4, 4 épocas; perda de validação 0,561 → 0,325): na validação
  com contexto, F1 **0,764** vs 0,304 do mesmo modelo sem adapter; cita a fonte esperada em **87,5 %** vs 2,5 %.
  Pelo Ollama (GGUF q8_0) os números se mantêm (F1 0,731). Detalhes em [docs/relatorio_tecnico.md](docs/relatorio_tecnico.md).
- **Sem RAG o modelo erra fatos** (disse 15 min para o ECG, o protocolo diz 10); com RAG responde 10 min citando a seção.
  Parte das respostas ainda traz frases sem respaldo no contexto: a interface sinaliza e mostra o trecho literal.
- O dataset sintético é pequeno (192 amostras, 62 grupos independentes); serve para demonstrar o pipeline, não para qualidade clínica.
- A anonimização é baseada em regras; em produção, adicionar NER e revisão humana.
