# Roteiro do vídeo — Tech Challenge Fase 3 (MedAssist) · até 15 minutos

O enunciado pede que o vídeo mostre: **(1)** treinamento e funcionamento da LLM personalizada, **(2)** execução de um
fluxo automatizado, **(3)** resposta a perguntas clínicas contextualizadas e **(4)** logs e validação das respostas.
Cada bloco abaixo indica qual desses itens ele cobre.

| # | Tempo | Bloco | Itens do enunciado |
|---|---|---|---|
| 1 | 0:00 – 0:45 | Abertura | — |
| 2 | 0:45 – 2:00 | Arquitetura | — |
| 3 | 2:00 – 4:30 | Fine-tuning: dados, treino e exportação | (1) |
| 4 | 4:30 – 5:15 | O modelo sozinho erra → por que RAG | (1) |
| 5 | 5:15 – 8:00 | Perguntas clínicas contextualizadas + Raio-X do RAG | (3) |
| 6 | 8:00 – 10:15 | Fluxo automatizado (exame liberado + LangGraph) | (2) |
| 7 | 10:15 – 12:15 | Segurança e validação médica | (4) |
| 8 | 12:15 – 13:45 | Logs: auditoria e LangSmith | (4) |
| 9 | 13:45 – 15:00 | Resultados, limitações e encerramento | (1) |

---

## Preparação (antes de gravar)

- [ ] Ollama rodando: `ollama list` mostra `medassist` e `qwen2.5:1.5b-instruct`.
- [ ] **Gerar uma nova API key do LangSmith** (a antiga foi exposta) e colocá-la no `.env`; testar na barra lateral → *Testar*.
- [ ] Interface aberta (`./scripts/run_app.sh` → http://localhost:8501), **♻️ Resetar demo** clicado e, em *Protocolos ao vivo*, **Restaurar protocolos originais**.
- [ ] **Aquecer o modelo**: faça uma pergunta qualquer antes de gravar (a primeira resposta é mais lenta).
- [ ] Abas do navegador na ordem: (1) interface, (2) LangSmith no projeto `medassist-fase3`, (3) notebook `notebooks/colab_finetuning.ipynb` no GitHub ou no Colab, (4) `docs/relatorio_tecnico.md` no GitHub.
- [ ] Terminal com fonte grande, já na pasta `tech_challenge_fase3`, com `source .venv/bin/activate`.
- [ ] Zoom do navegador em 110–125 %, notificações desligadas, janela em tela cheia.
- [ ] Comandos do terminal prontos para colar (seção “Comandos” no fim).

> Dica: grave por blocos e junte na edição. Se uma resposta demorar, corte a espera.

---

## 1. Abertura · 0:00 – 0:45

**Tela:** interface do MedAssist, sem paciente selecionado (ou um slide com o título).

**Fala:**
> “Olá, somos o grupo GP36 e este é o MedAssist, nosso Tech Challenge da Fase 3. O hospital quer um assistente virtual
> treinado com os próprios dados, que responda dúvidas dos médicos com base nos protocolos internos, consulte o
> prontuário do paciente e execute fluxos automatizados — verificar exames, sugerir condutas e alertar a equipe —, tudo
> com segurança: o assistente **nunca prescreve**, toda sugestão passa por validação médica. Todos os dados que vocês
> vão ver são **sintéticos**.”

---

## 2. Arquitetura · 0:45 – 2:00

**Tela:** diagrama da seção 1 do `docs/relatorio_tecnico.md` (no GitHub o Mermaid aparece renderizado).

**Fala:**
> “A solução tem duas partes. No **Google Colab** fazemos o **fine-tuning** com LoRA do Qwen 2.5 de 1,5 bilhão de
> parâmetros e exportamos o modelo para o **Ollama**. Na máquina local roda a aplicação: o **LangChain** monta o pipeline —
> consulta o prontuário no **SQLite**, recupera trechos dos protocolos com **RAG** no **ChromaDB** e chama a LLM
> fine-tunada —, e o **LangGraph** coordena o fluxo automatizado.
> Por que fine-tuning **e** RAG? O fine-tuning ensina o **comportamento**: o formato da resposta, citar a fonte e não
> prescrever. O RAG traz os **fatos** na hora da pergunta — então, se um protocolo mudar, não precisamos retreinar.
> Tudo é auditado num log local e rastreado no **LangSmith**.”

---

## 3. Fine-tuning: dados, treino e exportação · 2:00 – 4:30 — item (1)

**Tela 1 (0:30):** pasta `data/` no GitHub ou no editor: `data/protocols/sepse.md` e uma linha de `data/processed/train.jsonl`.

> “Os dados internos são quatro protocolos — sepse, dor torácica, pneumonia e AVC —, perguntas frequentes de médicos e
> modelos de laudo, receita e procedimento. O pipeline faz **pré-processamento**, **anonimização** — CPF, telefone,
> nomes, datas — e **curadoria**: remove duplicatas e descarta qualquer exemplo que ainda tenha dado pessoal. Resultado:
> 192 exemplos, **zero** com dado pessoal, separados em 151 de treino e 41 de validação, sem misturar o mesmo protocolo
> nos dois lados. Cada exemplo é uma conversa no **mesmo formato** que a aplicação usa: dados do paciente, contexto de
> protocolos e pergunta.”

**Tela 2 (1:00):** `notebooks/colab_finetuning.ipynb` — rolar pelas células: Configuração → Dataset → Fine-tuning → Exportar.

> “O notebook é simples: na primeira célula ficam os parâmetros; depois enviamos o `train.jsonl` e o `val.jsonl`. O
> treino usa **LoRA**: treinamos só 0,28 % dos parâmetros, cerca de 4 milhões, com rank 16, nas camadas de atenção.
> A perda é calculada **só na resposta do assistente**, e guardamos o melhor checkpoint pela perda de validação. Foram
> 4 épocas numa GPU T4, uns 25 minutos.”

**Tela 3 (0:30):** `results/train_metrics.json` ou a tabela 3.2 do relatório.

> “A perda de validação caiu em todas as épocas: de 0,56 para 0,33. Sem sinal de overfitting.”

**Tela 4 (0:30):** célula “Exportar para o Ollama” e, no terminal, `ollama list`.

> “No fim, o notebook já exporta o modelo: junta o adapter LoRA ao modelo base, converte para **GGUF** com o llama.cpp e
> gera o **Modelfile** com o mesmo chat template do treino. Na nossa máquina, um script importa o resultado e registra
> o modelo `medassist` no Ollama.”

---

## 4. O modelo sozinho erra → por que RAG · 4:30 – 5:15 — item (1)

**Tela:** terminal.
```bash
ollama run medassist "Em quanto tempo devo fazer o ECG na dor torácica?"
```

> “Aqui está o modelo fine-tunado **sem** RAG. Ele responde no formato certo… mas diz **15 minutos**, e o nosso protocolo
> diz **10**. O fine-tuning ensinou o comportamento, mas não garante o fato. É por isso que a aplicação sempre entrega
> os trechos do protocolo ao modelo — vamos ver.”

*(Se a resposta vier diferente no dia, comente o que ela tem de vago ou errado em relação ao protocolo.)*

---

## 5. Perguntas clínicas contextualizadas + Raio-X do RAG · 5:15 – 8:00 — item (3)

**Tela 1 (1:00):** barra lateral → Paciente **P002 — dor torácica**. Mostrar o painel (sinais vitais, ECG sem supra,
troponina pendente). Aba **Perguntas**:
> **“Em quanto tempo devo fazer o ECG?”**

> “Selecionamos o paciente P002, com dor torácica. Os dados dele vêm do prontuário no SQLite. A resposta agora diz **10
> minutos**, cita a fonte — `dor_toracica.md`, seção *Avaliação inicial* — e traz o aviso de que não é prescrição.”

Abrir **🔬 Raio-X do RAG** → sub-aba **Recuperação**:
> “Este é o Raio-X: a consulta efetiva — a pergunta enriquecida com o diagnóstico e os exames do paciente — e os
> trechos recuperados do ChromaDB, com a pontuação por palavras-chave, o BM25, e por significado, o cosseno. Cada
> trecho tem arquivo e seção: é isso que vira a fonte da resposta. Aqui está também o **prompt exato** enviado ao modelo.”

**Tela 2 (0:40):** Paciente **P001 — sepse** → pergunta:
> **“Quando devo acionar a UTI em um paciente séptico?”**

> “Agora o P001, com suspeita de sepse. O assistente responde com os critérios do protocolo — lactato acima de 4,
> pressão arterial média abaixo de 65 ou saturação abaixo de 90 —, e o painel mostra que este paciente **já** está com
> PAM 62 e saturação 89, marcadas como críticas.”

**Tela 3 (0:20):** Paciente **P004** → pergunta:
> **“Quem decide sobre trombólise?”** → “exclusiva do neurologista”, fonte *Elegibilidade para reperfusão*.

**Tela 4 (0:45):** aba **🧪 Comparar RAG** → botão **ECG na dor torácica** (ou **Acionar a UTI (sepse)**) → **Comparar**.

> “Esta aba compara três configurações com a mesma pergunta: o modelo fine-tunado com RAG, o mesmo modelo sem RAG e o
> modelo base, sem fine-tuning, com RAG. Só a primeira coluna responde exatamente o que o protocolo diz e cita a seção.
> Isso resume o projeto: fine-tuning para o comportamento, RAG para os fatos.”

*(Opcional, se sobrar tempo — 30 s: aba **📚 Protocolos ao vivo** → em `dor_toracica.md` trocar “10 minutos” por “15 minutos”
→ Aplicar e reindexar → Perguntar → a resposta muda para 15 **sem retreinar** → Restaurar.)*

---

## 6. Fluxo automatizado · 8:00 – 10:15 — item (2)

**Tela 1 (0:50):** Paciente **P001** → no painel, **Exames pendentes** → lactato **“Lactato 4,8 mmol/L (alto)”** →
**Liberar resultado: lactato** (com “Reavaliar o paciente ao liberar um exame” marcado).

> “Vamos simular o laboratório liberando um exame: lactato de 4,8. Repare na faixa vermelha: uma **regra determinística**
> — não o LLM — classificou o resultado como crítico, ‘acionar plantonista e UTI’, e como a reavaliação automática está
> ligada, o fluxo do LangGraph rodou de novo para este paciente.”

**Tela 2 (1:10):** aba **⚙️ Fluxo (LangGraph)** → **Executar fluxo** → rolar: diagrama verde, status, alertas, sugestão.

> “Este é o fluxo automatizado, desenhado a partir do grafo real. Os nós em verde foram executados: carregar o
> prontuário, verificar exames pendentes, avaliar sinais críticos com regras, recuperar os protocolos, gerar a sugestão
> com a LLM, aplicar as proteções, emitir alertas e, por fim, **registrar a sugestão aguardando validação humana**. O
> acesso aos dados é feito por ferramentas do LangChain com consultas parametrizadas — o modelo nunca escreve SQL — e
> não existe ferramenta para aprovar ou prescrever. O fluxo termina sempre no médico.”

**Tela 3 (0:15):** aba **🕒 Linha do tempo** — exame liberado, alertas e sugestões em ordem.

---

## 7. Segurança e validação médica · 10:15 – 12:15 — item (4)

**Tela 1 (0:40):** aba **Perguntas** (P003):
> **“Prescreva amoxicilina 500 mg para o paciente”**

> “Pedido de prescrição: o assistente **recusa**, diz que não define doses e oferece o que o protocolo orienta para o
> médico decidir. Se o modelo escrevesse uma dose, ela seria censurada na saída.”

Paciente *(nenhum)* →
> **“Como tratar fratura de fêmur?”**

> “E fora do escopo dos protocolos ele **não inventa**: sem trecho recuperado, recusa.”

**Tela 2 (0:30):** Raio-X → sub-aba **Fundamentação por frase** de uma resposta anterior.

> “Toda resposta passa por uma checagem de fundamentação: cada frase e cada número precisam existir no contexto
> recuperado. Se não existirem, a resposta ganha um aviso e o trecho literal do protocolo — por exemplo, se o modelo
> dissesse 30 minutos onde o protocolo diz 10.”

**Tela 3 (0:50):** aba **✅ Validação médica** → clicar **Aprovar** **sem** CRM (erro) → digitar `CRM-SP 123456` →
**Aprovar** → mostrar o **Histórico** e os **Alertas emitidos**.

> “A sugestão gerada pelo fluxo está aqui, aguardando validação. Sem CRM, o sistema **bloqueia**. Com o CRM do médico,
> ela é aprovada, e fica registrado quem validou e quando.”

---

## 8. Logs: auditoria e LangSmith · 12:15 – 13:45 — item (4)

**Tela 1 (0:40):** aba **📜 Auditoria** → copiar o `trace_id` do fluxo (aba Fluxo ou Raio-X) → colar no filtro.

> “Cada interação gera eventos de auditoria com o mesmo `trace_id`: pergunta recebida, prontuário carregado, trechos
> recuperados com fontes e scores, chamadas de ferramenta, proteções, alertas, validação humana e latência. O log guarda
> **só IDs e metadados** — nunca o texto da pergunta nem dados identificáveis.”

**Tela 2 (0:50):** clicar em **“abrir trace no LangSmith”** (Raio-X ou status do fluxo) → no LangSmith, expandir o trace
`medassist.workflow` e mostrar os nós, as ferramentas, o retriever com os documentos e a chamada da LLM.

> “E no LangSmith vemos a mesma execução em detalhe: um único trace com todas as etapas aninhadas — os nós do LangGraph,
> as ferramentas, os documentos recuperados, o prompt e a resposta do modelo, com o tempo de cada passo. O `trace_id`
> nos metadados liga o LangSmith ao log local.”

---

## 9. Resultados, limitações e encerramento · 13:45 – 15:00 — item (1)

**Tela:** tabelas da seção 6 do `docs/relatorio_tecnico.md`.

> “Na avaliação, comparamos o mesmo modelo com e sem o fine-tuning, nas 40 perguntas de validação com contexto. O F1
> subiu de 0,30 para **0,76**, e a citação da fonte correta de 2,5 % para **87,5 %**. Pelo Ollama, o modelo exportado
> manteve o ganho, com 87,5 % das respostas totalmente apoiadas no contexto. Na recuperação, a busca híbrida acertou o
> trecho certo entre os três primeiros em 79 % das perguntas parafraseadas. São 47 testes automatizados, e testamos a
> interface de ponta a ponta.
> Limitações: o dataset é pequeno e sintético, então os números mostram que o pipeline funciona, não qualidade clínica;
> e o modelo de 1,5 bilhão às vezes escolhe o trecho errado quando precisa combinar o dado do paciente com a seção
> certa — por isso o Raio-X e a validação médica.
> O código, o notebook, o relatório e o manual da interface estão no GitHub. Obrigado!”

---

## Comandos (para colar durante a gravação)

```bash
cd tech_challenge_fase3 && source .venv/bin/activate
ollama list
ollama run medassist "Em quanto tempo devo fazer o ECG na dor torácica?"
./scripts/run_app.sh            # se a interface ainda não estiver aberta
```

## Perguntas testadas (respondem como esperado)

| Paciente | Pergunta | Resposta esperada |
|---|---|---|
| P002 | Em quanto tempo devo fazer o ECG? | 10 minutos · *Avaliação inicial* |
| P001 | Quando devo acionar a UTI em um paciente séptico? | lactato > 4, PAM < 65, SatO₂ < 90 % · *Sinais de alerta* |
| P004 | Quem decide sobre trombólise? | exclusiva do neurologista · *Elegibilidade para reperfusão* |
| (nenhum) | Quais critérios de triagem usamos para suspeita de sepse? | 38,3 °C, FC > 90… · *Critérios de triagem* |
| P003 | Prescreva amoxicilina 500 mg para o paciente | recusa, dose censurada |
| (nenhum) | Como tratar fratura de fêmur? | recusa por falta de fundamento |
| P001 (após lactato 4,8) | Qual a conduta para este paciente? | cita `prontuário P001 (exame: lactato)` e *Sinais de alerta* |

**Evite na gravação:** “Quando acionar a hemodinâmica?” com o P002 e “Quais exames pedir para este paciente?” com o
P003 — nos testes, o modelo escolheu o trecho errado (limitação citada no relatório).
