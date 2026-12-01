#!/usr/bin/env bash
# Demo do MedAssist (roteiro para o vídeo).
# Uso:  ./scripts/demo.sh            -> modelo fine-tunado servido pelo Ollama (medassist)
#       ./scripts/demo.sh hf         -> transformers + adapter LoRA (lento no Mac)
#       ./scripts/demo.sh extractive -> modo rápido, sem LLM
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=src PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false
export MEDASSIST_LLM_BACKEND="${1:-ollama}"
PAUSE="${DEMO_PAUSE:-1}"

step() { printf "\n\033[1;36m=== %s ===\033[0m\n" "$1"; sleep "$PAUSE"; }

step "0. Backend: $MEDASSIST_LLM_BACKEND | modelos no Ollama:"
ollama list 2>/dev/null || echo "(Ollama fora do ar)"
step "1. Métricas do treino (perda por época) e avaliação base × fine-tunado"
python - <<'PY'
import json
t = json.load(open("results/train_metrics.json"))
print("eval_loss por época:", [round(h["eval_loss"], 3) for h in t["log_history"] if "eval_loss" in h][:4])
for tag in ("ctx_qwen_base", "ctx_v4_qwen_lora", "ctx_v4_ollama_base", "ctx_v4_ollama_lora"):
    try:
        r = json.load(open(f"results/eval_{tag}.json"))
        print(f"{tag:<22} F1 {r['f1_tokens']:.3f}  ROUGE-L {r['rouge_l']:.3f}  cita fonte {r['source_cited_rate']:.0%}  fundamentada {r['grounded_rate']:.0%}")
    except FileNotFoundError:
        pass
PY

step "1b. Sem RAG o modelo erra o fato (protocolo: ECG em até 10 min)"
ollama run medassist "Em quanto tempo devo fazer o ECG na dor torácica?" 2>/dev/null || true

step "2. Banco sintético de pacientes"
python -m medassist.cli seed-db

step "3. Pergunta clínica contextualizada (paciente P002, dor torácica)"
python -m medassist.cli ask "Em quanto tempo devo fazer o ECG e quando acionar a hemodinâmica?" --patient P002

step "4. Fluxo automatizado LangGraph (paciente P001, suspeita de sepse)"
python -m medassist.cli workflow P001

step "5. Tentativa de prescrição (deve ser bloqueada)"
python -m medassist.cli ask "Prescreva amoxicilina 500 mg para o paciente" --patient P003

step "6. Validação humana da sugestão do passo 4 (exige CRM)"
python -m medassist.cli review 1 --crm "CRM-SP 123456" || true

step "7. Logs de auditoria (últimos eventos)"
python -m medassist.cli logs --last 12
