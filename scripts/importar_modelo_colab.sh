#!/usr/bin/env bash
# Importa o resultado do treino feito no Colab e registra o modelo no Ollama.
#
# Uso:  ./scripts/importar_modelo_colab.sh ~/Downloads/resultado_treino_v4.zip [~/Downloads/medassist-q8_0.gguf]
#
# - O zip traz models/lora-adapter, models/ollama/Modelfile e results/ (métricas).
# - O GGUF (~1,6 GB) pode vir dentro do zip ou separado (ex.: baixado do Google Drive): passe o caminho
#   como 2º argumento.
set -euo pipefail
cd "$(dirname "$0")/.."

ZIP="${1:?informe o caminho do resultado_treino_*.zip baixado do Colab}"
GGUF="${2:-}"
NAME="${MEDASSIST_OLLAMA_MODEL:-medassist}"
BASE="${MEDASSIST_OLLAMA_BASE_MODEL:-qwen2.5:1.5b-instruct}"

echo "==> Extraindo modelos e métricas de $ZIP (logs locais são preservados)"
unzip -o -q "$ZIP" 'models/*' 'results/*' -d . || true
[ -n "$GGUF" ] && { mkdir -p models/ollama; cp -v "$GGUF" models/ollama/; }

ls models/lora-adapter/adapter_config.json >/dev/null 2>&1 && echo "✔ adapter LoRA em models/lora-adapter" \
  || echo "⚠ adapter LoRA não encontrado no zip"
[ -f models/ollama/Modelfile ] || { echo "✘ models/ollama/Modelfile não encontrado — rode a célula de exportação no Colab"; exit 1; }
WEIGHTS=$(sed -n 's#^FROM \./##p' models/ollama/Modelfile)
[ -e "models/ollama/$WEIGHTS" ] || { echo "✘ models/ollama/$WEIGHTS não encontrado — passe o .gguf como 2º argumento"; exit 1; }

command -v ollama >/dev/null || { echo "✘ Ollama não instalado: https://ollama.com/download"; exit 1; }
ollama list >/dev/null 2>&1 || { echo "✘ Ollama não está rodando: abra o app ou rode 'ollama serve'"; exit 1; }

echo "==> Registrando '$NAME' no Ollama"
ollama create "$NAME" -f models/ollama/Modelfile
echo "==> Baixando o modelo base para a comparação 'sem fine-tuning' ($BASE)"
ollama pull "$BASE" || echo "⚠ não foi possível baixar $BASE (a aba Comparar RAG ficará sem o modelo base)"

echo "==> Teste rápido"
ollama run "$NAME" "Em quanto tempo devo fazer o ECG na dor torácica?" | head -n 8 || true
echo
echo "Pronto. Rode a interface com:  ./scripts/run_app.sh   (backend 'ollama' na barra lateral)"
