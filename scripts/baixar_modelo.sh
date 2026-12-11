#!/usr/bin/env bash
# Baixa o modelo fine-tunado (publicado no Release do GitHub) e registra "medassist" no Ollama.
#
# Uso:  ./scripts/baixar_modelo.sh
# Requisitos: Ollama instalado e rodando (https://ollama.com/download), curl e unzip.
#
# O arquivo (~1,6 GB) traz o adapter LoRA, o modelo em GGUF + Modelfile e as métricas do treino.
# Para usar outro endereço: MEDASSIST_MODELO_URL=https://... ./scripts/baixar_modelo.sh
set -euo pipefail
cd "$(dirname "$0")/.."

URL="${MEDASSIST_MODELO_URL:-https://github.com/romulooliverr/Tech-Challenge-Fase3-GP36/releases/download/modelo-v4/resultado_treino_v4.zip}"
ZIP="resultado_treino_v4.zip"

if [ -f "$ZIP" ]; then
  echo "==> $ZIP já existe, pulando o download"
else
  echo "==> Baixando o modelo fine-tunado (~1,6 GB) de:"
  echo "    $URL"
  curl -fL --progress-bar -o "$ZIP.part" "$URL"
  mv "$ZIP.part" "$ZIP"
fi

exec ./scripts/importar_modelo_colab.sh "$ZIP"
