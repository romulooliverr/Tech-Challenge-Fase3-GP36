#!/usr/bin/env bash
# Sobe a interface web do MedAssist em http://localhost:8501
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=src PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false
exec streamlit run app/streamlit_app.py --server.headless true --server.address localhost --server.port 8501 --browser.gatherUsageStats false "$@"
