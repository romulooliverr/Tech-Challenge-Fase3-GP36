"""Gera o notebook do Colab (treino LoRA + avaliação + exportação para o Ollama) com o projeto embutido.

Uso (na raiz do projeto):  python scripts/build_colab_notebook.py [--out ../colab_treino_fase3_v4.ipynb]

O projeto vai embutido em base64 (zip), SEM segredos nem artefatos locais: .env, .venv, models/,
results/, logs/, data/chroma/ e data/hospital.db ficam de fora (o script aborta se achar uma chave).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {".venv", "models", "results", "logs", "notebooks", "__pycache__", ".pytest_cache", ".git"}
EXCLUDE_FILES = {".env", "hospital.db", ".DS_Store"}
EXCLUDE_SUFFIXES = {".ipynb", ".zip", ".gguf", ".safetensors", ".bin", ".pt", ".db", ".sqlite3"}
SECRET = re.compile(rb"lsv2_(pt|sk)_[0-9a-f]{20,}")


def _candidates():
    """Arquivos do projeto: os versionáveis segundo o git (respeita o .gitignore), senão todos."""
    import subprocess
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT,
                             capture_output=True, check=True).stdout.decode().split("\0")
        return sorted(ROOT / f for f in out if f and (ROOT / f).is_file())
    except (OSError, subprocess.CalledProcessError):
        return sorted(ROOT.rglob("*"))


def project_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in _candidates():
            rel = p.relative_to(ROOT)
            if (p.is_dir() or set(rel.parts) & EXCLUDE_DIRS or p.name in EXCLUDE_FILES
                    or p.suffix in EXCLUDE_SUFFIXES):
                continue
            if rel.parts[:2] == ("data", "chroma"):
                continue
            data = p.read_bytes()
            if SECRET.search(data):
                raise SystemExit(f"ABORTADO: {rel} contém uma API key — não embutir segredos no notebook.")
            z.writestr(f"tech_challenge_fase3/{rel.as_posix()}", data)
    return buf.getvalue()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def cells(b64: str) -> list:
    return [
        md("""
# MedAssist — Fine-tuning LoRA v4 + exportação para o Ollama (Tech Challenge Fase 3)
**Autocontido** (projeto e dataset embutidos). Ative a GPU: *Ambiente de execução → Alterar o tipo de ambiente
de execução → GPU T4* e use *Ambiente de execução → Executar tudo* (~40–50 min).

Etapas:
1. **Treino LoRA** do **Qwen2.5-1.5B-Instruct** com os dados internos sintéticos (protocolos, FAQ de médicos,
   modelos de laudo/receita/procedimento) — 4 épocas, melhor checkpoint pela perda de validação.
2. **Avaliação justa**: o mesmo modelo **sem** adapter × **com** adapter, no prompt exato da validação
   (paciente + contexto RAG + pergunta).
3. **Demonstração** do fluxo LangGraph com a LLM fine-tunada.
4. **Exportação para o Ollama**: merge do LoRA → **GGUF q8_0** (~1,6 GB) + `Modelfile` com o mesmo chat template do treino.
5. **Teste** do GGUF no Ollama aqui no Colab e **pacote** `resultado_treino_v4.zip` no Google Drive.

Na máquina local:
```bash
./scripts/importar_modelo_colab.sh ~/Downloads/resultado_treino_v4.zip   # registra "medassist" no Ollama
./scripts/run_app.sh                                                      # interface (RAG + ChromaDB + LangSmith)
```
"""),
        md("## 1. Preparação"),
        code("""
import torch
assert torch.cuda.is_available(), 'Sem GPU! Ative a T4 em Ambiente de execução > Alterar o tipo de ambiente de execução'
print(torch.cuda.get_device_name(0))
"""),
        code(f"PROJ_B64 = '{b64}'"),
        code("""
import base64, os, shutil, json
os.chdir('/content')
shutil.rmtree('tech_challenge_fase3', ignore_errors=True)
open('proj.zip', 'wb').write(base64.b64decode(PROJ_B64))
!unzip -q -o proj.zip
%cd /content/tech_challenge_fase3
assert 'Qwen2.5' in open('src/medassist/config.py').read(), 'código antigo!'
assert 'n_sem_contexto_ignorados' in open('src/medassist/evaluation/evaluate.py').read(), 'código antigo (avaliação sem correção)!'
assert os.path.exists('src/medassist/finetune/export_ollama.py'), 'código antigo (sem exportação para o Ollama)!'
print('versão v4 OK;', sum(1 for _ in open('data/processed/train.jsonl')), 'treino /',
      sum(1 for _ in open('data/processed/val.jsonl')), 'validação')
"""),
        code("""
!pip install -q -r requirements-train.txt
!pip uninstall -y -q torchao  # incompatível com o peft novo
os.environ['PYTHONPATH'] = 'src'
"""),
        md("## 2. Treino LoRA"),
        code("""
# 4 épocas, batch efetivo 16, melhor checkpoint pela perda de validação.
# Se der falta de memória (OOM), acrescente --grad-ckpt ao final.
!python -m medassist.finetune.train --epochs 4 --batch-size 1 --grad-accum 16 --max-len 1280
"""),
        md("## 3. Avaliação (modelo base × fine-tunado)"),
        code("""
# Baseline justo: Qwen SEM adapter (mesmo prompt, mesma validação)
!MEDASSIST_BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct MEDASSIST_ADAPTER_DIR=/content/sem_adapter python -m medassist.evaluation.evaluate --ctx --tag ctx_qwen_base
"""),
        code("""
# Modelo fine-tunado (com adapter)
!python -m medassist.evaluation.evaluate --ctx --tag ctx_v4_qwen_lora
"""),
        code("""
# Resumo comparativo + demonstração do fluxo LangGraph com a LLM fine-tunada
for t in ['ctx_qwen_base', 'ctx_v4_qwen_lora']:
    print(t, json.dumps(json.load(open(f'results/eval_{t}.json')), ensure_ascii=False))
os.environ['MEDASSIST_LLM_BACKEND'] = 'hf'
!python -m medassist.cli seed-db
!python -m medassist.cli workflow P001
"""),
        md("""
## 4. Exportar para o Ollama (GGUF)
Merge do LoRA no Qwen2.5-1.5B, conversão para GGUF `q8_0` com o script oficial do llama.cpp e `Modelfile`
(template ChatML do Qwen + prompt de sistema do MedAssist). ~3–5 min.
"""),
        code("""
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
!pip install -q /content/llama.cpp/gguf-py
!python -m medassist.finetune.export_ollama --gguf --llama-cpp /content/llama.cpp --outtype q8_0
!ls -lh models/ollama && cat models/ollama/Modelfile
"""),
        md("""
### Testar o GGUF no Ollama (aqui no Colab)
Confirma que o modelo exportado responde no formato certo antes de baixar ~1,6 GB. Mude para `False` para pular.
"""),
        code("""
TESTAR_NO_OLLAMA = True
if TESTAR_NO_OLLAMA:
    import subprocess, time
    !apt-get -qq install -y zstd > /dev/null
    !curl -fsSL https://ollama.com/install.sh | sh > /dev/null
    subprocess.Popen(['ollama', 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(8)
    !ollama create medassist -f models/ollama/Modelfile
    !ollama run medassist "Em quanto tempo devo fazer o ECG na dor torácica?"
"""),
        md("""
## 5. Empacotar e levar para a máquina local
O zip leva `models/lora-adapter`, `models/ollama` (GGUF + Modelfile), `results/` e `logs/`. Por ser grande,
o padrão é copiar para o **Google Drive** (`MeuDrive/medassist/`); o download direto também é tentado.
"""),
        code("""
SALVAR_NO_DRIVE = True
%cd /content/tech_challenge_fase3
!rm -f resultado_treino_v4.zip && zip -qr -0 resultado_treino_v4.zip models/lora-adapter models/ollama results logs
!ls -lh resultado_treino_v4.zip
if SALVAR_NO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    os.makedirs('/content/drive/MyDrive/medassist', exist_ok=True)
    shutil.copy('resultado_treino_v4.zip', '/content/drive/MyDrive/medassist/')
    print('Salvo em MeuDrive/medassist/resultado_treino_v4.zip')
from google.colab import files
files.download('resultado_treino_v4.zip')
"""),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "colab_treino_fase3_v4.ipynb"))
    args = ap.parse_args(argv)
    b64 = base64.b64encode(project_zip()).decode()
    nb = {"cells": cells(b64), "nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}}}
    Path(args.out).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Notebook gerado: {args.out} ({len(nb['cells'])} células, projeto embutido {len(b64) // 1024} KB)")


if __name__ == "__main__":
    main()
