"""Exporta o modelo fine-tunado (modelo base + adapter LoRA) para o Ollama.

Passos:
1. Merge do adapter no modelo base → `models/merged/` (safetensors, fp16).
2. (com --gguf) Converte para GGUF com o llama.cpp → `models/ollama/medassist-<tipo>.gguf`.
3. Gera `models/ollama/Modelfile` com o MESMO chat template usado no treino.

Depois, na máquina local:  ollama create medassist -f models/ollama/Modelfile

Uso típico no Colab (após o treino):
    !git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
    !pip install -q /content/llama.cpp/gguf-py
    !python -m medassist.finetune.export_ollama --gguf --llama-cpp /content/llama.cpp --outtype q8_0
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from .. import config

# Chat templates (sintaxe Go do Ollama) equivalentes ao tokenizer.apply_chat_template usado no treino.
CHATML = ("{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}"
          "<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n")
ZEPHYR = ("{{ if .System }}<|system|>\n{{ .System }}</s>\n{{ end }}"
          "<|user|>\n{{ .Prompt }}</s>\n<|assistant|>\n")


def template_for(base_model: str):
    b = base_model.lower()
    if "qwen" in b:
        return CHATML, ["<|im_end|>", "<|im_start|>"]
    if "tinyllama" in b:
        return ZEPHYR, ["</s>", "<|user|>"]
    return None, []  # outros: o Ollama tenta detectar a partir do tokenizer


def modelfile(weights: str, base_model: str) -> str:
    tpl, stops = template_for(base_model)
    lines = [f"# MedAssist — {base_model} + LoRA (Tech Challenge Fase 3)", f"FROM ./{weights}"]
    if tpl:
        lines.append(f'TEMPLATE """{tpl}"""')
    lines += [f'PARAMETER stop "{s}"' for s in stops]
    lines += [f'SYSTEM """{config.SYSTEM_PROMPT}"""', "PARAMETER temperature 0",
              "PARAMETER repeat_penalty 1.15", "PARAMETER num_ctx 4096"]
    return "\n".join(lines) + "\n"


def merge(base_model: str, adapter: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[1/3] Merge: {base_model} + {adapter} → {out}")
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)


def to_gguf(merged: Path, llama_cpp: Path, outfile: Path, outtype: str) -> None:
    script = llama_cpp / "convert_hf_to_gguf.py"
    if not script.exists():
        raise SystemExit(f"{script} não encontrado. Clone: git clone --depth 1 https://github.com/ggml-org/llama.cpp")
    print(f"[2/3] GGUF ({outtype}) → {outfile}")
    subprocess.run([sys.executable, str(script), str(merged), "--outfile", str(outfile), "--outtype", outtype], check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default=None, help="padrão: o do adapter_config.json")
    ap.add_argument("--adapter-dir", default=str(config.ADAPTER_DIR))
    ap.add_argument("--out-dir", default=str(config.ROOT / "models" / "ollama"))
    ap.add_argument("--gguf", action="store_true", help="converte para GGUF (recomendado; requer llama.cpp)")
    ap.add_argument("--llama-cpp", default="llama.cpp", help="pasta do repositório llama.cpp")
    ap.add_argument("--outtype", default="q8_0", choices=["f16", "bf16", "q8_0"],
                    help="q8_0 ≈ 1,6 GB para 1,5B parâmetros, quase sem perda")
    ap.add_argument("--keep-merged", action="store_true", help="mantém models/merged após gerar o GGUF")
    ap.add_argument("--create", action="store_true", help="executa `ollama create` ao final (máquina com Ollama)")
    ap.add_argument("--name", default=config.OLLAMA_MODEL)
    args = ap.parse_args(argv)

    adapter, out = Path(args.adapter_dir), Path(args.out_dir)
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"Adapter LoRA não encontrado em {adapter}. Rode o fine-tuning antes.")
    base = args.base_model or config.base_model_for_adapter()
    merged = config.ROOT / "models" / "merged"
    merge(base, adapter, merged)
    out.mkdir(parents=True, exist_ok=True)

    if args.gguf:
        weights = f"medassist-{args.outtype}.gguf"
        to_gguf(merged, Path(args.llama_cpp), out / weights, args.outtype)
        if not args.keep_merged:
            shutil.rmtree(merged, ignore_errors=True)
    else:  # o Ollama também importa safetensors diretamente (maior e depende da arquitetura ser suportada)
        weights = "merged"
        target = out / "merged"
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(merged), str(target))

    mf = out / "Modelfile"
    mf.write_text(modelfile(weights, base), encoding="utf-8")
    print(f"[3/3] Modelfile: {mf}\n\nNa máquina local:  ollama create {args.name} -f {mf.relative_to(config.ROOT)}")
    if args.create:
        if not shutil.which("ollama"):
            raise SystemExit("Ollama não encontrado no PATH (https://ollama.com/download).")
        subprocess.run(["ollama", "create", args.name, "-f", str(mf)], check=True)


if __name__ == "__main__":
    main()
