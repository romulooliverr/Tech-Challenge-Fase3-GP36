"""Fine-tuning LoRA (PEFT) de um LLM causal com os dados internos.

Uso:  python -m medassist.finetune.train --epochs 3
Requer: pip install -r requirements-train.txt (GPU recomendada; roda em Colab T4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import config


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def tokenize_chat(tokenizer, messages, max_len: int):
    """Tokeniza e mascara (label=-100) tudo exceto a resposta do assistente."""
    # Renderiza o texto e tokeniza em seguida: apply_chat_template(tokenize=True) devolve
    # BatchEncoding (não lista) em versões novas do transformers.
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    full_ids = list(tokenizer(full_text, add_special_tokens=False)["input_ids"])[:max_len]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=config.BASE_MODEL)
    ap.add_argument("--output-dir", default=str(config.ADAPTER_DIR))
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=1280)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (menos memória, mais lento)")
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Trainer, TrainingArguments)
    from datasets import Dataset

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16  # ex.: T4 (pesos em fp32 + autocast fp16)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()

    def prep(path):
        rows = [tokenize_chat(tok, r["messages"], args.max_len) for r in load_jsonl(path)]
        cut = sum(1 for r in rows if r["labels"] and len(r["input_ids"]) >= args.max_len)
        print(f"{path.name}: {len(rows)} exemplos, maior={max(len(r['input_ids']) for r in rows)} tokens, "
              f"{cut} possivelmente truncados (aumente --max-len se > 0)")
        return Dataset.from_list(rows)

    train_ds, val_ds = prep(config.TRAIN_FILE), prep(config.VAL_FILE)
    targs = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, logging_steps=5, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, report_to="none", bf16=use_bf16, fp16=use_fp16, seed=42)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()
    metrics = trainer.evaluate()
    model.save_pretrained(args.output_dir)
    import shutil
    for ck in Path(args.output_dir).glob("checkpoint-*"):  # checkpoints intermediários (otimizador etc.) não interessam
        shutil.rmtree(ck, ignore_errors=True)
    tok.save_pretrained(args.output_dir)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "train_metrics.json").write_text(
        json.dumps({"base_model": args.base_model, "log_history": trainer.state.log_history,
                    "eval": metrics}, indent=2, ensure_ascii=False))
    print("Adapter salvo em", args.output_dir)


if __name__ == "__main__":
    main()
