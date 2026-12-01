"""Fábrica de LLM compatível com LangChain.

- Backend "hf": modelo base + adapter LoRA fine-tunado (HuggingFacePipeline).
- Backend "ollama": o MESMO modelo fine-tunado, exportado do Colab em GGUF e servido pelo Ollama
  (`python -m medassist.finetune.export_ollama` + `ollama create medassist`). Mais leve no Mac.
- Backend "extractive": fallback determinístico sem GPU, que responde somente com
  trechos do CONTEXTO recuperado (útil para testes/CI e demonstração do fluxo).
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, List, Optional, Tuple

from langchain_core.language_models.llms import LLM

from .. import config


_GENERIC = {"devo", "deve", "quando", "como", "qual", "quais", "paciente", "pacientes", "protocolo", "interno", "sobre", "quanto", "tempo"}


def split_prompt(prompt: str) -> Tuple[str, str]:
    """Separa o prompt LCEL em (system, user): o MESMO formato de mensagens usado no fine-tuning."""
    user = prompt[len(config.SYSTEM_PROMPT):] if prompt.startswith(config.SYSTEM_PROMPT) else prompt
    return config.SYSTEM_PROMPT, re.sub(r"\s*RESPOSTA:\s*$", "", user).strip()


class ExtractiveLLM(LLM):
    """Resposta extrativa: devolve as primeiras frases relevantes do contexto."""

    max_sentences: int = 4

    @property
    def _llm_type(self) -> str:
        return "extractive-fallback"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager: Any = None, **kw: Any) -> str:
        m = re.search(r"CONTEXTO DE PROTOCOLOS:\n(.*?)\n\nPERGUNTA:", prompt, re.S)
        ctx = m.group(1) if m else ""
        q = re.search(r"PERGUNTA:\s*(.*)", prompt, re.S)
        qwords = {w for w in re.findall(r"\w{3,}", (q.group(1) if q else "").lower())} - _GENERIC
        # resultados de exames do paciente (prontuário) sempre aparecem na resposta
        exam_lines = [re.sub(r"^\[[^\]]*\]\s*", "", l) for l in ctx.split("\n") if l.startswith("[prontuario#")]
        ctx = "\n".join(l for l in ctx.split("\n") if not l.startswith("[prontuario#"))
        ctx = re.sub(r"^\[[^\]]*\]\s*", "", ctx, flags=re.M)  # remove tags [fonte#seção]
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", ctx) if len(s.strip()) > 25]
        scored = sorted(sents, key=lambda s: -len(qwords & set(re.findall(r"\w{3,}", s.lower()))))
        picked = [s for s in scored[: self.max_sentences] if qwords & set(re.findall(r"\w{3,}", s.lower()))]
        if not picked:  # sem sobreposição lexical: usa o trecho mais bem ranqueado pelo BM25
            first = ctx.strip().split("\n")[0] if ctx.strip() else ""
            picked = [first] if first else []
        if not picked:
            return "Não encontrei informação suficiente nos protocolos internos para responder."
        head = ("Resultados do prontuário: " + " ".join(exam_lines) + "\n\n") if exam_lines else ""
        return head + " ".join(picked)


class ChatHFLLM(LLM):
    """LLM HF + LoRA que aplica o MESMO chat template usado no fine-tuning.

    Receber o prompt cru do LangChain sem o template causa degeneração (o modelo repete o
    prompt), pois o treino foi feito em formato de mensagens system/user/assistant.
    """

    model: Any = None
    tokenizer: Any = None
    max_new_tokens: int = 220
    device: str = "cpu"

    @property
    def _llm_type(self) -> str:
        return "chat-hf-lora"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager: Any = None,
              adapter: bool = True, **kw: Any) -> str:
        import contextlib

        import torch

        system, user = split_prompt(prompt)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        # adapter=False: desliga o LoRA nesta chamada (modelo base) para comparar o efeito do fine-tuning
        ctx = self.model.disable_adapter() if (not adapter and hasattr(self.model, "disable_adapter")) else contextlib.nullcontext()
        with torch.no_grad(), ctx:
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      repetition_penalty=1.15, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _hf_llm():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    base = config.base_model_for_adapter()
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16 if device != "cpu" else torch.float32)
    if (config.ADAPTER_DIR / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(config.ADAPTER_DIR))  # sem merge: permite desligar o adapter
    model.to(device).eval()
    return ChatHFLLM(model=model, tokenizer=tok, device=device)


class OllamaChatLLM(LLM):
    """Modelo servido pelo Ollama, com o mesmo chat template (system/user) do treino.

    `adapter=False` (usado em `MedicalAssistant.compare`) troca para o modelo base SEM fine-tuning,
    equivalente a desligar o LoRA no backend "hf".
    """

    model: str = config.OLLAMA_MODEL
    base_model: Optional[str] = config.OLLAMA_BASE_MODEL
    base_url: str = config.OLLAMA_BASE_URL
    temperature: float = 0.0
    num_predict: int = config.OLLAMA_NUM_PREDICT

    @property
    def _llm_type(self) -> str:
        return "ollama-chat"

    @property
    def _identifying_params(self):
        return {"model": self.model, "base_model": self.base_model, "base_url": self.base_url}

    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager: Any = None,
              adapter: bool = True, **kw: Any) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_ollama import ChatOllama

        name = self.model if adapter or not self.base_model else self.base_model
        chat = ChatOllama(model=name, base_url=self.base_url, temperature=self.temperature,
                          num_predict=self.num_predict, repeat_penalty=1.15, stop=stop)
        system, user = split_prompt(prompt)
        # O run deste LLM (prompt + resposta + modelo) já aparece no trace; a chamada interna não é re-rastreada.
        return str(chat.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content).strip()


def ollama_models(base_url: Optional[str] = None, timeout: float = 2.0) -> List[str]:
    """Modelos disponíveis no servidor Ollama (levanta exceção se estiver fora do ar)."""
    url = (base_url or config.OLLAMA_BASE_URL).rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (URL configurada pelo usuário)
        return sorted(m["name"] for m in json.loads(resp.read().decode()).get("models", []))


def ollama_has(name: str, models: List[str]) -> bool:
    return any(m == name or m.split(":")[0] == name for m in models)


def get_llm(backend: Optional[str] = None, **opts: Any):
    """backend: auto|hf|ollama|extractive. opts (ollama): model, base_model, base_url, temperature."""
    backend = backend or config.LLM_BACKEND
    if backend == "auto":
        has_adapter = (config.ADAPTER_DIR / "adapter_config.json").exists()
        backend = "hf" if has_adapter else "extractive"
    if backend == "ollama":
        return OllamaChatLLM(**opts)
    return _hf_llm() if backend == "hf" else ExtractiveLLM()
