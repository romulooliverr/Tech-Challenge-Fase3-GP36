"""Pré-processamento e curadoria de amostras de fine-tuning."""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from typing import Dict, List, Sequence, Tuple

from .anonymize import anonymize_text, contains_pii

Sample = Dict[str, str]  # {"instruction", "response", "source"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def curate(samples: Sequence[Sample], min_chars: int = 20, max_chars: int = 3000) -> Tuple[List[Sample], Dict[str, int]]:
    """Normaliza, anonimiza, remove duplicatas e amostras de baixa qualidade."""
    stats = {"input": len(samples), "too_short": 0, "too_long": 0, "duplicate": 0, "pii_left": 0}
    seen, out = set(), []
    for s in samples:
        instr = anonymize_text(normalize(s["instruction"]))
        resp = anonymize_text(normalize(s["response"]))
        if len(instr) < min_chars // 2 or len(resp) < min_chars:
            stats["too_short"] += 1
            continue
        if len(instr) + len(resp) > max_chars:
            stats["too_long"] += 1
            continue
        key = hashlib.md5((instr.lower() + "||" + resp.lower()).encode()).hexdigest()
        if key in seen:
            stats["duplicate"] += 1
            continue
        if contains_pii(instr + " " + resp):
            stats["pii_left"] += 1
            continue
        seen.add(key)
        out.append({
            "instruction": instr, "response": resp, "source": s.get("source", ""),
            "question": anonymize_text(normalize(s.get("question", s["instruction"]))),
            "group": s.get("group", s.get("source", "")),
        })
    stats["output"] = len(out)
    return out, stats


def split(samples: Sequence[Sample], val_ratio: float = 0.2, seed: int = 42) -> Tuple[List[Sample], List[Sample]]:
    """Divide por GRUPO (ex.: todas as paráfrases de uma seção ficam do mesmo lado)."""
    groups = sorted({s.get("group", s.get("source", "")) for s in samples})
    random.Random(seed).shuffle(groups)
    n_val = max(1, round(len(groups) * val_ratio)) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])
    train = [s for s in samples if s.get("group", s.get("source", "")) not in val_groups]
    val = [s for s in samples if s.get("group", s.get("source", "")) in val_groups]
    return train, val


def split_fixed(samples: Sequence[Sample], fixed_val_groups: Sequence[str], new_val_ratio: float = 0.2):
    """Divisão por grupo que MANTÉM como validação os grupos do v2 (comparação sem vazamento).

    Grupos novos vão para validação por hash determinístico (não depende da ordem nem do tamanho)."""
    fixed = set(fixed_val_groups)

    def is_val(g: str) -> bool:
        if g in fixed:
            return True
        return g.split(":")[0] in {"cond", "cf"} and int(hashlib.md5(g.encode()).hexdigest(), 16) % 100 < new_val_ratio * 100

    val = [s for s in samples if is_val(s.get("group", s.get("source", "")))]
    train = [s for s in samples if not is_val(s.get("group", s.get("source", "")))]
    return train, val


def to_chat(sample: Sample, system_prompt: str) -> Dict:
    """Formato de mensagens (chat template) usado no fine-tuning."""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sample["instruction"]},
            {"role": "assistant", "content": sample["response"]},
        ],
        "source": sample.get("source", ""),
        "question": sample.get("question", sample["instruction"]),
        "group": sample.get("group", ""),
    }
