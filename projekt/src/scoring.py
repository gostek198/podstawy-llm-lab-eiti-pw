"""Ewaluacja przez punktowanie etykiet (etap 4, deklaracja p. 4).

Dla newsa z promptem P i każdej etykiety y = (t1, ..., tk, <|im_end|>):
    score_sum(y)  = sum_i log p(t_i | P, t_<i)        (teacher forcing)  -> wynik główny
    score_mean(y) = score_sum(y) / liczba tokenów y                      -> kontrola wrażliwości
    predykcja = argmax_y; softmax(score_sum) = rozkład nad klasami (macierz pomyłek).

Implementacja: dla każdego newsa batch 4 sekwencji (P + etykieta), jedno przejście przez model,
padding z prawej. Logity liczone tylko na pozycjach przewidujących tokeny etykiet
(dekoder -> wybrane pozycje -> lm_head), log_softmax w fp32.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.metrics import summarize
from src.prompt import MODEL_ID, MODEL_REVISION, PromptFormatter


def load_model(dtype: torch.dtype = torch.float16, device: str = "cuda"):
    """Qwen2.5-0.5B-Instruct (przypięta rewizja), w trybie ewaluacji."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=dtype,
                                                 use_kernels=False)  # bez 'hub kernels' 
    return model.to(device).eval()


@torch.inference_mode()
def score_batch(model, fmt: PromptFormatter, news_list: list[str]) -> torch.Tensor:
    """Zwraca tensor [len(news_list), 4] z score_sum (fp32, CPU)."""
    device = next(model.parameters()).device
    n_labels = len(fmt.label_ids)

    # 1. Sekwencje: dla każdego newsa 4 x (prompt + etykieta z <|im_end|>).
    seqs, starts = [], []
    for news in news_list:
        prompt_ids, _ = fmt.encode_prompt(news)
        for label_ids in fmt.label_ids:
            seqs.append(prompt_ids + label_ids)
            starts.append(len(prompt_ids))           # pozycja pierwszego tokenu etykiety

    # 2. Padding z prawej strony + maska uwagi.
    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), fmt.tok.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, : len(s)] = 1
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)

    # 3. Stany ukryte z dekodera (bez liczenia logitów dla wszystkich pozycji).
    hidden = model.get_decoder()(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    # 4. Pozycje przewidujące tokeny etykiet: token na pozycji p przewiduje logit z pozycji p-1.
    rows, positions, targets = [], [], []
    for i, (seq, start) in enumerate(zip(seqs, starts)):
        for p in range(start, len(seq)):
            rows.append(i)
            positions.append(p - 1)
            targets.append(seq[p])
    rows_t = torch.tensor(rows, device=device)
    pos_t = torch.tensor(positions, device=device)
    targets_t = torch.tensor(targets, device=device)

    # 5. lm_head tylko na tych pozycjach, log_softmax w fp32, log p(prawdziwego tokenu).
    logits = model.get_output_embeddings()(hidden[rows_t, pos_t]).float()        # [N, V]
    token_logp = F.log_softmax(logits, dim=-1).gather(1, targets_t[:, None]).squeeze(1)

    # 6. Suma po tokenach każdej sekwencji -> [liczba newsów, 4].
    seq_scores = torch.zeros(len(seqs), device=device, dtype=torch.float32)
    seq_scores.index_add_(0, rows_t, token_logp)
    return seq_scores.view(len(news_list), n_labels).cpu()


def score_texts(model, fmt: PromptFormatter, texts: list[str], batch_size: int = 16,
                progress: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca (score_sum, score_mean), oba o kształcie [len(texts), 4]."""
    from tqdm.auto import tqdm

    chunks = range(0, len(texts), batch_size)
    parts = [score_batch(model, fmt, texts[b: b + batch_size])
             for b in tqdm(chunks, desc="ewaluacja", disable=not progress)]
    scores_sum = torch.cat(parts).numpy()
    label_lengths = np.array([len(ids) for ids in fmt.label_ids], dtype=np.float64)
    scores_mean = scores_sum / label_lengths
    return scores_sum, scores_mean


def run_evaluation(model, fmt: PromptFormatter, part: dict, batch_size: int = 16,
                   progress: bool = True) -> dict:
    """Ewaluacja części podziału (słownik z load_splits): metryki + wyniki per przykład."""
    scores_sum, scores_mean = score_texts(model, fmt, part["text"], batch_size, progress)
    result = summarize(part["label"], scores_sum, scores_mean)
    result["per_example"] = {
        "index": list(part["index"]),
        "label": list(part["label"]),
        "score_sum": scores_sum.round(6).tolist(),
    }
    return result