"""Krok 4.6 - ewaluacja zero-shot (model bez dostrajania) na zbiorze WALIDACYJNYM.

Test NIE jest tu używany - zgodnie z deklaracją oceniamy go jednorazowo na końcu.
Uruchomienie (z folderu projekt/):  python -m scripts.zero_shot
"""
import json
import time

import numpy as np
import torch
import transformers

from src.data import LABEL_NAMES, PROJECT_DIR, load_splits
from src.prompt import MAX_SEQ_LEN, MODEL_ID, MODEL_REVISION, SYSTEM_PROMPT, PromptFormatter, load_tokenizer
from src.scoring import load_model, run_evaluation

OUT_PATH = PROJECT_DIR / "results" / "zero_shot_val.json"
BATCH_SIZE = 16  # newsów na batch (= 64 sekwencje)

# 1. Dane, tokenizer, model (fp16 - tak jak w eksperymentach).
val = load_splits()["val"]
fmt = PromptFormatter(load_tokenizer())
model = load_model(dtype=torch.float16)

# 2. Ewaluacja z pomiarem czasu i szczytowej pamięci GPU.
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.perf_counter()
result = run_evaluation(model, fmt, val, batch_size=BATCH_SIZE)
torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
peak_gb = torch.cuda.max_memory_allocated() / 1e9

# 3. Zapis: metadane + metryki + wyniki per przykład (bez tekstów newsów).
output = {
    "run": "zero_shot",
    "split": "val",
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "dtype": "float16",
    "max_seq_len": MAX_SEQ_LEN,
    "system_prompt": SYSTEM_PROMPT,
    "batch_size_news": BATCH_SIZE,
    "gpu": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "eval_seconds": round(elapsed, 2),
    "peak_vram_gb": round(peak_gb, 3),
    **result,
}
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(output, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

# 4. Podsumowanie w terminalu.
print()
print(f"Zapisano: {OUT_PATH}")
print(f"Czas ewaluacji: {elapsed:.1f} s ({1000 * elapsed / result['n']:.1f} ms/przykład, "
      f"GPU: {output['gpu']}), szczytowa pamięć: {peak_gb:.2f} GB")
print()
print(f"[SUMA - wynik główny]       accuracy {result['accuracy']:.4f} | makro-F1 {result['macro_f1']:.4f}")
print(f"[ŚREDNIA - kontrola]        accuracy {result['accuracy_mean_norm']:.4f} | "
      f"makro-F1 {result['macro_f1_mean_norm']:.4f}")
print(f"Zgodność predykcji suma vs średnia: {result['agreement_sum_vs_mean']:.4f}")
print()
print("F1 per klasa (suma):", {k: round(v, 3) for k, v in result["f1_per_class"].items()})
print()
print("Macierz pomyłek (wiersz = prawdziwa, kolumna = przewidziana):")
print(" " * 10 + "".join(f"{n:>10}" for n in LABEL_NAMES))
for name, row in zip(LABEL_NAMES, result["confusion"]):
    print(f"{name:>10}" + "".join(f"{v:>10d}" for v in row))
print()
print("Średni rozkład softmax (wiersz = prawdziwa klasa):")
print(" " * 10 + "".join(f"{n:>10}" for n in LABEL_NAMES))
for name, row in zip(LABEL_NAMES, result["prob_confusion"]):
    print(f"{name:>10}" + "".join(f"{v:>10.3f}" for v in row))

# 5. Ile predykcji 'na korzyść' każdej klasy zmienia średnia względem sumy.
scores_sum = np.array(result["per_example"]["score_sum"])
pred_sum = scores_sum.argmax(1)
pred_mean = (scores_sum / np.array([len(ids) for ids in fmt.label_ids])).argmax(1)
print()
print("Rozkład predykcji (ile razy przewidziano klasę):")
print("   suma:   ", dict(zip(LABEL_NAMES, np.bincount(pred_sum, minlength=4).tolist())))
print("   średnia:", dict(zip(LABEL_NAMES, np.bincount(pred_mean, minlength=4).tolist())))