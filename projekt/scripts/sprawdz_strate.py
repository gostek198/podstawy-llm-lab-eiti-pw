"""Poprawka 5.4c: label_loss == model(**batch).loss, i ile pamięci oszczędza.

Uruchomienie (z folderu projekt/):  python -m scripts.sprawdz_strate
"""
import torch

from src.data import load_splits
from src.prompt import PromptFormatter, load_tokenizer
from src.scoring import load_model
from src.train import TrainConfig, build_model, collate, label_loss, tokenize_split

fmt = PromptFormatter(load_tokenizer())
examples = tokenize_split(fmt, load_splits()["train"], max_examples=48)
batches = [collate(examples[i: i + 16], fmt.tok.pad_token_id) for i in range(0, 48, 16)]

# 1. Równość na modelu fp32 (eval = bez dropoutu).
model = load_model(dtype=torch.float32)
with torch.no_grad():
    for k, b in enumerate(batches):
        b = {key: v.to("cuda") for key, v in b.items()}
        old, new = model(**b).loss.item(), label_loss(model, b).item()
        print(f"batch {k}: stara {old:.6f} | nowa {new:.6f} | różnica {abs(old - new):.2e}")
del model
torch.cuda.empty_cache()

# 2. Pamięć jednego kroku (w przód + wstecz) na LoRA, batch 16.
model = build_model(TrainConfig(run_name="mem", method="lora"))
model.train()
b = {key: v.to("cuda") for key, v in batches[0].items()}
for name, fn in [("stara (model.loss)", lambda: model(**b).loss), ("nowa (label_loss)", lambda: label_loss(model, b))]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = fn()
    loss.backward()
    model.zero_grad(set_to_none=True)
    print(f"{name}: szczytowa pamięć {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")