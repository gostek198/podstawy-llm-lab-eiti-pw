"""Krok 5.4b - test dymny: 20 kroków na 16 przykładach. Strata MUSI wyraźnie spadać.

Uruchomienie (z folderu projekt/):  python -m scripts.dymny_krok lora   (albo: qlora, full)
"""
import sys

import numpy as np
import torch

from src.data import load_splits
from src.prompt import PromptFormatter, load_tokenizer
from src.train import (TrainConfig, build_model, build_optimizer, build_scheduler, count_parameters,
                       epoch_batches, set_seed, tokenize_split, train_one_epoch)

method = sys.argv[1] if len(sys.argv) > 1 else "lora"
lr = {"full": 2e-5, "lora": 2e-4, "qlora": 2e-4}[method]
cfg = TrainConfig(run_name=f"smoke_{method}", method=method, batch_size=4,
                  learning_rate=lr, epochs=1, warmup_ratio=0.1)
N_ROUNDS = 5   # 5 przejść po tych samych 16 przykładach = 20 kroków

set_seed(cfg.seed)
fmt = PromptFormatter(load_tokenizer())
examples = tokenize_split(fmt, load_splits()["train"], max_examples=16)
model = build_model(cfg)
trainable, total = count_parameters(model)
batches = epoch_batches(examples, cfg.batch_size, cfg.seed, epoch=0)   # 4 batche po 4 przykłady

optimizer = build_optimizer(model, cfg)
scheduler = build_scheduler(optimizer, total_steps=len(batches) * N_ROUNDS, warmup_ratio=cfg.warmup_ratio)
scaler = torch.amp.GradScaler("cuda")

print(f"metoda: {method}, LR: {lr}, trenowane parametry: {trainable:,d} ({100 * trainable / total:.2f}%)")
print(f"optymalizator: {type(optimizer).__module__}.{type(optimizer).__name__}")
torch.cuda.reset_peak_memory_stats()
for r in range(N_ROUNDS):
    stats = train_one_epoch(model, optimizer, scheduler, scaler, batches, cfg,
                            fmt.tok.pad_token_id, progress=False)
    print(f"runda {r}: średnia strata {stats['loss']:.4f} | kroków {stats['optimizer_steps']} | "
          f"pominiętych {stats['skipped_steps']} | średni czas kroku {1000 * np.mean(stats['step_times']):.0f} ms | "
          f"LR teraz {scheduler.get_last_lr()[0]:.2e}")
print(f"szczytowa pamięć GPU: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")