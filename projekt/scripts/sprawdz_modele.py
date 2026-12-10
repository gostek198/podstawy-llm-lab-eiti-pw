"""Krok 5.3b - budowa modeli full / lora / qlora i kontrola: parametry, typy danych, pamięć.

Uruchomienie (z folderu projekt/):  python -m scripts.sprawdz_modele
"""
import gc

import bitsandbytes as bnb
import torch

from src.train import TrainConfig, build_model, count_parameters

for method in ("full", "lora", "qlora"):
    gc.collect()
    torch.cuda.empty_cache()
    mem_before = torch.cuda.memory_allocated()

    model = build_model(TrainConfig(run_name=f"check_{method}", method=method))

    mem_model_gb = (torch.cuda.memory_allocated() - mem_before) / 1e9
    trainable, total = count_parameters(model)
    trainable_dtypes = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    frozen_dtypes = sorted({str(p.dtype) for p in model.parameters() if not p.requires_grad})
    n_lora = sum(1 for name, _ in model.named_modules() if name.endswith("lora_A"))
    n_4bit = sum(1 for m in model.modules() if isinstance(m, bnb.nn.Linear4bit))  # tylko warstwy bitsandbytes
    if hasattr(model, "is_activation_checkpointing"):
        grad_ckpt = bool(model.is_activation_checkpointing)
    else:
        grad_ckpt = bool(getattr(model, "is_gradient_checkpointing", False))

    print(f"===== {method} =====")
    print(f"   parametry trenowane: {trainable:>12,d} / {total:,d}  ({100 * trainable / total:.3f}%)")
    print(f"   typy trenowanych:    {trainable_dtypes}")
    print(f"   typy zamrożonych:    {frozen_dtypes}")
    print(f"   moduły LoRA:         {n_lora}")
    print(f"   warstwy 4-bit:       {n_4bit}")
    print(f"   grad. checkpointing: {grad_ckpt}")
    print(f"   pamięć modelu:       {mem_model_gb:.3f} GB")
    print()

    del model