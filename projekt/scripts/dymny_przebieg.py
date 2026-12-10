"""Krok 5.4c - test przerwania i wznowienia + porównanie z przebiegiem bez przerwy.

Uruchomienie (z folderu projekt/):  python -m scripts.dymny_przebieg lora   (albo: qlora, full)
Pliki trafiają do checkpoints/_smoke/ (ignorowane przez git).
"""
import json
import shutil
import sys

import numpy as np

from src.data import PROJECT_DIR
from src.train import TrainConfig, run_training

method = sys.argv[1] if len(sys.argv) > 1 else "lora"
cfg = TrainConfig(run_name=f"smoke_{method}", method=method, batch_size=8, epochs=2,
                  learning_rate=2e-5 if method == "full" else 2e-4,
                  max_train_examples=64, max_eval_examples=64)

base = PROJECT_DIR / "checkpoints" / "_smoke"
shutil.rmtree(base, ignore_errors=True)
out_b, ckpt_b = base / "przerwany" / "results", base / "przerwany" / "ckpt"
out_c, ckpt_c = base / "ciagly" / "results", base / "ciagly" / "ckpt"

print("===== A: trening przerwany celowo po epoce 0 =====")
assert run_training(cfg, out_b, ckpt_b, progress=False, stop_after_epoch=0) is None
print()
print("===== B: ponowne uruchomienie -> powinno WZNOWIĆ od epoki 1 =====")
res_b = run_training(cfg, out_b, ckpt_b, progress=False)
print()
print("===== C: ten sam trening bez przerwy (wzorzec) =====")
res_c = run_training(cfg, out_c, ckpt_c, progress=False)
print()

print("===== Porównanie B (wznowiony) vs C (bez przerwy) =====")
for h_b, h_c in zip(res_b["history"], res_c["history"]):
    print(f"   epoka {h_b['epoch']}: strata B {h_b['train_loss']:.6f} | C {h_c['train_loss']:.6f}")
s_b = np.array(json.loads((out_b / "predictions_val.json").read_text(encoding="utf-8"))["score_sum"])
s_c = np.array(json.loads((out_c / "predictions_val.json").read_text(encoding="utf-8"))["score_sum"])
print(f"   maks. różnica score_sum na walidacji: {np.abs(s_b - s_c).max():.6f}")
print(f"   identyczne predykcje: {bool((s_b.argmax(1) == s_c.argmax(1)).all())}")
print()
print("===== Co zapisał przebieg B =====")
print("   koszty:", json.dumps(res_b["costs"], ensure_ascii=False))
print("   val (końcowo):", {k: round(res_b["final"]["val"][k], 4) for k in ("accuracy", "macro_f1")})
print("   pliki wyników:", sorted(p.name for p in out_b.iterdir()))
print("   pliki artefaktu:", sorted(p.name for p in (ckpt_b / "final").iterdir()))