"""Krok 5.5 - jeden przebieg eksperymentu z configs/experiments.yaml (każdy przebieg = osobny proces).

Przykłady (z folderu projekt/):
  python -m scripts.train --list
  python -m scripts.train lora_r16_all --seed 0
  python -m scripts.train lora_r16_all --seed 0 --eval-test                       (finalne przebiegi)
  python -m scripts.train lora_r16_all --seed 0 --tag lr1e-4 --set learning_rate=1.0e-4
  python -m scripts.train full --seed 0 --checkpoint-root /content/drive/MyDrive/llm_ckpt   (Colab)
"""
import argparse
import json
import os
from pathlib import Path

# Przydział pamięci GPU bez fragmentacji (batche różnej długości). Musi być ustawione PRZED inicjalizacją CUDA,
# więc przed importem torch (src.train importuje torch). Na Windows nieobsługiwane - PyTorch tylko ostrzeże.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml

from src.data import PROJECT_DIR
from src.train import TrainConfig, run_training

CONFIG_PATH = PROJECT_DIR / "configs" / "experiments.yaml"


def load_experiments(path: Path = CONFIG_PATH) -> dict[str, dict]:
    """{nazwa: pola TrainConfig}; każdy wpis = defaults + własne pola."""
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    return {name: {**data["defaults"], **fields} for name, fields in data["runs"].items()}


def parse_overrides(items: list[str]) -> dict:
    """['learning_rate=1.0e-4', 'epochs=1'] -> {'learning_rate': 0.0001, 'epochs': 1} (typy jak w YAML)."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set: oczekiwano KLUCZ=WARTOŚĆ, dostałem '{item}'")
        out[key] = yaml.safe_load(value)
    return out


def make_config(name: str, fields: dict, seed: int, tag: str | None, eval_test: bool) -> TrainConfig:
    run_name = f"{name}_s{seed}" + (f"_{tag}" if tag else "")
    cfg = TrainConfig(run_name=run_name, seed=seed, eval_test=eval_test, **fields)
    if not isinstance(cfg.learning_rate, float):
        raise SystemExit(f"[{name}] learning_rate={cfg.learning_rate!r} nie jest liczbą - pisz np. 2.0e-4 (z kropką)")
    return cfg


def describe(cfg: TrainConfig) -> str:
    adapter = ("wszystkie wagi" if cfg.method == "full"
               else f"r={cfg.lora_r} alfa={cfg.lora_alpha} {cfg.lora_targets}")
    return (f"{cfg.method:5s} | {adapter:28s} | lr={cfg.learning_rate:.1e} | "
            f"epoki={cfg.epochs} | batch={cfg.batch_size} | checkpointing={'tak' if cfg.gradient_checkpointing else 'nie'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jeden przebieg treningu z configs/experiments.yaml")
    parser.add_argument("name", nargs="?", help="nazwa eksperymentu (klucz w 'runs')")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--list", action="store_true", help="wypisz i sprawdź konfiguracje, bez treningu")
    parser.add_argument("--eval-test", action="store_true", help="ewaluacja na teście (TYLKO finalne przebiegi)")
    parser.add_argument("--tag", default=None, help="dopisek do nazwy przebiegu (wymagany przy --set)")
    parser.add_argument("--set", nargs="+", default=[], metavar="KLUCZ=WARTOŚĆ", help="nadpisanie pól konfiguracji")
    parser.add_argument("--checkpoint-root", type=Path, default=PROJECT_DIR / "checkpoints")
    parser.add_argument("--results-root", type=Path, default=PROJECT_DIR / "results")
    args = parser.parse_args()

    experiments = load_experiments()
    if args.list:
        for name, fields in experiments.items():
            print(f"{name:15s} | {describe(make_config(name, fields, 0, None, False))}")
        return
    if args.name not in experiments:
        raise SystemExit(f"Nieznany eksperyment '{args.name}'. Dostępne: {', '.join(experiments)}")
    if args.set and not args.tag:
        raise SystemExit("Przy --set podaj też --tag (żeby nie nadpisać wyników głównych przebiegów).")

    fields = {**experiments[args.name], **parse_overrides(args.set)}
    cfg = make_config(args.name, fields, args.seed, args.tag, args.eval_test)
    output_dir = args.results_root / cfg.run_name

    done = output_dir / "result.json"
    if done.exists():
        if args.eval_test and "test" not in json.loads(done.read_text(encoding="utf-8"))["final"]:
            raise SystemExit(f"[{cfg.run_name}] istnieje wynik BEZ testu - usuń {output_dir} albo użyj innego --tag.")
        print(f"[{cfg.run_name}] już ukończony ({done}) - pomijam.")
        return

    print(f"[{cfg.run_name}] start | {describe(cfg)}")
    result = run_training(cfg, output_dir, args.checkpoint_root / cfg.run_name)
    val, costs = result["final"]["val"], result["costs"]
    print(f"[{cfg.run_name}] KONIEC | val acc {val['accuracy']:.4f} | val F1 {val['macro_f1']:.4f} | "
          f"VRAM {costs['peak_vram_train_gb']:.2f} GB (zarezerw. {costs['peak_vram_reserved_gb']:.2f}) | trening {costs['train_seconds_total']:.0f} s | "
          f"artefakt {costs['artifact_mb']:.1f} MB")
    if "test" in result["final"]:
        test = result["final"]["test"]
        print(f"[{cfg.run_name}] TEST   | acc {test['accuracy']:.4f} | F1 {test['macro_f1']:.4f}")


if __name__ == "__main__":
    main()