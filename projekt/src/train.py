"""Trening (etap 5): pełne dostrajanie / LoRA / QLoRA.

Część 1 (krok 5.3): konfiguracja przebiegu i budowa modelu.
Część 2 (krok 5.4): pętla treningowa, pomiary kosztów, checkpointy.

Decyzje (notes.md, krok 5.1 i 5.3):
- full : wagi fp32 + autocast fp16, AdamW 8-bit, gradient checkpointing.
- lora : model bazowy fp16 (zamrożony), adaptery LoRA fp32, autocast fp16, bez checkpointingu.
- gradient_checkpointing w konfiguracji: None = jak wyżej (full tak, lora/qlora nie); True/False
  wymusza - do dodatkowego pomiaru pamięci (krok 6.5: metoda vs checkpointing).
- qlora: jak lora, ale warstwy liniowe modelu bazowego w 4-bit NF4 (double quant., obliczenia fp16).
         BEZ prepare_model_for_kbit_training (rzutowałoby osadzenia na fp32 i włączało checkpointing)
         -> LoRA i QLoRA różnią się WYŁĄCZNIE kwantyzacją modelu bazowego.
- alfa LoRA domyślnie = 2 * r (stała skala alfa/r = 2 w ablacji rangi).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.prompt import IGNORE_INDEX, MODEL_ID, MODEL_REVISION

METHODS = ("full", "lora", "qlora")

LORA_TARGETS = {
    "all_linear": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


# --- Konfiguracja przebiegu ---------------------------------------------------------------
@dataclass
class TrainConfig:
    run_name: str
    method: str                          # "full" | "lora" | "qlora"
    seed: int = 0
    # LoRA / QLoRA
    lora_r: int = 16
    lora_alpha: int | None = None        # None -> 2 * lora_r
    lora_dropout: float = 0.05
    lora_targets: str = "all_linear"     # "all_linear" | "attention"
    # Optymalizacja (ostateczne wartości: dobór na walidacji w etapie 7)
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 16
    grad_accum: int = 1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    # Ewaluacja
    eval_batch_size: int = 16
    eval_test: bool = False              # test TYLKO w finalnych przebiegach
    # Do testów dymnych: ograniczenie liczby przykładów (None = wszystkie)
    max_train_examples: int | None = None
    max_eval_examples: int | None = None
    # Gradient checkpointing: None -> domyślnie wg metody (full: tak, lora/qlora: nie, jak w deklaracji)
    gradient_checkpointing: bool | None = None

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Nieznana metoda '{self.method}', dozwolone: {METHODS}")
        if self.lora_targets not in LORA_TARGETS:
            raise ValueError(f"Nieznane lora_targets '{self.lora_targets}', dozwolone: {list(LORA_TARGETS)}")
        if self.lora_alpha is None:
            self.lora_alpha = 2 * self.lora_r
        if self.gradient_checkpointing is None:
            self.gradient_checkpointing = self.method == "full"


# --- Budowa modelu -----------------------------------------------------------------------
def _from_pretrained(**kwargs):
    """Wspólne wczytywanie modelu: przypięta rewizja i BEZ 'hub kernels'.

    use_kernels=False: transformers 5.x domyślnie podmienia część warstw na jądra pobierane
    z Hugging Face Hub (np. Liger), ale tylko przy wczytywaniu przez device_map (u nas: QLoRA).
    Metody liczyłyby wtedy różnymi implementacjami warstw -> wyłączamy wszędzie (krok 5.3c).
    """
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_kernels=False, **kwargs)


def enable_activation_checkpointing(model):
    """Gradient (activation) checkpointing; nowa nazwa API w transformers 5.x, stara jako zapas."""
    kwargs = {"use_reentrant": False}
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)


def build_model(cfg: TrainConfig):
    """Zwraca model na GPU, gotowy do treningu wybraną metodą."""
    from transformers import BitsAndBytesConfig

    if cfg.method == "full":
        model = _from_pretrained(dtype=torch.float32)
        if cfg.gradient_checkpointing:
            enable_activation_checkpointing(model)
        model.config.use_cache = False   # pamięć podręczna uwagi służy do generowania, nie do treningu
        return model.to("cuda")

    if cfg.method == "lora":
        model = _from_pretrained(dtype=torch.float16).to("cuda")
    else:  # qlora
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = _from_pretrained(quantization_config=quant, dtype=torch.float16, device_map={"": 0})
    if cfg.gradient_checkpointing:       # use_reentrant=False -> gradienty dochodzą do adapterów LoRA
        enable_activation_checkpointing(model)
    model.config.use_cache = False
    return add_lora(model, cfg)


def checkpointing_enabled(model) -> bool:
    """Czy gradient checkpointing jest włączony (nowa nazwa atrybutu w transformers 5.x, stara jako zapas)."""
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    if hasattr(model, "is_activation_checkpointing"):
        return bool(model.is_activation_checkpointing)
    return bool(getattr(model, "is_gradient_checkpointing", False))


def add_lora(model, cfg: TrainConfig):
    """Dokleja adaptery LoRA (model bazowy zostaje zamrożony) i wymusza fp32 dla trenowanych wag."""
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=LORA_TARGETS[cfg.lora_targets],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()   # mixed precision: trenowane wagi w fp32
    return model


# --- Liczenie parametrów -------------------------------------------------------------------
def count_parameters(model) -> tuple[int, int]:
    """Zwraca (trenowane, wszystkie). Wagi 4-bit liczone wg prawdziwego kształtu, nie spakowanego."""
    trainable = total = 0
    for param in model.parameters():
        n = param.numel()
        quant_state = getattr(param, "quant_state", None)
        if quant_state is not None:          # Params4bit: 2 wagi w 1 bajcie -> numel() zaniża
            n = quant_state.shape.numel()
        total += n
        if param.requires_grad:
            trainable += n
    return trainable, total


# =========================== Część 2 (krok 5.4a): dane ===================================
def set_seed(seed: int) -> None:
    """Ziarno dla wszystkich generatorów losowych (inicjalizacja LoRA, dropout)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize_split(fmt, part: dict, max_examples: int | None = None) -> list[dict]:
    """Każdy przykład -> {input_ids, attention_mask, labels, truncated} (format z etapu 3)."""
    n = len(part["text"]) if max_examples is None else min(max_examples, len(part["text"]))
    return [fmt.encode_train(part["text"][i], part["label"][i]) for i in range(n)]


def epoch_batches(examples: list[dict], batch_size: int, seed: int, epoch: int) -> list[list[dict]]:
    """Tasowanie zależne TYLKO od (ziarno, epoka) -> po wznowieniu ta sama kolejność."""
    order = np.random.default_rng([seed, epoch]).permutation(len(examples))
    return [[examples[j] for j in order[i: i + batch_size]] for i in range(0, len(order), batch_size)]


def collate(examples: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    """Dynamiczny padding z prawej: pad_id w input_ids, 0 w attention_mask, -100 w labels."""
    max_len = max(len(ex["input_ids"]) for ex in examples)
    input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), max_len), dtype=torch.long)
    labels = torch.full((len(examples), max_len), IGNORE_INDEX, dtype=torch.long)
    for i, ex in enumerate(examples):
        n = len(ex["input_ids"])
        input_ids[i, :n] = torch.tensor(ex["input_ids"], dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(ex["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# =========================== Część 3 (krok 5.4b): optymalizacja i krok treningu ==========
def build_optimizer(model, cfg: TrainConfig):
    """full: AdamW 8-bit (bitsandbytes); lora/qlora: AdamW z PyTorch. Tylko parametry trenowane."""
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.method == "full":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def build_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    """Liniowa rozgrzewka (warmup_ratio kroków), potem liniowy spadek LR do 0."""
    warmup = max(1, round(warmup_ratio * total_steps))

    def lr_factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

def label_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Entropia krzyżowa TYLKO na pozycjach przewidujących tokeny etykiet.

    Wynik identyczny jak model(**batch).loss, ale lm_head (rzut na słownik 152 tys.) liczony
    tylko dla 2-4 pozycji na przykład zamiast dla całej sekwencji -> dużo mniej pamięci.
    Ten sam trik co w ewaluacji (src/scoring.py), jednakowy dla full / lora / qlora.
    """
    hidden = model.get_decoder()(input_ids=batch["input_ids"],
                                 attention_mask=batch["attention_mask"]).last_hidden_state
    targets = batch["labels"][:, 1:]                       # token p+1 przewidywany ze stanu na pozycji p
    rows, pos = (targets != IGNORE_INDEX).nonzero(as_tuple=True)
    logits = model.get_output_embeddings()(hidden[rows, pos])       # [liczba tokenów etykiet, V]
    return F.cross_entropy(logits.float(), targets[rows, pos])      # średnia po tokenach etykiet


def train_one_epoch(model, optimizer, scheduler, scaler, batches: list[list[dict]],
                    cfg: TrainConfig, pad_id: int, progress: bool = True) -> dict:
    """Jedna epoka: autocast fp16 + GradScaler, przycinanie gradientów, pomiar czasu kroków."""
    from tqdm.auto import tqdm

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    losses, step_times = [], []
    skipped_steps = optimizer_steps = 0
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t_last = time.perf_counter()

    bar = tqdm(batches, desc="trening", disable=not progress)
    for i, batch_examples in enumerate(bar):
        batch = {k: v.to("cuda", non_blocking=True) for k, v in collate(batch_examples, pad_id).items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = label_loss(model, batch)                    # entropia krzyżowa tylko na pozycjach etykiet
        scaler.scale(loss / cfg.grad_accum).backward()
        losses.append(loss.item())

        if (i + 1) % cfg.grad_accum == 0 or i == len(batches) - 1:
            scaler.unscale_(optimizer)                    # gradienty z powrotem we właściwej skali
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)                        # pomija krok, jeśli gradienty mają inf/nan
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() < scale_before:
                skipped_steps += 1       # krok pominięty (inf/nan) -> LR się NIE przesuwa
            else:
                scheduler.step()         # harmonogram liczy tylko PRAWDZIWE aktualizacje wag
            optimizer_steps += 1         # liczba prób kroku (z pominiętymi)

            torch.cuda.synchronize()                      # czekamy, aż GPU naprawdę skończy
            now = time.perf_counter()
            step_times.append(now - t_last)
            t_last = now
            bar.set_postfix(loss=f"{np.mean(losses[-20:]):.4f}")

    return {
        "loss": float(np.mean(losses)),
        "losses": losses,
        "step_times": step_times,
        "optimizer_steps": optimizer_steps,
        "skipped_steps": skipped_steps,
    }


# =========================== Część 4 (krok 5.4c): cały przebieg ==========================
CHECKPOINT_FILE = "checkpoint.pt"


def save_checkpoint(ckpt_dir: Path, model, optimizer, scheduler, scaler, epoch: int,
                    history: list, cfg: TrainConfig) -> None:
    """Stan po UKOŃCZONEJ epoce. Zapis atomowy: .tmp -> os.replace (przerwany zapis nie psuje pliku)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "trainable_state": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
        "history": history,
        "config": asdict(cfg),
    }
    tmp_path = ckpt_dir / (CHECKPOINT_FILE + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_dir / CHECKPOINT_FILE)


def load_checkpoint(ckpt_dir: Path, model, optimizer, scheduler, scaler, cfg: TrainConfig) -> tuple[int, list]:
    """Przywraca stan; zwraca (ostatnia ukończona epoka, historia)."""
    state = torch.load(ckpt_dir / CHECKPOINT_FILE, map_location="cpu", weights_only=False)
    if state["config"] != asdict(cfg):
        raise ValueError("Checkpoint pochodzi z INNEJ konfiguracji - nie wznawiam. "
                         f"Zapisana: {state['config']}, bieżąca: {asdict(cfg)}")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in state["trainable_state"].items():
            params[name].copy_(tensor)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state["epoch"], state["history"]


def _subset(part: dict, n: int | None) -> dict:
    """Pierwsze n przykładów części (do testów dymnych); None = całość."""
    if n is None:
        return part
    return {key: values[:n] for key, values in part.items()}


def _evaluate(model, fmt, part: dict, cfg: TrainConfig, progress: bool) -> dict:
    """Ewaluacja w autocast fp16 - jednakowe warunki dla full / lora / qlora."""
    from src.scoring import run_evaluation

    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        return run_evaluation(model, fmt, part, batch_size=cfg.eval_batch_size, progress=progress)


def save_artifact(model, cfg: TrainConfig, path: Path) -> float:
    """lora/qlora: sam adapter; full: cały model w fp16. Zwraca rozmiar na dysku w MB."""
    path.mkdir(parents=True, exist_ok=True)
    if cfg.method == "full":
        model.half()                      # model nie jest już potrzebny w fp32
    model.save_pretrained(path)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def _environment() -> dict:
    import peft
    import transformers

    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "transformers": transformers.__version__, "peft": peft.__version__,
           "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
    try:
        import bitsandbytes
        env["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        env["bitsandbytes"] = None
    return env


def run_training(cfg: TrainConfig, output_dir: Path, checkpoint_dir: Path,
                 progress: bool = True, stop_after_epoch: int | None = None) -> dict | None:
    """Pełny przebieg: trening z checkpointami i wznawianiem, ewaluacja, zapis wyników i artefaktu."""
    from src.data import load_splits
    from src.prompt import PromptFormatter, load_tokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 1. Przygotowanie.
    set_seed(cfg.seed)
    fmt = PromptFormatter(load_tokenizer())
    splits = load_splits()
    train_examples = tokenize_split(fmt, splits["train"], cfg.max_train_examples)
    val = _subset(splits["val"], cfg.max_eval_examples)

    model = build_model(cfg)
    trainable, total = count_parameters(model)
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = math.ceil(math.ceil(len(train_examples) / cfg.batch_size) / cfg.grad_accum)
    scheduler = build_scheduler(optimizer, steps_per_epoch * cfg.epochs, cfg.warmup_ratio)
    scaler = torch.amp.GradScaler("cuda")

    # 2. Wznawianie.
    start_epoch, history = 0, []
    if (checkpoint_dir / CHECKPOINT_FILE).exists():
        last_epoch, history = load_checkpoint(checkpoint_dir, model, optimizer, scheduler, scaler, cfg)
        start_epoch = last_epoch + 1
        print(f"[{cfg.run_name}] Wznawiam: ukończone epoki 0..{last_epoch}, start od epoki {start_epoch}.")

    # 3. Epoki.
    val_res = None                       # wynik walidacji po ostatniej epoce (używany na końcu)
    for epoch in range(start_epoch, cfg.epochs):
        batches = epoch_batches(train_examples, cfg.batch_size, cfg.seed, epoch)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        stats = train_one_epoch(model, optimizer, scheduler, scaler, batches, cfg, fmt.tok.pad_token_id, progress)
        train_seconds = time.perf_counter() - t0
        peak_train_gb = torch.cuda.max_memory_allocated() / 1e9       # zajęta przez tensory (deklaracja)
        peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9     # zarezerwowana przez PyTorch (decyduje o OOM)

        t1 = time.perf_counter()
        val_res = _evaluate(model, fmt, val, cfg, progress)
        eval_seconds = time.perf_counter() - t1

        step_times = stats["step_times"]
        if epoch == 0 and len(step_times) > 10:
            step_times = step_times[5:]       # bez rozgrzewki CUDA i kalibracji scalera (gdy kroków jest dość)
        history.append({
            "epoch": epoch,
            "train_loss": stats["loss"],
            "val_accuracy": val_res["accuracy"],
            "val_macro_f1": val_res["macro_f1"],
            "train_seconds": round(train_seconds, 2),
            "eval_seconds": round(eval_seconds, 2),
            "step_time_mean_s": float(np.mean(step_times)),
            "step_time_median_s": float(np.median(step_times)),
            "optimizer_steps": stats["optimizer_steps"],
            "skipped_steps": stats["skipped_steps"],
            "peak_vram_train_gb": round(peak_train_gb, 3),
            "peak_vram_reserved_gb": round(peak_reserved_gb, 3),
        })
        print(f"[{cfg.run_name}] epoka {epoch}: strata {stats['loss']:.4f} | val acc {val_res['accuracy']:.4f} "
              f"| val F1 {val_res['macro_f1']:.4f} | {train_seconds:.0f} s | VRAM {peak_train_gb:.2f} GB "
              f"(zarezerw. {peak_reserved_gb:.2f} GB)")
        save_checkpoint(checkpoint_dir, model, optimizer, scheduler, scaler, epoch, history, cfg)

        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            print(f"[{cfg.run_name}] Przerwano celowo po epoce {epoch} (stop_after_epoch).")
            return None

    # 4. Koniec: ewaluacja końcowa, artefakt, wyniki.
    # Walidacja końcowa = wynik po ostatniej epoce (ten sam model, więc bez powtórnej ewaluacji).
    # Wyjątek: wszystkie epoki były już w checkpoincie (przerwanie tuż przed końcem) -> oceniamy teraz.
    final = {"val": val_res if val_res is not None else _evaluate(model, fmt, val, cfg, progress)}
    if cfg.eval_test:
        test = _subset(splits["test"], cfg.max_eval_examples)
        final["test"] = _evaluate(model, fmt, test, cfg, progress)
    artifact_mb = save_artifact(model, cfg, checkpoint_dir / "final")

    for split, res in final.items():
        (output_dir / f"predictions_{split}.json").write_text(
            json.dumps(res["per_example"], ensure_ascii=False) + "\n", encoding="utf-8")

    result = {
        "config": asdict(cfg),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "environment": _environment(),
        "params": {"trainable": trainable, "total": total, "trainable_pct": 100 * trainable / total},
        "costs": {
            "peak_vram_train_gb": max(h["peak_vram_train_gb"] for h in history),
            "peak_vram_reserved_gb": max(h["peak_vram_reserved_gb"] for h in history),
            "step_time_mean_s": float(np.mean([h["step_time_mean_s"] for h in history])),
            "epoch_train_seconds_mean": float(np.mean([h["train_seconds"] for h in history])),
            "train_seconds_total": round(sum(h["train_seconds"] for h in history), 2),
            "eval_seconds_total": round(sum(h["eval_seconds"] for h in history), 2),
            "skipped_steps_total": sum(h["skipped_steps"] for h in history),
            "artifact_mb": round(artifact_mb, 2),
            "n_train_examples": len(train_examples),
            "steps_per_epoch": steps_per_epoch,
        },
        "history": history,
        "final": {split: {k: v for k, v in res.items() if k != "per_example"} for split, res in final.items()},
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
    # Checkpoint służy tylko do wznawiania. Po zapisaniu wyników usuwamy go (full: ok. 3 GB na Drive).
    (checkpoint_dir / CHECKPOINT_FILE).unlink(missing_ok=True)
    return result
