"""Testy etapu 5: konfiguracje, harmonogram, batche (bez GPU) oraz strata, checkpointy, zapis (z GPU).

Uruchomienie (z folderu projekt/):  python -m pytest -v
"""
import numpy as np
import pytest

from scripts.train import load_experiments, make_config, parse_overrides
from src.prompt import IGNORE_INDEX
from src.train import LORA_TARGETS, TrainConfig, _subset, collate, epoch_batches

torch = pytest.importorskip("torch")
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="brak GPU")


# =========================== 1. Konfiguracja =============================================
def test_config_alpha_defaults_to_two_r_and_validates():
    assert TrainConfig(run_name="t", method="lora", lora_r=8).lora_alpha == 16
    assert TrainConfig(run_name="t", method="lora", lora_r=8, lora_alpha=4).lora_alpha == 4
    with pytest.raises(ValueError):
        TrainConfig(run_name="t", method="adapter")
    with pytest.raises(ValueError):
        TrainConfig(run_name="t", method="lora", lora_targets="mlp")


def test_gradient_checkpointing_default_follows_method():
    """Domyślnie jak w deklaracji: full z checkpointingiem, lora/qlora bez; True/False wymusza."""
    assert TrainConfig(run_name="t", method="full").gradient_checkpointing is True
    assert TrainConfig(run_name="t", method="lora").gradient_checkpointing is False
    assert TrainConfig(run_name="t", method="qlora").gradient_checkpointing is False
    assert TrainConfig(run_name="t", method="lora", gradient_checkpointing=True).gradient_checkpointing is True
    assert TrainConfig(run_name="t", method="full", gradient_checkpointing=False).gradient_checkpointing is False


def test_experiments_yaml_matches_declaration():
    """8 konfiguracji: full, qlora r16 i ablacja LoRA r {4,16,64} x {all_linear, attention}."""
    experiments = load_experiments()
    assert len(experiments) == 8
    configs = {name: make_config(name, fields, 0, None, False) for name, fields in experiments.items()}
    assert configs["full"].method == "full"
    assert configs["qlora_r16_all"].method == "qlora" and configs["qlora_r16_all"].lora_r == 16
    ablation = {(c.lora_r, c.lora_targets) for c in configs.values() if c.method == "lora"}
    assert ablation == {(r, t) for r in (4, 16, 64) for t in LORA_TARGETS}
    for c in configs.values():
        assert isinstance(c.learning_rate, float)
        assert c.lora_alpha == 2 * c.lora_r


def test_overrides_keep_yaml_types_and_run_name():
    over = parse_overrides(["learning_rate=1.0e-4", "epochs=1", "eval_batch_size=8"])
    assert over == {"learning_rate": 1.0e-4, "epochs": 1, "eval_batch_size": 8}
    fields = {**load_experiments()["lora_r16_all"], **over}
    assert make_config("lora_r16_all", fields, 2, "lr1e-4", False).run_name == "lora_r16_all_s2_lr1e-4"
    with pytest.raises(SystemExit):   # "2e-4" bez kropki -> PyYAML daje tekst, nie liczbę
        make_config("lora_r16_all", {**fields, **parse_overrides(["learning_rate=2e-4"])}, 0, "x", False)


# =========================== 2. Harmonogram LR ===========================================
def test_scheduler_linear_warmup_then_linear_decay():
    from src.train import build_scheduler

    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(opt, total_steps=20, warmup_ratio=0.2)    # rozgrzewka = 4 kroki
    lrs = []
    for _ in range(20):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    assert lrs[:5] == pytest.approx([0.25, 0.5, 0.75, 1.0, 1.0])     # rośnie do pełnego LR
    assert all(a > b for a, b in zip(lrs[4:], lrs[5:]))             # potem ściśle maleje
    assert lrs[-1] == pytest.approx(1 / 16)                          # ostatni krok: prawie 0
    assert min(lrs) > 0 and max(lrs) <= 1.0


# =========================== 3. Batche i padding =========================================
def fake_examples(lengths):
    return [{"input_ids": list(range(1, n + 1)), "attention_mask": [1] * n,
             "labels": [IGNORE_INDEX] * (n - 2) + [n - 1, n]} for n in lengths]


def test_epoch_batches_deterministic_and_complete():
    ex = fake_examples(range(3, 13))                                 # 10 przykładów
    ids = lambda batches: [len(e["input_ids"]) for b in batches for e in b]
    b00 = epoch_batches(ex, 4, seed=0, epoch=0)
    assert [len(b) for b in b00] == [4, 4, 2]                        # ostatni batch krótszy
    assert sorted(ids(b00)) == list(range(3, 13))                    # każdy przykład dokładnie raz
    assert ids(b00) == ids(epoch_batches(ex, 4, seed=0, epoch=0))    # to samo (ziarno, epoka) -> ta sama kolejność
    assert ids(b00) != ids(epoch_batches(ex, 4, seed=0, epoch=1))    # inna epoka -> inna kolejność
    assert ids(b00) != ids(epoch_batches(ex, 4, seed=1, epoch=0))    # inne ziarno -> inna kolejność


def test_collate_right_padding():
    batch = collate(fake_examples([3, 5]), pad_id=99)
    assert batch["input_ids"].tolist() == [[1, 2, 3, 99, 99], [1, 2, 3, 4, 5]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert batch["labels"].tolist() == [[-100, 2, 3, -100, -100], [-100, -100, -100, 4, 5]]


def test_subset_takes_first_n_of_every_field():
    part = {"index": [5, 6, 7], "text": ["a", "b", "c"], "label": [0, 1, 2]}
    assert _subset(part, 2) == {"index": [5, 6], "text": ["a", "b"], "label": [0, 1]}
    assert _subset(part, None) is part


# =========================== 4. Strata, checkpointy, zapis (wymaga GPU) ==================
NEWS = [
    ("NASA launches a new probe to study the Sun.", 3),              # Sci/Tech: 4 tokeny etykiety
    ("Real Madrid wins the Champions League final after extra time.", 1),
    ("Oil prices climb as OPEC agrees to cut production.", 2),
    ("word " * 300, 0),                                              # bardzo długi -> przycięty
]


@pytest.fixture(scope="module")
def fmt():
    from src.prompt import PromptFormatter, load_tokenizer
    return PromptFormatter(load_tokenizer())


@pytest.fixture(scope="module")
def examples(fmt):
    return [fmt.encode_train(text, label) for text, label in NEWS]


@pytest.fixture(scope="module")
def fp32_model():
    from src.scoring import load_model
    return load_model(dtype=torch.float32)   # fp32 + eval: precyzyjne porównania


@pytest.fixture(scope="module")
def lora_setup():
    from src.train import build_model
    cfg = TrainConfig(run_name="test", method="lora", batch_size=2, learning_rate=1.0e-3)
    return cfg, build_model(cfg)


def to_cuda(batch):
    return {k: v.to("cuda") for k, v in batch.items()}


@requires_gpu
def test_label_loss_equals_library_loss(fp32_model, fmt, examples):
    from src.train import label_loss
    batch = to_cuda(collate(examples, fmt.tok.pad_token_id))
    with torch.no_grad():
        assert label_loss(fp32_model, batch).item() == pytest.approx(fp32_model(**batch).loss.item(), abs=1e-5)


@requires_gpu
def test_label_loss_gradients_equal_library_gradients(fp32_model, fmt, examples):
    """Ta sama strata to za mało - trening zależy od GRADIENTÓW. Sprawdzamy je na jednej warstwie."""
    from src.train import label_loss
    batch = to_cuda(collate(examples, fmt.tok.pad_token_id))
    param = fp32_model.model.layers[-1].mlp.down_proj.weight
    for p in fp32_model.parameters():
        p.requires_grad_(False)
    param.requires_grad_(True)
    grads = []
    try:
        for loss_fn in (lambda: fp32_model(**batch).loss, lambda: label_loss(fp32_model, batch)):
            param.grad = None
            loss_fn().backward()
            grads.append(param.grad.clone())
    finally:
        param.grad = None
        for p in fp32_model.parameters():
            p.requires_grad_(True)
    assert grads[0].abs().sum() > 0
    rel_err = ((grads[1] - grads[0]).norm() / grads[0].norm()).item()   # względny błąd całego gradientu
    assert rel_err < 1e-4, f"względny błąd gradientu {rel_err:.2e}"     # szum zaokrągleń ~1e-6, błąd ~1


@requires_gpu
def test_lora_parameter_count(lora_setup):
    from src.train import count_parameters
    _, model = lora_setup
    trainable, total = count_parameters(model)
    assert (trainable, total) == (8_798_208, 502_830_976)            # wartości z kroku 5.3


@requires_gpu
def test_checkpoint_restores_full_training_state(lora_setup, fmt, examples, tmp_path):
    """Zapis -> dalszy trening (zmienia stan) -> odczyt: wagi, optymalizator, LR, scaler i RNG jak przy zapisie."""
    import copy

    from src.train import (build_optimizer, build_scheduler, load_checkpoint, save_checkpoint,
                           train_one_epoch)
    cfg, model = lora_setup
    pad = fmt.tok.pad_token_id
    batches = epoch_batches(examples, cfg.batch_size, cfg.seed, 0)
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, total_steps=10, warmup_ratio=0.1)
    scaler = torch.amp.GradScaler("cuda", init_scale=16.0)           # mała skala -> kroki nie są pomijane
    train_one_epoch(model, opt, sched, scaler, batches, cfg, pad, progress=False)

    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    saved_params = {n: p.detach().clone() for n, p in trainable.items()}
    saved_opt = copy.deepcopy(opt.state_dict())
    saved_lr, saved_scale = sched.get_last_lr()[0], scaler.get_scale()
    save_checkpoint(tmp_path, model, opt, sched, scaler, 0, [{"epoch": 0}], cfg)
    rand_after_save = torch.rand(3)

    train_one_epoch(model, opt, sched, scaler, batches, cfg, pad, progress=False)
    assert any(not torch.equal(p, saved_params[n]) for n, p in trainable.items())   # stan się zmienił

    epoch, history = load_checkpoint(tmp_path, model, opt, sched, scaler, cfg)
    assert (epoch, history) == (0, [{"epoch": 0}])
    assert all(torch.equal(p, saved_params[n]) for n, p in trainable.items())
    for pid, state in saved_opt["state"].items():
        assert torch.equal(opt.state_dict()["state"][pid]["exp_avg"], state["exp_avg"])
    assert sched.get_last_lr()[0] == saved_lr and scaler.get_scale() == saved_scale
    assert torch.equal(torch.rand(3), rand_after_save)              # generator losowy też przywrócony

    other = TrainConfig(run_name="test", method="lora", batch_size=2, learning_rate=2.0e-3)
    with pytest.raises(ValueError):                                  # inna konfiguracja -> odmowa wznowienia
        load_checkpoint(tmp_path, model, opt, sched, scaler, other)


@requires_gpu
def test_save_artifact_writes_adapter_only(lora_setup, tmp_path):
    from src.train import save_artifact
    cfg, model = lora_setup
    size_mb = save_artifact(model, cfg, tmp_path / "final")
    files = {p.name for p in (tmp_path / "final").iterdir()}
    assert {"adapter_config.json", "adapter_model.safetensors"} <= files
    assert size_mb == pytest.approx(8_798_208 * 4 / 1e6, rel=0.01)  # 8,8 mln parametrów x 4 B (fp32)


@requires_gpu
def test_checkpointing_on_lora_keeps_gradients(fmt, examples):
    """Checkpointing przy zamrożonym modelu bazowym: gradienty MUSZĄ dojść do adapterów i być takie same."""
    from src.train import build_model, checkpointing_enabled, label_loss, set_seed
    batch = to_cuda(collate(examples, fmt.tok.pad_token_id))
    grads = {}
    for ckpt in (False, True):
        cfg = TrainConfig(run_name="t", method="lora", lora_dropout=0.0, gradient_checkpointing=ckpt)
        set_seed(0)                                                  # ta sama inicjalizacja adapterów
        model = build_model(cfg)
        assert checkpointing_enabled(model) == ckpt
        model.train()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = label_loss(model, batch)
        loss.backward()
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert all(p.grad is not None for p in trainable)            # każdy adapter dostał gradient
        grads[ckpt] = torch.cat([p.grad.flatten().float() for p in trainable])
        del model, loss
        torch.cuda.empty_cache()
    rel_err = ((grads[True] - grads[False]).norm() / grads[False].norm()).item()
    assert grads[False].norm() > 0
    assert rel_err < 1e-3, f"względny błąd gradientu {rel_err:.2e}"


@requires_gpu
def test_run_training_end_to_end(tmp_path):
    """Mały pełny przebieg: wyniki zapisane, walidacja końcowa = ostatnia epoka, checkpoint usunięty."""
    import json

    from src.train import CHECKPOINT_FILE, run_training
    cfg = TrainConfig(run_name="e2e", method="lora", batch_size=8, epochs=1,
                      max_train_examples=16, max_eval_examples=16)
    result = run_training(cfg, tmp_path / "out", tmp_path / "ckpt", progress=False)
    assert result["final"]["val"]["accuracy"] == result["history"][-1]["val_accuracy"]
    assert not (tmp_path / "ckpt" / CHECKPOINT_FILE).exists()                  # usunięty po sukcesie
    assert (tmp_path / "ckpt" / "final" / "adapter_model.safetensors").exists()
    saved = json.loads((tmp_path / "out" / "result.json").read_text(encoding="utf-8"))
    assert len(saved["history"]) == 1 and saved["costs"]["artifact_mb"] > 30
    assert (tmp_path / "out" / "predictions_val.json").exists()
