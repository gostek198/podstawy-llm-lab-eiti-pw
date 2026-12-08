"""Testy etapu 4: metryki (bez GPU) i punktowanie etykiet (z GPU).

Uruchomienie (z folderu projekt/):  python -m pytest -v
"""
import numpy as np
import pytest

from src.metrics import (
    accuracy,
    confusion_matrix,
    f1_per_class,
    macro_f1,
    prob_confusion,
    softmax,
    summarize,
)

# =========================== 1. Metryki (ręcznie policzone przykłady) ====================
# y_true = [0,0,1,1,2,3], y_pred = [0,1,1,1,2,2]
# macierz pomyłek: [[1,1,0,0],[0,2,0,0],[0,0,1,0],[0,0,1,0]]
# F1: kl.0 = 2/3, kl.1 = 4/5, kl.2 = 2/3, kl.3 = 0  ->  makro-F1 = 0.5333...
Y_TRUE = [0, 0, 1, 1, 2, 3]
Y_PRED = [0, 1, 1, 1, 2, 2]


def test_accuracy_and_confusion():
    assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)
    assert confusion_matrix(Y_TRUE, Y_PRED).tolist() == [
        [1, 1, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 1, 0],
    ]


def test_f1_hand_computed():
    assert f1_per_class(Y_TRUE, Y_PRED).tolist() == pytest.approx([2 / 3, 4 / 5, 2 / 3, 0.0])
    assert macro_f1(Y_TRUE, Y_PRED) == pytest.approx((2 / 3 + 4 / 5 + 2 / 3 + 0) / 4)


def test_macro_f1_missing_class_counts_as_zero():
    """Klasa nieobecna w danych i predykcjach dostaje F1 = 0 (bez dzielenia przez zero)."""
    assert macro_f1([0, 1], [0, 1]) == pytest.approx(0.5)


def test_softmax_rows_sum_to_one_and_stable():
    p = softmax([[1000.0, 1000.0, 0.0, 0.0], [-1.0, -2.0, -3.0, -4.0]])
    assert np.isfinite(p).all()
    assert p.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert p[0].tolist() == pytest.approx([0.5, 0.5, 0.0, 0.0])


def test_prob_confusion():
    probs = [[0.7, 0.1, 0.1, 0.1], [0.5, 0.3, 0.1, 0.1], [0.0, 1.0, 0.0, 0.0]]
    pc = prob_confusion([0, 0, 1], probs)
    assert pc[0].tolist() == pytest.approx([0.6, 0.2, 0.1, 0.1])
    assert pc[1].tolist() == pytest.approx([0.0, 1.0, 0.0, 0.0])
    assert pc[2].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0])   # brak przykładów klasy 2


def test_summarize_sum_vs_mean_can_disagree():
    """Długości etykiet [2,2,2,4]: suma wybiera World, średnia wybiera Sci/Tech."""
    scores_sum = np.array([[-3.0, -9.0, -9.0, -4.0]])
    scores_mean = scores_sum / np.array([2, 2, 2, 4])   # [-1.5, -4.5, -4.5, -1.0]
    res = summarize([3], scores_sum, scores_mean)
    assert res["accuracy"] == 0.0              # suma -> World (źle)
    assert res["accuracy_mean_norm"] == 1.0    # średnia -> Sci/Tech (dobrze)
    assert res["agreement_sum_vs_mean"] == 0.0


# =========================== 2. Punktowanie etykiet (wymaga GPU) =========================
torch = pytest.importorskip("torch")
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="brak GPU")

NEWS = [
    "NASA launches a new probe to study the Sun.",
    "Real Madrid wins the Champions League final after extra time.",
    "Oil prices climb as OPEC agrees to cut production.",
    "word " * 300,   # bardzo długi -> zostanie przycięty
]


@pytest.fixture(scope="module")
def fmt():
    from src.prompt import PromptFormatter, load_tokenizer
    return PromptFormatter(load_tokenizer())


@pytest.fixture(scope="module")
def model():
    from src.scoring import load_model
    return load_model(dtype=torch.float32)   # fp32: precyzyjne porównania


def naive_scores(model, fmt, news):
    """Niezależna implementacja: pełne model(...), jedna sekwencja naraz, bez paddingu."""
    prompt_ids, _ = fmt.encode_prompt(news)
    scores = []
    with torch.inference_mode():
        for label_ids in fmt.label_ids:
            seq = prompt_ids + label_ids
            x = torch.tensor([seq], device=model.device)
            logp = torch.log_softmax(model(input_ids=x).logits[0].float(), dim=-1)
            scores.append(sum(logp[p - 1, seq[p]].item() for p in range(len(prompt_ids), len(seq))))
    return scores


@requires_gpu
def test_batched_scores_match_naive_full_forward(model, fmt):
    from src.scoring import score_batch
    fast = score_batch(model, fmt, NEWS)                 # wszystkie newsy w jednym batchu
    for i, news in enumerate(NEWS):
        assert fast[i].tolist() == pytest.approx(naive_scores(model, fmt, news), abs=1e-3)


@requires_gpu
def test_padding_does_not_change_scores(model, fmt):
    from src.scoring import score_batch
    alone = score_batch(model, fmt, [NEWS[0]])[0]
    with_long = score_batch(model, fmt, [NEWS[0], NEWS[3]])[0]   # krótki news obok bardzo długiego
    assert alone.tolist() == pytest.approx(with_long.tolist(), abs=1e-3)


@requires_gpu
def test_batch_size_does_not_change_results(model, fmt):
    from src.scoring import score_texts
    s1, _ = score_texts(model, fmt, NEWS, batch_size=1, progress=False)
    s3, _ = score_texts(model, fmt, NEWS, batch_size=3, progress=False)
    np.testing.assert_allclose(s1, s3, atol=1e-3)


@requires_gpu
def test_mean_is_sum_divided_by_label_length(model, fmt):
    from src.scoring import score_texts
    s_sum, s_mean = score_texts(model, fmt, NEWS[:2], progress=False)
    np.testing.assert_allclose(s_mean, s_sum / np.array([2, 2, 2, 4]), rtol=1e-6)


@requires_gpu
def test_run_evaluation_structure(model, fmt):
    from src.scoring import run_evaluation
    part = {"index": [10, 20, 30], "text": NEWS[:3], "label": [3, 1, 2]}
    res = run_evaluation(model, fmt, part, progress=False)
    assert res["n"] == 3
    assert 0.0 <= res["accuracy"] <= 1.0 and 0.0 <= res["macro_f1"] <= 1.0
    assert res["per_example"]["index"] == [10, 20, 30]
    assert res["per_example"]["label"] == [3, 1, 2]
    assert np.array(res["per_example"]["score_sum"]).shape == (3, 4)
    assert np.array(res["confusion"]).sum() == 3