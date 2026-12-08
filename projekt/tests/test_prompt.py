"""Testy etapu 3: prompt, maska straty, przycinanie.

Uruchomienie (z folderu projekt/):  python -m pytest -v
"""
import pytest

pytest.importorskip("transformers")

from src.data import LABEL_NAMES
from src.prompt import IGNORE_INDEX, MAX_SEQ_LEN, SYSTEM_PROMPT, PromptFormatter, load_tokenizer

# ID tokenów etykiet zmierzone w kroku 2.7 (test regresji - gdyby tokenizer się zmienił).
EXPECTED_LABEL_IDS = [[10134], [40979], [22727], [90692, 16731, 4737]]
IM_END_ID = 151645


@pytest.fixture(scope="module")
def fmt():
    return PromptFormatter(load_tokenizer())


# =========================== 1. Prompt i stałe ===========================================

def test_system_prompt_lists_all_labels():
    for name in LABEL_NAMES:
        assert name in SYSTEM_PROMPT


def test_label_ids_match_step_2_7(fmt):
    assert fmt.end_id == IM_END_ID
    assert fmt.label_ids == [ids + [IM_END_ID] for ids in EXPECTED_LABEL_IDS]
    assert fmt.max_label_len == 4


def test_budget_adds_up_to_max_len(fmt):
    assert fmt.prompt_overhead + fmt.max_news_tokens + fmt.max_label_len == MAX_SEQ_LEN


def test_prompt_text_exact_format(fmt):
    expected = (
        "<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
        "<|im_start|>user\nSome news text.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert fmt.build_prompt_text("Some news text.") == expected


# =========================== 2. Maska straty =============================================

@pytest.mark.parametrize("label", range(len(LABEL_NAMES)))
def test_loss_only_on_label_and_end_token(fmt, label):
    ex = fmt.encode_train("Stocks rallied on Wall Street today.", label)
    prompt_ids, _ = fmt.encode_prompt("Stocks rallied on Wall Street today.")
    n_prompt = len(prompt_ids)

    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["attention_mask"])
    assert all(v == IGNORE_INDEX for v in ex["labels"][:n_prompt]), "strata objęłaby prompt!"
    supervised = ex["labels"][n_prompt:]
    assert supervised == fmt.label_ids[label]
    assert supervised == ex["input_ids"][n_prompt:]           # cel = te same tokeny co wejście
    assert fmt.tok.decode(supervised) == LABEL_NAMES[label] + "<|im_end|>"
    assert ex["input_ids"][-1] == IM_END_ID                    # sekwencja kończy się tokenem końca
    assert all(m == 1 for m in ex["attention_mask"])


def test_prompt_does_not_depend_on_label(fmt):
    news = "NASA launches a new probe to study the Sun."
    prompt_ids, _ = fmt.encode_prompt(news)
    for label in range(len(LABEL_NAMES)):
        ex = fmt.encode_train(news, label)
        assert ex["input_ids"][: len(prompt_ids)] == prompt_ids


# =========================== 3. Przycinanie ==============================================

def test_short_news_is_not_truncated(fmt):
    news = "Short news about football."
    prompt_ids, truncated = fmt.encode_prompt(news)
    assert truncated is False
    assert fmt.tok.decode(prompt_ids) == fmt.build_prompt_text(news)


def test_long_news_is_truncated_but_prompt_and_label_intact(fmt):
    news = "word " * 1000
    prompt_ids, truncated = fmt.encode_prompt(news)
    assert truncated is True
    decoded = fmt.tok.decode(prompt_ids)
    assert decoded.startswith("<|im_start|>system\n" + SYSTEM_PROMPT)   # system nietknięty
    assert decoded.endswith("<|im_end|>\n<|im_start|>assistant\n")      # koniec szablonu nietknięty
    for label in range(len(LABEL_NAMES)):
        ex = fmt.encode_train(news, label)
        assert len(ex["input_ids"]) <= MAX_SEQ_LEN
        assert ex["labels"][-len(fmt.label_ids[label]):] == fmt.label_ids[label]  # etykieta cała


# =========================== 4. Prawdziwe dane ===========================================

@pytest.fixture(scope="module")
def real_data():
    pytest.importorskip("datasets")
    from src.data import load_splits
    return load_splits()


def test_all_real_examples_fit_and_truncation_counts(fmt, real_data):
    truncated_counts = {}
    for name, part in real_data.items():
        n_trunc = 0
        for news, label in zip(part["text"], part["label"]):
            prompt_ids, truncated = fmt.encode_prompt(news)
            assert len(prompt_ids) + fmt.max_label_len <= MAX_SEQ_LEN   # zmieści się KAŻDA etykieta
            n_trunc += truncated
        truncated_counts[name] = n_trunc
    print("\nPrzycięte newsy:", truncated_counts)
    assert truncated_counts["val"] == 0
    assert truncated_counts["test"] == 0
    assert truncated_counts["train"] <= 5          # z kroku 2.7: tylko 5 newsów > 200 tokenów


def test_untruncated_prompts_roundtrip_exactly(fmt, real_data):
    """Dla nieprzyciętych newsów: tokeny promptu dekodują się dokładnie do tekstu szablonu."""
    for news in real_data["test"]["text"][:300]:
        prompt_ids, truncated = fmt.encode_prompt(news)
        assert not truncated
        assert fmt.tok.decode(prompt_ids) == fmt.build_prompt_text(news)