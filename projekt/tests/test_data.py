"""Testy kroku 2: normalizacja tekstu, losowanie podziału, deduplikacja, odcisk danych, plik podziału.

Uruchomienie (z folderu projekt/):  python -m pytest -v
"""
import json

import numpy as np
import pytest

from src.data import (
    LABEL_NAMES,
    N_TEST_PER_CLASS,
    N_TRAIN_PER_CLASS,
    N_VAL_PER_CLASS,
    SPLITS_PATH,
    dedup_key,
    eligibility_masks,
    fingerprint,
    make_splits,
    normalize_text,
)

# =========================== 1. Normalizacja tekstu (wariant B) ===========================

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("early\\and in large numbers", "early and in large numbers"),  # ukośnik -> spacja
        # #39; - encja usuwana razem z jedną spacją-artefaktem przed nią (krok 2.5b)
        ("Wal-Mart #39;s profit", "Wal-Mart's profit"),
        ("Wal-Mart &#39;s profit", "Wal-Mart's profit"),
        ("Wal-Mart#39;s profit", "Wal-Mart's profit"),                 # bez spacji też działa
        ("Barclay brothers #39; deal", "Barclay brothers' deal"),
        ("bid  #39;genuine #39; TOKYO", "bid 'genuine' TOKYO"),        # prawdziwa spacja zostaje
        # quot; - to samo (krok 2.5c); przykłady z prawdziwych danych
        ("chants of  quot;Walter, Walter quot; from", 'chants of "Walter, Walter" from'),
        ("wondering,  quot;Who is he? quot; The", 'wondering, "Who is he?" The'),
        ("Summer Sizzler, quot; Aug. 11", 'Summer Sizzler," Aug. 11'),
        ("''Summer Sizzler", "''Summer Sizzler"),                      # oryginalne '' zostają
        # &lt; &gt; - bez spacji-artefaktu, nic nie usuwamy
        ("Texas Instruments &lt;TXN.N&gt;", "Texas Instruments <TXN.N>"),
        ("&lt;strong&gt;Opinion&lt;/strong&gt;", "<strong>Opinion</strong>"),
        ("too   many    spaces ", "too many spaces"),                   # nadmiarowe spacje
        ("Plain text (Reuters) Reuters - ok.", "Plain text (Reuters) Reuters - ok."),  # bez zmian
    ],
)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


def test_normalize_text_is_idempotent():
    """Dwukrotna normalizacja = jednokrotna (nie ma 'kaskadowych' podmian)."""
    raw = "A\\B #39;C quot;D&lt;E&gt;  F"
    once = normalize_text(raw)
    assert normalize_text(once) == once


# =========================== 2. Losowanie podziału (dane sztuczne) ==========================

@pytest.fixture
def synthetic_labels():
    """Sztuczne etykiety: 2000 przykładów/klasę w 'train', 600/klasę w 'test', wymieszane."""
    rng = np.random.default_rng(123)
    train = rng.permutation(np.repeat(np.arange(4), 2000))
    test = rng.permutation(np.repeat(np.arange(4), 600))
    return train, test


def test_split_sizes_and_strata(synthetic_labels):
    train_labels, test_labels = synthetic_labels
    splits = make_splits(train_labels, test_labels)
    expected = {"train": N_TRAIN_PER_CLASS, "val": N_VAL_PER_CLASS, "test": N_TEST_PER_CLASS}
    for name, per_class in expected.items():
        labels = (test_labels if name == "test" else train_labels)[splits[name]]
        counts = np.bincount(labels, minlength=4)
        assert counts.tolist() == [per_class] * 4, f"zła stratyfikacja w {name}: {counts}"


def test_train_val_disjoint(synthetic_labels):
    splits = make_splits(*synthetic_labels)
    assert set(splits["train"]).isdisjoint(splits["val"])


def test_indices_unique_and_sorted(synthetic_labels):
    splits = make_splits(*synthetic_labels)
    for name, idx in splits.items():
        assert len(idx) == len(set(idx)), f"powtórzone indeksy w {name}"
        assert idx == sorted(idx), f"nieposortowane indeksy w {name}"


def test_split_is_deterministic(synthetic_labels):
    assert make_splits(*synthetic_labels) == make_splits(*synthetic_labels)


def test_different_seed_gives_different_split(synthetic_labels):
    assert make_splits(*synthetic_labels, seed=42) != make_splits(*synthetic_labels, seed=43)


# =========================== 3. Odcisk danych =============================================

def test_fingerprint_detects_changes():
    base = fingerprint(["a b", "c"], [0, 1])
    assert base == fingerprint(["a b", "c"], [0, 1])   # deterministyczny
    assert base != fingerprint(["a b", "C"], [0, 1])   # zmiana tekstu
    assert base != fingerprint(["a b", "c"], [0, 2])   # zmiana etykiety
    assert base != fingerprint(["c", "a b"], [1, 0])   # zmiana kolejności
    assert base != fingerprint(["a", "b c"], [0, 1])   # przesunięcie granicy tekstów


# =========================== 4. Deduplikacja (wariant C) ==================================

def test_dedup_key_ignores_case_punctuation_and_artifacts():
    assert dedup_key("Ohio State Edges Marshall!") == dedup_key("ohio state edges  marshall")
    assert dedup_key("It #39;s ok") == dedup_key("It's ok")
    assert dedup_key("Ohio State") != dedup_key("Ohio Stage")


def test_eligibility_masks():
    train_texts = ["A b.", "a B", "c", "d"]   # "a B" to luźna kopia "A b." -> wykluczona
    test_texts = ["C!", "e", "E", "f"]        # "C!" ma kopię w train; "E" to kopia "e" w teście
    train_ok, test_ok = eligibility_masks(train_texts, test_texts)
    assert train_ok.tolist() == [True, False, True, True]
    assert test_ok.tolist() == [False, True, False, True]


def test_ineligible_examples_are_never_sampled(synthetic_labels):
    train_labels, test_labels = synthetic_labels
    rng = np.random.default_rng(7)
    train_ok = rng.random(len(train_labels)) > 0.2   # ok. 20% wykluczonych
    test_ok = rng.random(len(test_labels)) > 0.1     # ok. 10% wykluczonych
    splits = make_splits(train_labels, test_labels, train_eligible=train_ok, test_eligible=test_ok)
    for name in ("train", "val"):
        assert train_ok[splits[name]].all(), f"wylosowano wykluczony przykład w {name}"
    assert test_ok[splits["test"]].all(), "wylosowano wykluczony przykład w test"


# =========================== 5. Prawdziwy plik podziału ===================================

@pytest.fixture(scope="module")
def split_meta():
    if not SPLITS_PATH.exists():
        pytest.skip("Brak pliku podziału - uruchom: python -m src.data")
    return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def real_data():
    """Prawdziwe dane (z lokalnego cache HF) wczytane przez load_splits - z weryfikacją SHA-256."""
    pytest.importorskip("datasets")
    from src.data import load_splits
    return load_splits()


def test_split_file_metadata(split_meta):
    assert split_meta["split_seed"] == 42
    assert split_meta["label_names"] == LABEL_NAMES
    assert split_meta["sizes"] == {"train": 4000, "val": 1000, "test": 2000}
    assert "dedup" in split_meta, "plik podziału nie zawiera informacji o deduplikacji"


def test_split_file_train_val_disjoint(split_meta):
    assert set(split_meta["indices"]["train"]).isdisjoint(split_meta["indices"]["val"])


def test_real_labels_are_stratified(real_data):
    expected = {"train": 1000, "val": 250, "test": 500}
    for name, per_class in expected.items():
        counts = np.bincount(real_data[name]["label"], minlength=4)
        assert counts.tolist() == [per_class] * 4


def test_split_reproducible_from_scratch(split_meta):
    """Ponowna pełna procedura (deduplikacja + losowanie) daje ten sam plik (ta sama wersja numpy)."""
    from src.data import build_splits, load_raw
    if split_meta["numpy_version"] != np.__version__:
        pytest.skip("Inna wersja numpy niż przy tworzeniu pliku - plik JSON pozostaje źródłem prawdy.")
    splits, dedup = build_splits(load_raw())
    assert splits == split_meta["indices"]
    assert dedup == split_meta["dedup"]


def test_no_duplicates_within_or_across_parts(real_data):
    """Żaden luźny klucz nie powtarza się w obrębie całego podziału (train + val + test)."""
    all_keys = [dedup_key(t) for part in real_data.values() for t in part["text"]]
    assert len(all_keys) == len(set(all_keys)) == 7000


def test_no_artifacts_after_normalization(real_data):
    for name, part in real_data.items():
        for text in part["text"]:
            for artifact in ("\\", "#39;", "quot;", "&lt;", "&gt;"):
                assert artifact not in text, f"[{name}] pozostał artefakt {artifact!r}: {text[:80]}"
            assert text == text.strip() and "  " not in text