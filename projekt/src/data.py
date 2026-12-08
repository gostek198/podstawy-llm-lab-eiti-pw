"""Dane projektu: podział ag_news, normalizacja tekstu, deduplikacja i wczytywanie.

- Podział stratyfikowany, ziarno 42 (wspólne dla wszystkich konfiguracji):
    train 1000/klasę i val 250/klasę z oficjalnego train (rozłączne),
    test 500/klasę z oficjalnego test.
- Deduplikacja PRZED losowaniem (krok 2.6, wariant C):
    * z każdej grupy duplikatów w oficjalnym train losowalny jest tylko pierwszy egzemplarz,
    * z testu wykluczamy teksty mające kopię gdziekolwiek w oficjalnym train
      oraz powtórzenia wewnątrz testu.
- Plik z indeksami (data/splits/ag_news_splits.json) jest jedynym źródłem prawdy:
  losujemy RAZ, commitujemy, potem zawsze tylko wczytujemy.
- Normalizacja tekstu (wariant B): naprawa zepsutego kodowania, bez usuwania treści.

Utworzenie pliku podziału (z folderu projekt/):  python -m src.data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

# --- Stałe (zgodne z deklaracją, p. 3) -------------------------------------------------
DATASET_ID = "fancyzhx/ag_news"
DATASET_REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"  # z kroku 2.2
SPLIT_SEED = 42
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]  # kolejność = id etykiety 0..3
N_TRAIN_PER_CLASS = 1000
N_VAL_PER_CLASS = 250
N_TEST_PER_CLASS = 500

# Z której oficjalnej części pochodzi każda nasza część.
OFFICIAL_SPLIT = {"train": "train", "val": "train", "test": "test"}

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLITS_PATH = PROJECT_DIR / "data" / "splits" / "ag_news_splits.json"


# --- Normalizacja tekstu (wariant B) ---------------------------------------------------
_NORMALIZATION_RULES = [
    (re.compile(r"\\"), " "),         # dosłowny ukośnik zamiast złamania wiersza -> spacja
    # W ag_news "&" z encji zamienilo sie w spacje: " #39;" (100% wystapien) i " quot;"
    # (99,97%) - kroki 2.5b-c. Usuwamy wiec encje RAZEM z jedna spacja przed nia.
    (re.compile(r" ?&?#39;"), "'"),   # " #39;" / "#39;" / " &#39;" -> apostrof
    (re.compile(r" ?&?quot;"), '"'),  # " quot;" / "quot;" / " &quot;" -> cudzyslow
    (re.compile(r"&lt;"), "<"),
    (re.compile(r"&gt;"), ">"),
]
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Naprawia zepsute kodowanie znaków; niczego nie usuwa poza nadmiarowymi spacjami."""
    for pattern, replacement in _NORMALIZATION_RULES:
        text = pattern.sub(replacement, text)
    return _WHITESPACE.sub(" ", text).strip()


# --- Deduplikacja (wariant C) ----------------------------------------------------------
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
DEDUP_KEY_DESCRIPTION = "normalize_text -> lower() -> [^a-z0-9]+ zamienione na spację -> strip()"


def dedup_key(text: str) -> str:
    """'Luźny' klucz duplikatu: po normalizacji, małe litery, tylko litery i cyfry."""
    return _NON_ALNUM.sub(" ", normalize_text(text).lower()).strip()


def eligibility_masks(train_texts, test_texts) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca maski bool: które przykłady oficjalnego train/test wolno losować."""
    train_keys = [dedup_key(t) for t in train_texts]
    test_keys = [dedup_key(t) for t in test_texts]

    # train: z każdej grupy duplikatów tylko pierwszy egzemplarz (najniższy indeks)
    all_train_keys = set()
    train_ok = np.zeros(len(train_keys), dtype=bool)
    for i, key in enumerate(train_keys):
        if key not in all_train_keys:
            train_ok[i] = True
            all_train_keys.add(key)

    # test: bez kopii w CAŁYM oficjalnym train i bez powtórzeń wewnątrz testu
    seen_test = set()
    test_ok = np.zeros(len(test_keys), dtype=bool)
    for i, key in enumerate(test_keys):
        if key not in all_train_keys and key not in seen_test:
            test_ok[i] = True
        seen_test.add(key)

    return train_ok, test_ok


# --- Losowanie podziału ------------------------------------------------------------------
def stratified_sample(labels, n_per_class: int, rng: np.random.Generator, eligible=None) -> list[np.ndarray]:
    """Dla każdej klasy (0..3, po kolei) losuje n_per_class dopuszczonych indeksów bez zwracania."""
    labels = np.asarray(labels)
    eligible = np.ones(len(labels), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    samples = []
    for class_id in range(len(LABEL_NAMES)):
        class_indices = np.flatnonzero((labels == class_id) & eligible)  # rosnąco
        samples.append(rng.choice(class_indices, size=n_per_class, replace=False))
    return samples


def make_splits(train_labels, test_labels, seed: int = SPLIT_SEED,
                train_eligible=None, test_eligible=None) -> dict[str, list[int]]:
    """Zwraca posortowane indeksy części train/val/test."""
    # train + val: jedno losowanie 1250/klasę, dzielone na 1000 + 250 -> rozłączne z konstrukcji
    rng_trainval = np.random.default_rng(seed)
    per_class = stratified_sample(train_labels, N_TRAIN_PER_CLASS + N_VAL_PER_CLASS,
                                  rng_trainval, train_eligible)
    train = np.concatenate([s[:N_TRAIN_PER_CLASS] for s in per_class])
    val = np.concatenate([s[N_TRAIN_PER_CLASS:] for s in per_class])

    # test: osobny generator, żeby zmiany w train/val nigdy nie ruszyły testu
    rng_test = np.random.default_rng(seed)
    test = np.concatenate(stratified_sample(test_labels, N_TEST_PER_CLASS, rng_test, test_eligible))

    return {
        "train": sorted(int(i) for i in train),
        "val": sorted(int(i) for i in val),
        "test": sorted(int(i) for i in test),
    }


def build_splits(ds) -> tuple[dict[str, list[int]], dict]:
    """Pełna procedura: maski deduplikacji + losowanie. Zwraca (indeksy, informacje o deduplikacji)."""
    train_ok, test_ok = eligibility_masks(list(ds["train"]["text"]), list(ds["test"]["text"]))
    splits = make_splits(list(ds["train"]["label"]), list(ds["test"]["label"]),
                         train_eligible=train_ok, test_eligible=test_ok)
    dedup = {
        "key": DEDUP_KEY_DESCRIPTION,
        "official_train_excluded": int((~train_ok).sum()),
        "official_test_excluded": int((~test_ok).sum()),
    }
    return splits, dedup


# --- Odcisk danych (weryfikacja bez udostępniania tekstów) ------------------------------
def fingerprint(texts, labels) -> str:
    """SHA-256 z par (etykieta, SUROWY tekst) w kolejności indeksów."""
    h = hashlib.sha256()
    for text, label in zip(texts, labels):
        # json.dumps daje jednoznaczny zapis (cudzysłowy i znaki specjalne są escapowane)
        h.update((json.dumps([int(label), text], ensure_ascii=False) + "\n").encode("utf-8"))
    return h.hexdigest()


# --- Pobieranie z Hugging Face -----------------------------------------------------------
def load_raw(revision: str = DATASET_REVISION):
    """Pobiera ag_news w ściśle określonej rewizji i sprawdza nazwy etykiet."""
    from datasets import load_dataset  # import tutaj: reszta modułu działa bez `datasets`

    ds = load_dataset(DATASET_ID, revision=revision)
    names = ds["train"].features["label"].names
    if names != LABEL_NAMES:
        raise ValueError(f"Nieoczekiwane nazwy etykiet: {names}")
    return ds


# --- Tworzenie pliku podziału (wykonywane RAZ) ------------------------------------------
def create_split_file(path: Path = SPLITS_PATH, overwrite: bool = False) -> dict:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} już istnieje. Użyj --overwrite tylko świadomie.")

    ds = load_raw()
    splits, dedup = build_splits(ds)

    class_counts, sha256 = {}, {}
    for name, indices in splits.items():
        subset = ds[OFFICIAL_SPLIT[name]].select(indices)
        labels = list(subset["label"])
        class_counts[name] = {LABEL_NAMES[c]: labels.count(c) for c in range(len(LABEL_NAMES))}
        sha256[name] = fingerprint(list(subset["text"]), labels)

    data = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "split_seed": SPLIT_SEED,
        "numpy_version": np.__version__,
        "label_names": LABEL_NAMES,
        "official_split": OFFICIAL_SPLIT,
        "dedup": dedup,
        "sizes": {name: len(idx) for name, idx in splits.items()},
        "class_counts": class_counts,
        "sha256_raw": sha256,
        "indices": splits,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


# --- Wczytywanie podziału (używane przez trening i ewaluację) ----------------------------
def load_splits(path: Path = SPLITS_PATH, normalize: bool = True, verify: bool = True) -> dict:
    """Zwraca {"train"|"val"|"test": {"index": [...], "text": [...], "label": [...]}}."""
    meta = json.loads(path.read_text(encoding="utf-8"))
    ds = load_raw(meta["dataset_revision"])
    result = {}
    for name, indices in meta["indices"].items():
        subset = ds[meta["official_split"][name]].select(indices)
        texts, labels = list(subset["text"]), list(subset["label"])
        if verify and fingerprint(texts, labels) != meta["sha256_raw"][name]:
            raise ValueError(f"Odcisk SHA-256 części '{name}' się nie zgadza - inne dane!")
        if normalize:
            texts = [normalize_text(t) for t in texts]
        result[name] = {"index": list(indices), "text": texts, "label": labels}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tworzy plik podziału ag_news (raz).")
    parser.add_argument("--overwrite", action="store_true", help="nadpisz istniejący plik")
    args = parser.parse_args()

    info = create_split_file(overwrite=args.overwrite)
    print(f"Zapisano: {SPLITS_PATH}")
    print(f"Rewizja: {info['dataset_revision']}, ziarno: {info['split_seed']}, numpy: {info['numpy_version']}")
    print(f"Deduplikacja: wykluczono {info['dedup']['official_train_excluded']} z oficjalnego train "
          f"i {info['dedup']['official_test_excluded']} z oficjalnego test")
    for name in ("train", "val", "test"):
        print(f"[{name}] {info['sizes'][name]} przykładów, klasy: {info['class_counts'][name]}")
        print(f"        sha256: {info['sha256_raw'][name]}")