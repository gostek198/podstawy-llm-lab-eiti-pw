"""Krok 2.2 - ogladanie zbioru ag_news przed zaprojektowaniem podziału.

Uruchomienie (z folderu projekt/):  python scripts/ogledziny_danych.py
"""
from collections import Counter
import statistics

from datasets import load_dataset
from huggingface_hub import HfApi

DATASET_ID = "fancyzhx/ag_news"

# 1. Rewizja (hash commitu) zbioru na Hugging Face - do powtarzalności.
info = HfApi().dataset_info(DATASET_ID)
print(f"Rewizja zbioru {DATASET_ID}: {info.sha}")
print()

# 2. Pobranie zbioru (trafia do lokalnego cache HF, ok. 30 MB).
ds = load_dataset(DATASET_ID, revision=info.sha)
print(ds)
print()

# 3. Pola i mapowanie etykiet.
features = ds["train"].features
print("Pola:", features)
label_names = features["label"].names
print("Mapowanie etykiet:", dict(enumerate(label_names)))
print()

# 4. Rozkład klas w każdej części.
for split in ds:
    counts = Counter(ds[split]["label"])
    print(f"[{split}] rozkład klas:")
    for label_id in sorted(counts):
        print(f"   {label_id} {label_names[label_id]:<9} {counts[label_id]:>6}")
print()

# 5. Długości tekstów (w znakach) i puste wpisy.
for split in ds:
    lengths = [len(t) for t in ds[split]["text"]]
    empty = sum(1 for t in ds[split]["text"] if not t.strip())
    print(
        f"[{split}] długość w znakach: min={min(lengths)}, "
        f"mediana={statistics.median(lengths)}, max={max(lengths)}, puste={empty}"
    )
print()

# 6. Po jednym przykładzie na klasę (początek tekstu).
for label_id, name in enumerate(label_names):
    example = next(ex for ex in ds["train"] if ex["label"] == label_id)
    print(f"--- {name} ---")
    print(example["text"][:300])
    print()


# 7. Artefakty w tekście: ukośniki zamiast złamań wiersza i encje HTML.
import re

patterns = {
    "ukośnik \\": re.compile(r"\\"),
    "#39; (apostrof)": re.compile(r"#39;"),
    "quot; (cudzysłów)": re.compile(r"quot;"),
    "&amp;": re.compile(r"&amp;"),
    "&lt; / &gt; (znaczniki HTML)": re.compile(r"&lt;|&gt;"),
    "inne encje &xxx;": re.compile(r"&(?!amp;|lt;|gt;|quot;)[a-z]+;"),
}
for split in ds:
    texts = ds[split]["text"]
    print(f"[{split}] odsetek tekstów zawierających:")
    for name, pattern in patterns.items():
        n = sum(1 for t in texts if pattern.search(t))
        print(f"   {name:<30} {n:>6}  ({100 * n / len(texts):.2f}%)")
    # Przykład tekstu z encją HTML, żeby zobaczyć, jak to wygląda.
    sample = next((t for t in texts if "#39;" in t or "&lt;" in t), None)
    if sample:
        print("   przykład:", sample[:250])
    print()