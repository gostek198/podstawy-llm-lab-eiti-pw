"""Krok 2.5c - analiza quot; w ag_news: czy przed nim też zawsze stoi spacja (artefakt z &)?

Uruchomienie (z folderu projekt/):  python -m scripts.cudzyslowy
"""
import re
from collections import Counter

from datasets import load_dataset

from src.data import DATASET_ID, DATASET_REVISION

ds = load_dataset(DATASET_ID, revision=DATASET_REVISION)
texts = list(ds["train"]["text"]) + list(ds["test"]["text"])

before = Counter()   # co stoi bezpośrednio przed quot;
examples = []

for text in texts:
    for m in re.finditer(r"&?quot;", text):
        prev = text[m.start() - 1] if m.start() > 0 else "<początek>"
        two_spaces = text[max(0, m.start() - 2): m.start()] == "  "
        if prev == " ":
            before["dwie spacje" if two_spaces else "jedna spacja"] += 1
        else:
            before[f"inny znak ({prev!r})"] += 1
        if len(examples) < 10:
            examples.append(text[max(0, m.start() - 40): m.end() + 40])

print("Co stoi PRZED quot; :")
for k, v in before.most_common(10):
    print(f"   {k:<22} {v:>7}")
print()
print("Przykłady:")
for e in examples:
    print("   ...", e, "...")