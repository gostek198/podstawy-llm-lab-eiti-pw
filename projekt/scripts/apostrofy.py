"""Krok 2.5b - analiza #39; w ag_news: czy stoi przed nim spacja i co jest po nim?

Uruchomienie (z folderu projekt/):  python -m scripts.apostrofy
"""
import re
from collections import Counter

from datasets import load_dataset

from src.data import DATASET_ID, DATASET_REVISION

CONTRACTIONS = {"s", "t", "re", "ve", "ll", "d", "m"}  # 's 't 're 've 'll 'd 'm

ds = load_dataset(DATASET_ID, revision=DATASET_REVISION)
texts = list(ds["train"]["text"]) + list(ds["test"]["text"])

before = Counter()        # co stoi bezpośrednio przed #39;
after_space = Counter()   # gdy przed jest spacja: jakie słowo stoi zaraz po #39;
examples_other = []       # przykłady: spacja przed, ale po nie ma skrótu typu 's

for text in texts:
    for m in re.finditer(r"&?#39;", text):
        prev = text[m.start() - 1] if m.start() > 0 else "<początek>"
        before["spacja" if prev == " " else f"inny znak ({prev!r})"] += 1
        if prev == " ":
            word = re.match(r"[A-Za-z]*", text[m.end():]).group(0)
            if word.lower() in CONTRACTIONS and not text[m.end() + len(word):][:1].isalpha():
                after_space[f"'{word.lower()}"] += 1
            else:
                after_space["<inne - nie skrót>"] += 1
                if len(examples_other) < 10:
                    examples_other.append(text[max(0, m.start() - 40): m.end() + 40])

print("Co stoi PRZED #39; (10 najczęstszych):")
for k, v in before.most_common(10):
    print(f"   {k:<20} {v:>7}")
print()
print("Gdy przed #39; jest spacja - co jest PO nim:")
for k, v in after_space.most_common():
    print(f"   {k:<22} {v:>7}")
print()
print("Przykłady 'spacja + #39; + nie skrót':")
for e in examples_other:
    print("   ...", e, "...")