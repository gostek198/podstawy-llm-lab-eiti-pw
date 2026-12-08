"""Krok 2.6 - duplikaty i wyciek danych między częściami podziału.

Uruchomienie (z folderu projekt/):  python -m scripts.duplikaty
"""
import re
from collections import defaultdict

from src.data import load_raw, load_splits, normalize_text


def loose_key(text: str) -> str:
    """Klucz 'luźny': małe litery, tylko litery i cyfry, pojedyncze spacje."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def exact_key(text: str) -> str:
    return text


data = load_splits()  # znormalizowane teksty, z weryfikacją SHA-256

for level, key_fn in [("DOKŁADNE (po normalizacji)", exact_key), ("LUŹNE (bez interpunkcji, małe litery)", loose_key)]:
    print(f"========== Duplikaty: {level} ==========")
    keys = {name: [key_fn(t) for t in part["text"]] for name, part in data.items()}

    # 1. Duplikaty wewnątrz każdej części (+ konflikty etykiet).
    for name, part_keys in keys.items():
        groups = defaultdict(list)
        for i, k in enumerate(part_keys):
            groups[k].append(i)
        dup_groups = [g for g in groups.values() if len(g) > 1]
        extra_copies = sum(len(g) - 1 for g in dup_groups)
        conflicts = [g for g in dup_groups if len({data[name]["label"][i] for i in g}) > 1]
        print(f"[{name}] wewnątrz: {len(dup_groups)} grup duplikatów, "
              f"{extra_copies} nadmiarowych kopii, konflikty etykiet: {len(conflicts)}")
        for g in conflicts[:3]:
            labels = [data[name]["label"][i] for i in g]
            print(f"      konflikt {labels}: {data[name]['text'][g[0]][:110]}")

    # 2. Duplikaty między częściami (wyciek).
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        keys_a = set(keys[a])
        hits_b = [i for i, k in enumerate(keys[b]) if k in keys_a]
        print(f"[{a} ∩ {b}] przykładów w '{b}' mających kopię w '{a}': {len(hits_b)}")
        for i in hits_b[:3]:
            print(f"      {data[b]['text'][i][:110]}")
    print()

# 3. Kontekst: cały oficjalny zbiór.
print("========== Kontekst: pełny oficjalny zbiór (dokładne, po normalizacji) ==========")
ds = load_raw()
full_train = [normalize_text(t) for t in ds["train"]["text"]]
full_test = [normalize_text(t) for t in ds["test"]["text"]]
full_train_set = set(full_train)
print(f"oficjalny train: {len(full_train)} tekstów, unikalnych {len(full_train_set)} "
      f"(kopii: {len(full_train) - len(full_train_set)})")
n_leak = sum(t in full_train_set for t in full_test)
print(f"oficjalny test: {n_leak} z {len(full_test)} ma dokładną kopię w oficjalnym train "
      f"({100 * n_leak / len(full_test):.2f}%)")