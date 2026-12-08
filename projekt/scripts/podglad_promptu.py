"""Krok 3.4 - podgląd sformatowanych przykładów, maski straty, przycięć i pełnych długości.

Uruchomienie (z folderu projekt/):  python -m scripts.podglad_promptu
"""
import numpy as np

from src.data import LABEL_NAMES, load_splits
from src.prompt import IGNORE_INDEX, PromptFormatter, load_tokenizer

tok = load_tokenizer()
fmt = PromptFormatter(tok)
data = load_splits()
train = data["train"]

# 1. Jeden pełny przykład treningowy (klasa Sci/Tech - etykieta wielotokenowa).
label = LABEL_NAMES.index("Sci/Tech")
i = train["label"].index(label)
ex = fmt.encode_train(train["text"][i], label)
print("===== 1. Pełny przykład treningowy (dokładnie to, co widzi model) =====")
print(tok.decode(ex["input_ids"]))
print()

# 2. Końcówka token po tokenie: gdzie jest strata.
print("===== 2. Ostatnie 8 tokenów: maska straty =====")
for tid, lab in list(zip(ex["input_ids"], ex["labels"]))[-8:]:
    status = "STRATA" if lab != IGNORE_INDEX else "-100 (pomijany)"
    print(f"   {tok.convert_ids_to_tokens(tid)!r:<22} {status}")
n_sup = sum(lab != IGNORE_INDEX for lab in ex["labels"])
print(f"   długość: {len(ex['input_ids'])} tokenów, w tym ze stratą: {n_sup}")
print()

# 3. Przycięte newsy.
print("===== 3. Przycięte newsy (train) =====")
for news, lab in zip(train["text"], train["label"]):
    prompt_ids, truncated = fmt.encode_prompt(news)
    if truncated:
        n_orig = len(tok(news, add_special_tokens=False)["input_ids"])
        n_full = len(prompt_ids) + len(fmt.label_ids[lab])
        print(f"   [{LABEL_NAMES[lab]}] news: {n_orig} tok. -> pełna sekwencja po przycięciu: {n_full} tok.")
        print(f"      początek: {news[:90]}...")
print()

# 4. Pełne długości sekwencji (prompt + news + etykieta + <|im_end|>).
print("===== 4. Pełne długości sekwencji (tokeny) =====")
for name, part in data.items():
    lens = np.array([
        len(fmt.encode_prompt(news)[0]) + len(fmt.label_ids[lab])
        for news, lab in zip(part["text"], part["label"])
    ])
    print(f"   [{name:<5}] średnia {lens.mean():6.1f} | mediana {np.median(lens):4.0f} | "
          f"p95 {np.percentile(lens, 95):4.0f} | max {lens.max():4d} | suma {lens.sum():7d}")
print(f"   (założenie z deklaracji: ok. 120 tokenów na przykład)")