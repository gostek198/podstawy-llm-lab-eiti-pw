"""Krok 2.7 - tokenizacja etykiet, token końca i długości newsów w tokenach Qwen2.5.

Uruchomienie (z folderu projekt/):  python -m scripts.tokeny
"""
import numpy as np
from huggingface_hub import HfApi
from transformers import AutoTokenizer

from src.data import LABEL_NAMES, load_splits

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# 0. Rewizja modelu i podstawowe informacje o tokenizerze.
revision = HfApi().model_info(MODEL_ID).sha
print(f"Rewizja modelu {MODEL_ID}: {revision}")
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
print(f"Tokenizer: {type(tok).__name__}, rozmiar słownika: {len(tok)}")
print(f"eos_token: {tok.eos_token!r} (id {tok.eos_token_id}), pad_token: {tok.pad_token!r} (id {tok.pad_token_id})")
print(f"<|im_end|> id: {im_end_id}")
print()

# 1. Tokenizacja etykiet osobno.
print("Tokenizacja etykiet (osobno, bez tokenów specjalnych):")
label_ids = {}
for name in LABEL_NAMES:
    ids = tok(name, add_special_tokens=False)["input_ids"]
    label_ids[name] = ids
    print(f"   {name:<9} -> {len(ids)} tok.: {tok.convert_ids_to_tokens(ids)}  ids={ids}")
print()

# 2. Domyślny szablon czatu + zgodność tokenizacji etykiety w kontekście.
user_msg = "Classify this news: Example text."
prefix = tok.apply_chat_template([{"role": "user", "content": user_msg}],
                                 tokenize=False, add_generation_prompt=True)
print("Prefiks z DOMYŚLNEGO szablonu czatu (repr):")
print("  ", repr(prefix))
prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
user_ids = tok(user_msg, add_special_tokens=False)["input_ids"]
print(f"Narzut szablonu (tokeny prefiksu poza treścią wiadomości): {len(prefix_ids) - len(user_ids)}")
print()
print("Czy etykieta + <|im_end|> tokenizuje się w kontekście tak samo jak osobno?")
for name in LABEL_NAMES:
    full = tok(prefix + name + "<|im_end|>", add_special_tokens=False)["input_ids"]
    same_prefix = full[:len(prefix_ids)] == prefix_ids
    same_tail = full[len(prefix_ids):] == label_ids[name] + [im_end_id]
    print(f"   {name:<9} prefiks bez zmian: {same_prefix}, ogon = etykieta + <|im_end|>: {same_tail}")
print()

# 3. Długości newsów (znormalizowanych) w tokenach.
data = load_splits()
print("Długość newsa w tokenach (sam tekst, bez promptu):")
for split, part in data.items():
    lens = np.array([len(ids) for ids in tok(part["text"], add_special_tokens=False)["input_ids"]])
    print(f"   [{split:<5}] średnia {lens.mean():6.1f} | mediana {np.median(lens):4.0f} | "
          f"p95 {np.percentile(lens, 95):4.0f} | p99 {np.percentile(lens, 99):4.0f} | max {lens.max():4d} | "
          f">150: {(lens > 150).sum():3d} | >200: {(lens > 200).sum():3d}")