"""Prompt i format przykładów (etap 3).

Format (szablon czatu Qwen2.5, własny komunikat systemowy):
    <|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n
    <|im_start|>user\n{news}<|im_end|>\n
    <|im_start|>assistant\n{etykieta}<|im_end|>

- Strata liczona TYLKO na tokenach etykiety + <|im_end|> (prompt ma labels = -100).
- Przycinanie: tylko treść newsa, od końca, na poziomie tokenów. Budżet liczony z rezerwą
  na NAJDŁUŻSZĄ etykietę -> prompt danego newsa nie zależy od etykiety (ważne w ewaluacji).
"""
from __future__ import annotations

from src.data import LABEL_NAMES

# --- Stałe -------------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"  # z kroku 2.7
MAX_SEQ_LEN = 256          # deklaracja, p. 3
IGNORE_INDEX = -100        # wartość pomijana przez funkcję straty w PyTorch
END_TOKEN = "<|im_end|>"   # token końca odpowiedzi (= eos_token w Qwen2.5-Instruct)

SYSTEM_PROMPT = (
    "Classify the news article into exactly one category: "
    + ", ".join(LABEL_NAMES)
    + ". Answer with the category name only."
)


def load_tokenizer():
    """Tokenizer Qwen2.5-0.5B-Instruct w przypiętej rewizji."""
    from transformers import AutoTokenizer  # import tutaj: moduł da się zaimportować bez transformers

    return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)


class PromptFormatter:
    """Zamienia (news, etykieta) na tokeny wejścia i maskę straty."""

    def __init__(self, tokenizer, max_seq_len: int = MAX_SEQ_LEN, system_prompt: str = SYSTEM_PROMPT):
        self.tok = tokenizer
        self.max_seq_len = max_seq_len
        self.system_prompt = system_prompt

        self.end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
        if self.end_id != tokenizer.eos_token_id:
            raise ValueError(f"{END_TOKEN} (id {self.end_id}) nie jest eos_token ({tokenizer.eos_token_id})")

        # Tokeny każdej etykiety RAZEM z tokenem końca, np. Sci/Tech -> [Sci, /T, ech, <|im_end|>].
        self.label_ids = [
            tokenizer(name, add_special_tokens=False)["input_ids"] + [self.end_id] for name in LABEL_NAMES
        ]
        self.max_label_len = max(len(ids) for ids in self.label_ids)

        # Narzut promptu = długość promptu z pustym newsem.
        self.prompt_overhead = len(self._prompt_ids(""))
        self.max_news_tokens = max_seq_len - self.prompt_overhead - self.max_label_len
        if self.max_news_tokens <= 0:
            raise ValueError("Prompt + etykieta nie mieszczą się w limicie długości.")

    # --- Prompt -----------------------------------------------------------------------
    def build_prompt_text(self, news: str) -> str:
        """Tekst promptu z oficjalnego szablonu czatu, z otwartą turą asystenta."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": news},
        ]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _prompt_ids(self, news: str) -> list[int]:
        return self.tok(self.build_prompt_text(news), add_special_tokens=False)["input_ids"]

    def encode_prompt(self, news: str) -> tuple[list[int], bool]:
        """Zwraca (tokeny promptu, czy news został przycięty)."""
        news_ids = self.tok(news, add_special_tokens=False)["input_ids"]
        n_keep = min(len(news_ids), self.max_news_tokens)
        while True:
            text = news if n_keep == len(news_ids) else self.tok.decode(news_ids[:n_keep])
            ids = self._prompt_ids(text)
            # Zabezpieczenie: po złożeniu w szablon całość + najdłuższa etykieta musi się zmieścić.
            if len(ids) + self.max_label_len <= self.max_seq_len:
                return ids, n_keep < len(news_ids)
            n_keep -= 1

    # --- Przykład treningowy ----------------------------------------------------------
    def encode_train(self, news: str, label: int) -> dict:
        """input_ids = prompt + etykieta + <|im_end|>; labels = -100 na prompcie."""
        prompt_ids, truncated = self.encode_prompt(news)
        target_ids = self.label_ids[label]
        input_ids = prompt_ids + target_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [IGNORE_INDEX] * len(prompt_ids) + target_ids,
            "truncated": truncated,
        }