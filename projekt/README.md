# Projekt – Temat 4: Efektywne dostrajanie i kwantyzacja (PEFT, LoRA, QLoRA)

**Przedmiot:** Podstawy wielkich modeli językowych z zastosowaniami (EiTI PW)
**Autor:** Krystian Gostomski (zespół jednoosobowy)
**Deklaracja tematu:** [deklaracja.pdf](deklaracja.pdf) (wersja 2, 08.12.2026)

## Pytanie badawcze

Ile jakości klasyfikacji (accuracy, makro-F1) traci QLoRA (NF4, 4-bit) względem LoRA w fp16
i pełnego dostrajania modelu Qwen2.5-0.5B-Instruct na zbiorze ag_news, a ile w zamian oszczędza
pamięci GPU i czasu treningu? Jak ranga LoRA (r) i wybór modułów docelowych wpływają na
kompromis jakość–koszt?

## Zakres

| Kod | Porównanie | Status |
|---|---|---|
| B1 | LoRA (r=16, wszystkie warstwy liniowe) vs pełne dostrajanie | – |
| B2 | QLoRA NF4 vs LoRA fp16 | – |
| B3 | Ablacja: r ∈ {4, 16, 64} × {uwaga q,k,v,o / wszystkie warstwy liniowe} | – |
| R1 (opcj.) | Kwantyzacja do inferencji: fp16 vs 8-bit vs 4-bit | – |

## Struktura

```
projekt/
├── configs/       # konfiguracje przebiegów (YAML)
├── src/           # logika: dane, prompt, punktowanie etykiet, trening, metryki
├── tests/         # testy jednostkowe
├── notebooks/     # notatniki Colab (klonują repo i importują src/)
├── data/splits/   # wyłącznie indeksy podziału – bez tekstów newsów
├── results/       # metryki przebiegów (JSON/CSV) i wykresy
└── raport/        # raport (zał. B) i deklaracja użycia narzędzi AI (zał. C)
```

## Dane i licencja

Zbiór `fancyzhx/ag_news` (Hugging Face) nie ma określonej licencji; używany wyłącznie w celach
dydaktycznych. Repozytorium **nie redystrybuuje** tekstów – zawiera tylko skrypt pobierający
zbiór i indeksy podziału (ziarno 42).

## Uruchomienie

Uzupełniane w miarę postępu prac.
