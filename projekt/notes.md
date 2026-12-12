# Notatki z realizacji projektu – Temat 4: LoRA / QLoRA

Dziennik prac: co i po co robiłem w każdym etapie, jakie decyzje podjąłem i dlaczego.
Źródło liczb i uzasadnień do raportu (zał. B).

---

## Etap 1 – Szkielet repozytorium (08.12.2026)

**Do czego służył:** przygotować miejsce na projekt w repozytorium przedmiotu, tak żeby kod,
dane (indeksy), wyniki i raport miały stałe, przewidywalne lokalizacje.

**Co zrobiłem:**
- Projekt umieściłem w podfolderze `projekt/` repozytorium `podstawy-llm-lab-eiti-pw`, obok labów.
- Strukturę zaplanowałem tak: `src/` (logika), `tests/`, `scripts/` (analizy), `notebooks/` (Colab),
  `configs/`, `data/splits/`, `results/`, `raport/`.
- Dołączyłem deklarację tematu (`deklaracja.pdf`, wersja 2).

**Decyzje:**
- **Logika w modułach `.py`, notatniki tylko cienkie** (klonują repo i importują `src/`). Ten sam kod
  punktowania i treningu użyję w kilkunastu przebiegach, więc nie może istnieć w kilku kopiach.
  Moduły można też testować lokalnie.
- **`requirements.txt` na razie bez przypiętych wersji.** Przypnę je po pierwszym uruchomieniu w Colab.
  `torch` celowo pominąłem, bo Colab ma go preinstalowanego z właściwą wersją CUDA.

---

## Etap 2 – Dane (08.12.2026)

**Do czego służył:** przygotować **stały, powtarzalny i wolny od wycieku** podział danych
(train / val / test) i ustalić fakty o tekście i tokenizacji, od których zależą prompt (etap 3)
i ewaluacja (etap 4).

### 2.1 Środowisko lokalne
- venv `projekt/.venv` (Python 3.13.7; ignorowany przez git).
- Wersje: datasets 5.2.0, transformers 5.27.0, numpy 2.5.5, pytest 9.2.0, jinja2 (szablon czatu).
- Bez torcha: do danych i tokenizera nie jest potrzebny.

### 2.2 Oględziny zbioru – `scripts/ogledziny_danych.py`
**Po co:** poznać faktyczną postać zbioru przed zaprojektowaniem losowania.

| Fakt | Wartość |
|---|---|
| Zbiór, rewizja | `fancyzhx/ag_news`, `eb185aade064a813bc0b7f42de02595523103ca4` |
| Oficjalny train / test | 120 000 / 7 600 |
| Rozkład klas | idealnie zrównoważony: 30 000 / 1 900 na klasę |
| Etykiety | 0 World, 1 Sports, 2 Business, 3 Sci/Tech |
| Format tekstu | tytuł + opis sklejone spacją; często znacznik źródła, np. `(Reuters) Reuters -` |
| Długość (znaki) | min 100, mediana ok. 230, max ok. 1000; brak pustych |

Zauważony szum etykiet: news o grze „Madden NFL” ma etykietę Sci/Tech (przyda się w analizie pomyłek).

### 2.2b Artefakty kodowania (dopisane do `scripts/ogledziny_danych.py`)
**Po co:** ocenić skalę zepsutego kodowania znaków w tekstach.

| Artefakt | train | test |
|---|---|---|
| `#39;` (apostrof) | 24,75% | 25,00% |
| `\` zamiast złamania wiersza | 10,96% | 10,63% |
| `&lt;` / `&gt;` (znaczniki HTML, symbole giełdowe `<TXN.N>`) | 4,37% | 3,97% |
| `quot;` (cudzysłów) | 3,96% | 4,08% |
| `&amp;`, inne encje | 0% | 0% |

Rozkład w train i test jest taki sam, więc artefakty nie faworyzują żadnej części.

**Decyzja – wariant B (minimalna normalizacja):** naprawiam zepsute kodowanie na właściwe znaki
i **nie usuwam żadnej treści** (znaczniki `<strong>`, symbole giełdowe i źródła zostają).
Uzasadnienie: tekst bliższy danym pretreningowym Qwen i mniej tokenów. Ta sama deterministyczna
funkcja trafia do wszystkich części i konfiguracji, więc nie faworyzuje żadnej metody.

### 2.3 Projekt losowania
**Po co:** zatwierdzić metodę przed implementacją.
- train + val: dla każdej klasy jedno losowanie **1 250 bez zwracania** (`np.random.default_rng(42)`),
  z czego pierwsze 1 000 trafia do train, a 250 do val. **Rozłączność wynika z konstrukcji.**
- test: **osobny generator** (ziarno 42), 500 na klasę. Zmiany w train/val nie ruszają testu.
- Ziarno 42 dotyczy tylko podziału. Ziarna 0/1/2 z deklaracji dotyczą losowości treningu.
- **Plik JSON z indeksami jest jedynym źródłem prawdy:** NumPy nie gwarantuje identycznych liczb
  losowych między wersjami, więc losuję raz, commituję, a potem zawsze tylko wczytuję.
- Odcisk SHA-256 liczę z **surowych** tekstów: weryfikuje pobranie danych bez ich udostępniania.

### 2.4 Implementacja – `src/data.py`
**Po co:** jeden moduł odpowiedzialny za dane, używany później przez trening i ewaluację.
- `normalize_text` – wariant B.
- `dedup_key`, `eligibility_masks` – deduplikacja (2.6).
- `stratified_sample`, `make_splits`, `build_splits` – losowanie.
- `fingerprint` – SHA-256 par (etykieta, surowy tekst).
- `load_raw` – pobranie zbioru w przypiętej rewizji i kontrola nazw etykiet.
- `create_split_file` – tworzy `data/splits/ag_news_splits.json`. **Nie nadpisze go bez `--overwrite`.**
- `load_splits` – **tego używa reszta projektu:** wczytuje indeksy, weryfikuje SHA-256, normalizuje.

### 2.5 Testy – `tests/test_data.py`
**Po co:** automatyczny dowód poprawności, uruchamiany jedną komendą.

**Najważniejsze odkrycie:** pierwsza wersja normalizacji dawała `Wal-Mart 's`. Analiza danych:
- `scripts/apostrofy.py`: przed `#39;` **zawsze** stoi spacja (47 105 / 47 105 wystąpień),
- `scripts/cudzyslowy.py`: przed `quot;` w 99,97% (10 188 / 10 191); cudzysłów otwierający ma
  **dwie** spacje (prawdziwa + artefakt), zamykający jedną.

Wniosek: w ag_news znak `&` z encji zamienił się w spację. **Poprawka:** encję usuwam razem z jedną
spacją przed nią (regex ` ?&?#39;` i ` ?&?quot;`). Przykład: `bid  #39;genuine #39; TOKYO` daje
`bid 'genuine' TOKYO`. Oryginalne `''` (dwa apostrofy jako cudzysłów) zostają.

### 2.6 Duplikaty i wyciek – `scripts/duplikaty.py`
**Po co:** ten sam news w train i test zawyżałby wynik (wyciek danych).
- Przed poprawką: 1 news (`No. 9 Ohio State Edges Marshall...`) był w train i test, a w teście
  była 1 para prawie identycznych tekstów.
- Kontekst: oficjalny train ma 148 dokładnych kopii, a 17 oficjalnych przykładów testowych (0,22%)
  ma kopię w oficjalnym train.

**Decyzja – wariant C (deduplikacja przed losowaniem):**
- klucz „luźny”: tekst po normalizacji, małe litery, tylko litery i cyfry,
- train: z każdej grupy duplikatów losowalny jest tylko pierwszy egzemplarz,
- test: wykluczone teksty z kopią w **całym** oficjalnym train oraz powtórzenia wewnątrz testu,
- wykluczono **296** przykładów z oficjalnego train i **31** z oficjalnego test,
- po ponownym losowaniu: **0 duplikatów i 0 wycieku** (klucz dokładny i luźny), przy idealnej stratyfikacji.

Zmiana podziału była uprawniona, bo nastąpiła przed jakimkolwiek treningiem i commitem.

### 2.7 Tokenizacja – `scripts/tokeny.py`
**Po co:** fakty potrzebne do promptu (etap 3) i punktowania etykiet (etap 4).

- Model `Qwen/Qwen2.5-0.5B-Instruct`, rewizja `7ae557604adf67be50417f59c2c2f167def9a775`.
- `eos_token = <|im_end|>` (id 151645), `pad_token = <|endoftext|>` (id 151643). To **różne tokeny**,
  więc maskowanie paddingu nie usunie tokenu końca ze straty.

| Etykieta | Tokeny | Liczba tokenów z `<|im_end|>` |
|---|---|---|
| World | `World` | 2 |
| Sports | `Sports` | 2 |
| Business | `Business` | 2 |
| Sci/Tech | `Sci` `/T` `ech` | 4 |

- **Korekta względem deklaracji:** zakładałem przykładowo `Sci`, `/`, `Tech`, a faktycznie jest
  `Sci`, `/T`, `ech`.
- Tokenizacja etykiety w kontekście promptu jest **identyczna** jak osobno, dla wszystkich 4 etykiet
  (BPE nie skleja promptu z etykietą).
- Domyślny szablon czatu dokleja komunikat systemowy „You are Qwen, created by Alibaba Cloud...”.
  Narzut szablonu wynosi 29 tokenów.

| Długość newsa (tokeny) | średnia | mediana | p95 | p99 | max | >200 |
|---|---|---|---|---|---|---|
| train | 50,6 | 48 | 77 | 118 | 270 | 5 |
| val | 50,8 | 49 | 80 | 107 | 146 | 0 |
| test | 50,5 | 48 | 77 | 112 | 188 | 0 |

Deklaracja zakładała ok. 120 tokenów na przykład (prompt + news + etykieta), a realnie wychodzi
ok. 105–110, więc szacunek czasu GPU jest ostrożny.

---

## Ściąga do raportu – etap 2

| Element | Wartość |
|---|---|
| Podział | train 4000 / val 1000 / test 2000 (1000 / 250 / 500 na klasę), ziarno 42 |
| Deduplikacja | wykluczono 296 (train) i 31 (test); 0 duplikatów i 0 wycieku |
| SHA-256 train | `9e044ea46be6153a20c58a5d8ac93e340682cb71330b69d7b87071093be7e0e3` |
| SHA-256 val | `fb4fc884154367ff16de1b3bdbc5ae439a2512b712247b412734a109a86b5e8d` |
| SHA-256 test | `ea581533c0b7a4b6885b379845782069d9f19c4963e40f6f48cc968ec37f7529` |
| Testy | 30 / 30 (`python -m pytest -v`) |

## Jak odtworzyć (z folderu `projekt/`, aktywny venv)

```powershell
python -m pytest -v               # testy: normalizacja, podział, deduplikacja, plik podziału
python -m scripts.duplikaty       # kontrola duplikatów i wycieku
python -m scripts.tokeny          # tokenizacja etykiet i długości
python -m src.data --overwrite    # TYLKO świadomie: ponowne losowanie podziału
```

## Do zapamiętania na kolejne etapy
- **Etap 3 (prompt):** zdecydować o komunikacie systemowym (domyślny Qwen czy własny, krótki,
  z instrukcją klasyfikacji). Przycinać **tylko treść newsa, od końca, nigdy etykiety**, tak żeby
  całość mieściła się w 256 tokenach (dotyczy ok. 5 przykładów treningowych).
- **Etap 4 (ewaluacja):** `Sci/Tech` ma 4 składniki sumy log-prawdopodobieństw, pozostałe etykiety po 2.
  Kontrola średnią po tokenach jest więc istotna, zwłaszcza dla modelu bez dostrajania.
- Przypiąć rewizję modelu w kodzie (jak rewizję zbioru).
- **Ograniczenie do raportu:** Qwen2.5 mógł widzieć ag_news w pretreningu (kontaminacja).
  Tego nie da się kontrolować, ale wpływ jest jednakowy dla wszystkich porównywanych metod.

  
---

## Etap 3 – Prompt i format treningowy (08.12.2026)

**Do czego służył:** ustalić, **co dokładnie widzi model** i **na których tokenach liczona jest strata**.
Ten sam format posłuży do treningu (etap 5) i punktowania etykiet w ewaluacji (etap 4).

### 3.1 Projekt promptu (decyzje)
- **Własny komunikat systemowy z instrukcją**, w wiadomości użytkownika tylko news. Szablon czatu Qwen
  zawsze dodaje komunikat systemowy (domyślny „You are Qwen...”), więc zastąpiłem go instrukcją zadania
  z listą etykiet. Dzięki temu pomiar zero-shot ma sens, a prompt jest identyczny dla wszystkich metod.
- Prompt po angielsku (dane i etykiety są angielskie).
- **Strata tylko na etykiecie i `<|im_end|>`**. Prompt ma `labels = -100`. Znak nowej linii, który szablon
  dokleja po `<|im_end|>`, pomijam: odpowiedź kończy się na `<|im_end|>`, tak jak w ewaluacji.
- **Przycinanie:** tylko treść newsa, od końca, na poziomie tokenów. Budżet liczony z rezerwą na
  **najdłuższą** etykietę (4 tokeny), więc **prompt danego newsa nie zależy od etykiety**. To ważne
  w ewaluacji, gdzie dla jednego wejścia punktuję 4 etykiety.
- Prompt budowany oficjalnym `apply_chat_template` (format, na którym trenowano Qwen).

Ostateczny format:
```
<|im_start|>system
Classify the news article into exactly one category: World, Sports, Business, Sci/Tech. Answer with the category name only.<|im_end|>
<|im_start|>user
{news}<|im_end|>
<|im_start|>assistant
{etykieta}<|im_end|>
```

### 3.2 Implementacja – `src/prompt.py`
- Stałe: `MODEL_ID`, **`MODEL_REVISION = 7ae557604adf67be50417f59c2c2f167def9a775`** (przypięta),
  `MAX_SEQ_LEN = 256`, `IGNORE_INDEX = -100`, `SYSTEM_PROMPT` (budowany z `LABEL_NAMES`).
- `PromptFormatter`: `build_prompt_text` (tekst promptu), `encode_prompt` (tokeny promptu i flaga
  przycięcia), `encode_train` (`input_ids`, `attention_mask`, `labels`).
- Zmierzone: **narzut promptu 40 tokenów**, **budżet na news 212**
  (256 − 40 − 4 = 212).

### 3.3 Testy – `tests/test_prompt.py` (13 testów; razem z etapem 2: 43 / 43)
- Dokładny tekst promptu, znak po znaku.
- **Maska straty:** dla każdej z 4 etykiet `-100` na całym prompcie, strata tylko na etykiecie
  i `<|im_end|>`. Po zdekodowaniu nadzorowanych tokenów wychodzi np. `Sci/Tech<|im_end|>`.
- Prompt nie zależy od etykiety.
- Przy przycinaniu komunikat systemowy, koniec szablonu i etykieta zostają nietknięte; długość ≤ 256.
- Na wszystkich 7 000 prawdziwych przykładach: każda etykieta się mieści.
- Tokenizacja nieprzyciętych promptów odtwarza tekst bez strat.

### 3.4 Podgląd – `scripts/podglad_promptu.py`
- Przykładowa sekwencja Sci/Tech: 98 tokenów, z czego **4 ze stratą** (`Sci`, `/T`, `ech`, `<|im_end|>`).
- **Przycięte newsy: 4 w train** (oryginalnie 227, 243, 251 i 270 tokenów), **0 w val i test**.
- Obserwacje o danych: po normalizacji widać surowe znaczniki HTML z linkami (`<A HREF=...>`),
  które wydłużają niektóre newsy. Literówki typu `cant` czy `Systemshas` są w oryginale; nie ruszam ich.

| Pełna sekwencja (tokeny) | średnia | mediana | p95 | max | suma |
|---|---|---|---|---|---|
| train | 93,0 | 91 | 120 | 256 | 372 134 |
| val | 93,3 | 91 | 122 | 189 | 93 281 |
| test | 93,0 | 91 | 119 | 232 | 185 933 |

**Wniosek dla budżetu GPU:** średnio 93 tokeny zamiast założonych w deklaracji ok. 120 (o ok. 22% mniej),
czyli ok. 372 tys. tokenów na epokę. Szacunek czasu z deklaracji jest ostrożny. Zweryfikuję go
w pilotażu (etap 6), uwzględniając padding w batchach.

## Do zapamiętania na kolejne etapy (aktualizacja)
- **Etap 4:** punktowanie korzysta z `PromptFormatter.encode_prompt` i `label_ids`. Dla jednego newsa jest
  jeden prompt i 4 kontynuacje. `Sci/Tech` ma 4 składniki sumy, pozostałe etykiety po 2.
- **Etap 5:** batche z dynamicznym paddingiem (`pad_token = <|endoftext|>`, `labels = -100` na paddingu).



---

## Etap 4 – Ewaluacja przez punktowanie etykiet (08–10.12.2026)

**Do czego służył:** zbudować „miernik” projektu. Tym samym, przetestowanym kodem oceniany będzie
każdy przebieg B1–B3. Do tego pomiar zero-shot jako linia bazowa i test poprawności całego łańcucha.

### 4.1–4.2 PyTorch z GPU (lokalnie)
- Sterownik NVIDIA 595.97 obsługuje CUDA do 13.2.
- Zainstalowany **`torch 2.14.1+cu130`** z serwera PyTorch (`--index-url .../whl/cu130`). Zwykły PyPI
  na Windowsie ma tylko wersję CPU.
- RTX 4050 Laptop, 6,44 GB. Karta obsługuje bf16, ale **cały projekt liczy w fp16**, bo T4 w Colab
  nie ma bf16, a ten sam kod ma działać w obu miejscach.

### 4.3 Projekt punktowania (zgodnie z deklaracją, p. 4)
- `score_sum(y) = Σ log p(tᵢ | prompt, t<ᵢ)` po wszystkich tokenach etykiety, z `<|im_end|>`
  (teacher forcing). Predykcja = argmax. **Wynik główny.**
- `score_mean = score_sum / liczba tokenów`: **kontrola wrażliwości** na długość etykiety.
- `softmax(score_sum)`: rozkład nad klasami do „miękkiej” macierzy pomyłek.
- Dla newsa batch 4 sekwencji (prompt + etykieta) w **jednym przejściu** przez model. Bez KV cache:
  prościej i identycznie dla fp16, LoRA, QLoRA i R1.
- Padding z prawej strony, `log_softmax` w fp32, `model.eval()` i `torch.inference_mode()`.
- Zapisywane wyniki per przykład (indeks, etykieta, 4 wartości `score_sum`), **potrzebne do
  sparowanego bootstrapu**.
- Metryki zaimplementowane samodzielnie (`src/metrics.py`), bez scikit-learn.

### 4.4 Implementacja – `src/metrics.py`, `src/scoring.py`
- **Oszczędność pamięci:** słownik Qwen ma ok. 152 tys. tokenów. Pełne `model(...)` liczyłoby logity
  dla każdej pozycji (ok. 5 GB dla 32 newsów). Zamiast tego: dekoder → stany ukryte tylko na pozycjach
  przewidujących tokeny etykiet → `lm_head`. Matematycznie to samo, a pamięć spada do ok. 0,3 GB.
- Przesunięcie o jeden: token na pozycji `p` jest przewidywany przez logit z pozycji `p−1`.
- Funkcje: `load_model`, `score_batch`, `score_texts`, `run_evaluation`.
- Pierwszy test na 2 zmyślonych newsach: NASA → Sci/Tech (−1,88), Real Madrid → Sports (−0,09).

### 4.5 Testy – `tests/test_scoring.py` (11 testów; łącznie 54 / 54)
- Metryki na ręcznie policzonych przykładach (accuracy, macierz pomyłek, F1, makro-F1, softmax).
- Przykład, w którym suma i średnia dają różne predykcje (sens kontroli średnią).
- **Kluczowy test:** szybkie punktowanie w batchu z paddingiem = **niezależna, naiwna implementacja**
  (pełne `model(...)`, sekwencja po sekwencji). Model wczytany w fp32, tolerancja 1e-3.
- Niezależność od paddingu i od wielkości batcha. Poprawna struktura wyników.

### 4.6 Zero-shot na walidacji – `scripts/zero_shot.py` → `results/zero_shot_val.json`
Model bez dostrajania, fp16. **Tylko walidacja**: test zostaje do jednorazowej oceny na końcu.

| Wariant | accuracy | makro-F1 |
|---|---|---|
| **Suma (główny)** | **0,634** | **0,586** |
| Średnia (kontrola) | 0,650 | 0,618 |

Zgodność predykcji suma vs średnia: 98,2%. F1 per klasa (suma): World 0,705, Sports 0,93,
Business 0,59, Sci/Tech 0,12.

| prawdziwa \ przewidziana | World | Sports | Business | Sci/Tech |
|---|---|---|---|---|
| World | 147 | 5 | 97 | 1 |
| Sports | 1 | 226 | 23 | 0 |
| Business | 5 | 0 | 245 | 0 |
| Sci/Tech | 14 | 5 | 215 | 16 |

**Interpretacja:**
- Wynik 63,4% przy 25% dla losowania potwierdza, że łańcuch dane → prompt → punktowanie → metryki działa.
- **Model nadużywa klasy Business** (580 predykcji na 250 prawdziwych). Sci/Tech prawie zawsze
  trafia do Business (215 / 250), bo wiele newsów Sci/Tech w ag_news dotyczy firm technologicznych.
  Granica jest merytorycznie rozmyta, a model bez treningu nie zna konwencji zbioru.
- Błędy są „pewne”: średni softmax dla prawdziwych Sci/Tech to 0,78 na Business.
- **Kara za długość etykiety jest realna, ale mała:** średnia zamiast sumy podnosi liczbę predykcji
  Sci/Tech z 17 do 35 i accuracy o 1,6 p.p., ale zmienia tylko 18 / 1000 predykcji. Główna przyczyna
  błędów jest merytoryczna. Po dostrojeniu sprawdzę, czy zgodność suma vs średnia rośnie do ok. 100%.
- Makro-F1 jest niższe od accuracy, bo ciągnie je w dół F1 = 0,12 dla Sci/Tech.
- Zasoby (RTX 4050, tylko orientacyjnie): 33 ms / przykład przy batchu 16 newsów, szczytowo 1,6 GB.

## Do zapamiętania na kolejne etapy (aktualizacja)
- **Linia bazowa do raportu:** zero-shot 63,4% accuracy i 0,586 makro-F1 (val).
- **Hipoteza do analizy:** czy LoRA i QLoRA uczą się rozróżniać Business i Sci/Tech równie dobrze
  jak pełne dostrajanie (porównać F1 per klasa i macierze pomyłek).
- **Etap 5:** po treningu ewaluacja przez `run_evaluation`, z zapisem wyników per przykład.
  Sprawdzić wersję torch w Colab i wpisać wersje do `requirements.txt`.

  ## Etap 5 – Trening: pełne FT / LoRA / QLoRA (10.12.2026)

Cel: jeden kod treningu dla trzech metod, z pomiarem kosztów, checkpointami i wznawianiem,
konfiguracje eksperymentów B1–B3 w jednym pliku oraz testy.

### 5.1 Decyzje projektowe
- **Własna pętla treningowa** zamiast HF Trainer: pełna kontrola nad pomiarami (czas kroku, VRAM)
  i identyczny przebieg dla trzech metod.
- **full:** wagi fp32 + autocast fp16, **AdamW 8-bit** (bitsandbytes), **gradient checkpointing**.
- **lora:** model bazowy fp16 (zamrożony), adaptery fp32, autocast fp16, AdamW, bez checkpointingu.
- **qlora:** jak lora, ale warstwy liniowe modelu bazowego w **NF4** (double quantization,
  obliczenia fp16). **Bez** `prepare_model_for_kbit_training` (rzutowałoby osadzenia na fp32
  i włączało checkpointing) → LoRA i QLoRA różnią się **wyłącznie** kwantyzacją.
- LoRA: dropout 0,05, bias none, **alfa = 2r** (stała skala alfa/r = 2 w ablacji rangi).
  Warstwy: `all_linear` = q, k, v, o, gate, up, down; `attention` = q, k, v, o.
- `use_kernels=False` wszędzie: transformers 5.x przy wczytywaniu z `device_map` (u nas tylko QLoRA)
  podmienia warstwy na „hub kernels” (Liger, wymagają triton) → metody liczyłyby różnymi implementacjami.
- Harmonogram LR: liniowa rozgrzewka (5% kroków), potem liniowy spadek do 0. Przycinanie gradientów 1,0.
- Tasowanie zależne tylko od (ziarno, epoka), dynamiczny padding z prawej.

### 5.2 Środowisko
peft 0.22.0, bitsandbytes 0.50.2, accelerate 1.16.0, psutil 7.2.2. Ostrzeżenia „triton not found”
i „HF_TOKEN” są niegroźne.

### 5.3 Budowa modelu – `scripts/sprawdz_modele.py`
| | trenowane parametry | dtype trenowanych / zamrożonych | warstwy 4-bit | checkpointing | wagi na GPU |
|---|---|---|---|---|---|
| full | 494 032 768 (100%) | fp32 | 0 | tak | 1,98 GB |
| lora | 8 798 208 (1,750%) | fp32 / fp16 | 0 | nie | 1,03 GB |
| qlora | 8 798 208 (1,750%) | fp32 / fp16 + uint8 | 168 | nie | 0,49 GB |

- 168 modułów LoRA = 24 warstwy × 7 macierzy. Parametry 4-bit liczone wg prawdziwego kształtu
  (`quant_state.shape`), bo spakowany tensor zaniża liczbę o połowę.
- Pułapka: klasa opakowania LoRA w peft też nazywa się `Linear4bit` → liczyć przez `isinstance` z bitsandbytes.

### 5.4 Pętla treningowa – `src/train.py`
- `train_one_epoch`: autocast fp16 + `GradScaler`, przycinanie gradientów, pomiar czasu kroku
  z `torch.cuda.synchronize()`, licznik pominiętych kroków (inf/nan w gradientach).
- **Poprawka:** harmonogram przesuwa LR tylko przy **wykonanych** krokach. Przy pominiętych
  (kalibracja skali GradScaler na starcie, zwykle 3–6 kroków) LR stoi.
- **Test dymny** (`scripts/dymny_krok.py`: 16 przykładów × 5 rund): strata spada we wszystkich metodach
  (LoRA 0,75 → 0,05; QLoRA 0,79 → 0,01; full 0,74 → 0,14). Lokalnie: QLoRA ok. 3,6× wolniejsza od LoRA
  (rozpakowywanie wag 4-bit w każdym przejściu).
- **Cały przebieg `run_training`:** epoki → ewaluacja walidacji po każdej → checkpoint;
  na końcu ewaluacja (opcjonalnie test), zapis artefaktu i `result.json` + `predictions_<split>.json`.
- **Checkpoint** (`checkpoint.pt`): tylko parametry trenowane, optymalizator, harmonogram, scaler,
  stany generatorów losowych, historia i konfiguracja. Zapis atomowy (`.tmp` → `os.replace`).
  Wznowienie odmawia, gdy konfiguracja się różni.
- **Artefakt:** lora/qlora: sam adapter (35,2 MB); full: cały model fp16 (988 MB).
- **Pomiary:** szczytowe VRAM samego treningu (reset przed epoką, odczyt przed ewaluacją), czas kroku
  (bez 5 pierwszych kroków epoki 0), czas epoki, łączny czas, pominięte kroki, rozmiar artefaktu.
- **Test przerwania i wznowienia** (`scripts/dymny_przebieg.py`): przerwany po epoce 0 i wznowiony
  vs bez przerwy → identyczne predykcje dla wszystkich trzech metod. Drobne różnice wyników
  (`score_sum` do 0,05–0,10) występują już w epoce 0, czyli przed wznowieniem: to niedeterminizm GPU, nie błąd.

### 5.4c Poprawka: strata tylko na pozycjach etykiet – `label_loss`
- Problem: `model(**batch).loss` liczy logity (słownik 152 tys.) dla **każdej** pozycji, choć strata
  bierze tylko 2–4 pozycje etykiety na przykład. Logity zajmowały większość pamięci i zagłuszałyby
  różnicę LoRA vs QLoRA w pomiarze VRAM.
- Rozwiązanie (ten sam trik co w ewaluacji): dekoder → stany ukryte tylko na pozycjach przewidujących
  etykietę → `lm_head` → entropia krzyżowa w fp32. Jednakowe dla wszystkich metod.
- Wynik (`scripts/sprawdz_strate.py`): strata identyczna (różnica ≤ 1,2·10⁻⁷), gradienty identyczne
  (test). Pamięć jednego kroku LoRA (batch 16): **12,17 → 6,76 GB**. Test przerwania (batch 8):
  6,7 → 4,0 GB, krok ok. 2× szybszy.
- Zostające ok. 5,7 GB (LoRA, batch 16) to aktywacje 24 warstw potrzebne do liczenia gradientów,
  czyli prawdziwy koszt metody.

### 5.5 Konfiguracje – `configs/experiments.yaml`, `scripts/train.py`
- Jeden plik: `defaults` + 8 wpisów (`full`, `lora_r16_all`, `qlora_r16_all` i ablacja
  `lora_r{4,16,64}_{all,attn}`). Ziarno podawane w komendzie.
- Wartości domyślne: 3 epoki, batch 16, rozgrzewka 5%, LR **wstępne** (LoRA/QLoRA 2·10⁻⁴, full 2·10⁻⁵),
  ostateczne do ustalenia na walidacji w etapie 7.
- Pułapka PyYAML: `2e-4` to tekst, liczba to `2.0e-4` → skrypt sprawdza typ LR.
- `python -m scripts.train <nazwa> --seed N`: **każdy przebieg to osobny proces**, więc pomiar VRAM
  startuje z pustą kartą (w jednym procesie pamięć po poprzednim przebiegu zawyżała pomiar o ok. 0,4 GB).
- Ukończone przebiegi (`results/<nazwa>/result.json`) są pomijane, przerwane wznawiane z checkpointu.
  `--set` (np. LR w doborze) wymaga `--tag`, żeby nie nadpisać wyników głównych.
  `--checkpoint-root` → Google Drive w Colab.

### 5.6 Testy – `tests/test_train.py` (12 testów; łącznie 66 / 66)
Konfiguracja i YAML zgodne z deklaracją, kształt harmonogramu LR, deterministyczne batche, padding,
`label_loss` = strata biblioteki (wartość **i gradienty**), liczba parametrów LoRA, pełne przywrócenie
stanu z checkpointu (wagi, optymalizator, LR, scaler, RNG) i odmowa przy innej konfiguracji, zapis adaptera.

## Do zapamiętania na kolejne etapy (aktualizacja)
- **Rozgrzewka LR jest istotna:** pierwszy krok Adama przesuwa każdy parametr o ok. pełne LR.
  Bez rozgrzewki 1 krok przestawił model na „wszystko Sci/Tech”. Pełne FT po pierwszej epoce testu
  spadło do val acc 0,36 (poniżej zero-shot), potem 0,78 → w etapie 7 sprawdzić niższe LR
  lub dłuższą rozgrzewkę dla full.
- Pamięć: QLoRA oszczędza ok. 0,5 GB (różnica rozmiaru wag), bo przy małym modelu dominują aktywacje.
  To ważna obserwacja do raportu: zmierzyć na T4 i opisać, co składa się na VRAM.
- Czasy i pamięć z laptopa (RTX 4050, Windows) są tylko orientacyjne. Pomiary do raportu: T4 w Colab.
- Etap 6 (pilotaż Colab): sprawdzić wersje torch/transformers/peft/bitsandbytes w Colab i przypiąć
  je w `requirements.txt`. Checkpointy na Google Drive.
## Etap 6 – Pilotaż w Google Colab, Tesla T4 (11.12.2026)

Cel: sprawdzić kod na docelowej karcie, zmierzyć prawdziwe koszty metod, przetestować wznawianie
z Google Drive i oszacować czas GPU etapu 7.

### 6.1–6.3 Środowisko Colab
- Tesla T4, 15 360 MiB, sterownik 580.82, CUDA 13.0, Python 3.13.18.
- Preinstalowane: torch **2.14.1+cu130 (identyczny jak lokalnie)**, peft 0.22.0, accelerate 1.16.0.
  Doinstalowane do wersji lokalnych: transformers 5.24.1 → **5.27.0**, datasets 5.0.1 → **5.2.0**,
  bitsandbytes (brak) → **0.50.2**. numpy zostaje 2.4.6 (podział danych to plik JSON z sumami SHA-256,
  a `default_rng` daje te same liczby w numpy 2.x).
- `bf16: True` na T4 to tylko emulacja (brak sprzętowego bf16), więc zostajemy przy fp16.
- Niegroźne komunikaty: konflikt `cudf`/`pyarrow` (nie używamy cudf), ostrzeżenie peft o starym torchao.
- **Komórka startowa** (każda nowa sesja): `pip install` przypiętych wersji → `drive.mount` →
  `git clone` → `%cd /content/repo/projekt`. W świeżej maszynie restart sesji nie jest potrzebny.
- Trwałość: `/content` znika po rozłączeniu. Checkpointy i wyniki → `MyDrive/llm_projekt/`.

### 6.4 Testy na T4
65 passed, 1 skipped (test odtwarzania podziału od zera wymaga tej samej wersji numpy, a plik JSON jest
źródłem prawdy). Dane bit w bit takie same jak lokalnie (sumy SHA-256).
Jeden test gradientów był zbyt surowy (porównanie element po elemencie: 17 z 4,36 mln elementów różniło się
o 3,5·10⁻⁶, bo cuBLAS dobiera algorytm do kształtu macierzy i typu GPU) → zamieniony na **względny błąd
całego gradientu < 10⁻⁴** (szum zaokrągleń ~10⁻⁶, prawdziwy błąd ~1).

### 6.5 Pilotaż: 800 przykładów, 1 epoka (50 kroków), batch 16
| | krok | szczytowy VRAM | ewaluacja | artefakt | val acc po 50 krokach |
|---|---|---|---|---|---|
| full (z checkpointingiem) | 0,707 s | 5,56 GB | 36 ms/przykład | 988 MB | 0,910 |
| lora | 0,501 s | 8,86 GB | 48 ms/przykład | 35 MB | 0,900 |
| qlora | 0,443 s | 8,11 GB | 47 ms/przykład | 35 MB | 0,900 |

**Odkrycie: LoRA zużywała więcej pamięci niż pełne FT.** Przyczyna: checkpointing (wg deklaracji) ma tylko
full, a przy małym modelu i batchu 16 pamięć to głównie **aktywacje** (ok. 7 GB), nie wagi.
→ Dodane pole `gradient_checkpointing` (domyślnie jak w deklaracji) i **dodatkowy pomiar pamięci**:

| metoda | bez checkpointingu | z checkpointingiem | koszt czasu checkpointingu |
|---|---|---|---|
| full | 11,44 GB (krok 0,592 s) | 5,55 GB (0,710 s) | +20% |
| lora | 8,72 GB (0,482 s) | 1,83 GB (0,714 s) | +48% |
| qlora | 8,05 GB (0,468 s) | **1,14 GB** (0,659 s) | +41% |

- Przy równych warunkach (z checkpointingiem): LoRA −67% wobec full, QLoRA −38% wobec LoRA i −79% wobec full.
  Bez checkpointingu różnice giną w aktywacjach (LoRA −24%, QLoRA −8%).
- QLoRA oszczędza stałe ok. 0,7 GB = różnica rozmiaru wag modelu bazowego (fp16 vs 4-bit).
- Checkpointing nie zmienia obliczeń: identyczna strata z nim i bez (np. LoRA 0,2702 w obu).
- Pełne FT bez checkpointingu mieści się na T4 (11,4 GB), zostajemy jednak przy deklaracji.
- QLoRA minimalnie szybsza od LoRA także przy odwróconej kolejności (nie jest to efekt rozgrzewania karty).
  Hipoteza: T4 ma wolną pamięć (320 GB/s), krótkie batche → mnożenia czekają na wczytanie wag, a wagi 4-bit
  to 4× mniej danych. Do potwierdzenia na 3 ziarnach.
- Ostrzeżenie OOM w QLoRA mimo 8 GB zajętych z 15: **fragmentacja** (batche różnej długości) →
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (w `scripts/train.py`) i zapis pamięci zarezerwowanej
  (`peak_vram_reserved_gb`). Potem zarezerwowana tylko o 0,1–0,6 GB większa od zajętej, bez ostrzeżeń.

### 6.6 Twarde przerwanie i wznowienie
- W Colab trzy próby ręcznego „Odłącz i usuń środowisko” trafiły już po końcu treningu (podgląd w przeglądarce
  bardzo się opóźnia). Potwierdziły jednak, że pliki na Drive przetrwały usunięcie maszyny, komórka startowa
  stawia środowisko od zera, a ukończone przebiegi są pomijane.
- Test automatyczny (lokalnie): trening w tle → checkpoint epoki 0 → **zabicie procesu w kroku 87/200 epoki 1**
  → na dysku tylko `checkpoint.pt` → ta sama komenda: `Wznawiam: ukończone epoki 0..0, start od epoki 1` →
  dokończenie, historia obu epok w `result.json`. Tracimy tylko niedokończoną epokę.

### 6.7 Szacunek czasu GPU (T4)
- Pełny przebieg (3 × 250 kroków + ewaluacje walidacji + test): full ok. 13,5 min, lora ok. 11,5 min,
  qlora ok. 11 min.
- Dobór LR (LoRA 3 wartości, full 3 wartości, tylko walidacja): ok. 1,1 h.
- B1–B3 (12–14 przebiegów z testem): ok. 2,3–2,7 h. **Razem etap 7: ok. 3,5–4 h GPU** (2–3 sesje Colab).

### 6.8 Poprawki przed etapem 7
- Walidacja końcowa = wynik po ostatniej epoce (bez powtórnej, identycznej ewaluacji: ok. 1 min na przebieg).
- `checkpoint.pt` usuwany po zapisaniu `result.json` (służy tylko do wznawiania; full: 3 GB na przebieg,
  a 4 przebiegi full przekroczyłyby 15 GB darmowego Drive).
- Test całego `run_training` od początku do końca. **Łącznie 69 / 69 testów.**
- `requirements.txt`: wersje przypięte (transformers 5.27.0, peft 0.22.0, bitsandbytes 0.50.2,
  accelerate 1.16.0, datasets 5.2.0, pytest 9.2.0); usunięty nieużywany scikit-learn.

## Do zapamiętania na kolejne etapy (aktualizacja)
- **Do raportu:** VRAM rozłożyć na wagi / gradienty / optymalizator / aktywacje. Podać oba warianty
  (z checkpointingiem i bez), bo główny wniosek o oszczędności zależy od kontroli aktywacji.
- Etap 7: najpierw dobór LR (LoRA, full osobno), wybrany LR LoRA stosujemy też do QLoRA i ablacji
  (QLoRA różni się od LoRA wyłącznie kwantyzacją). Test tylko w finalnych przebiegach (`--eval-test`).

---

## Etap 7 – Eksperymenty w Google Colab, Tesla T4 (12.12.2026)

Notatnik: `etap7_eksperymenty.ipynb` (Colab). Wyniki: Drive `llm_projekt/results/`, artefakty: `llm_projekt/checkpoints/`.

### 7.3 Dobór LR (tylko walidacja, ziarno 0, 3 epoki, pełne 4000 / 1000 przykładów)
Komenda: `python -m scripts.train <nazwa> --seed 0 --tag lr<LR> --set learning_rate=<LR>` (bez `--eval-test`).

| przebieg | LR | val F1 po epokach 0 → 1 → 2 | final acc | final F1 | trening |
|---|---|---|---|---|---|
| full | 1.0e-5 | 0.9017 → 0.8975 → 0.9041 | 0.9040 | 0.9041 | 526 s |
| full | **2.0e-5** | 0.8784 → 0.9005 → 0.9044 | 0.9040 | **0.9044** | 538 s |
| full | 5.0e-5 | 0.8748 → 0.8741 → 0.8866 | 0.8860 | 0.8866 | 542 s |
| LoRA r16 all | **1.0e-4** | 0.9032 → 0.9005 → 0.9132 | 0.9130 | **0.9132** | 339 s |
| LoRA r16 all | 2.0e-4 | 0.9078 → 0.8965 → 0.9001 | 0.9000 | 0.9001 | 346 s |
| LoRA r16 all | 5.0e-4 | 0.8881 → 0.8962 → 0.9029 | 0.9030 | 0.9029 | 347 s |

VRAM (alok./zarezerw.): full 5.55/6.17 GB (z checkpointingiem), LoRA 8.72/8.88 GB (bez).

**Wybór (reguła: val macro-F1 po ostatniej epoce):** full **2.0e-5**, rodzina LoRA (LoRA, QLoRA, ablacja) **1.0e-4**
→ wpisane do `configs/experiments.yaml`.

**Obserwacje do raportu:**
- Strata treningowa spada do ~0.01–0.03, a val F1 stoi na ~0.90 od 1. epoki → szybkie dopasowanie do treningu.
- Za wysoki LR wyraźnie szkodzi (full 5e-5: −1.8 pp). Pozostałe różnice ~1 pp są na granicy szumu
  (1000 przykładów walidacyjnych, 1 ziarno: SE ≈ 0.9 pp); full 1e-5 vs 2e-5 to praktycznie remis.
- Ograniczenie: dla LoRA najlepszy LR leży na brzegu siatki (1e-4), mniejszych wartości nie sprawdzano.
- Po resecie środowiska Colab zmienne znikają (`NameError: DRIVE_DIR`) – zawsze najpierw komórka startowa;
  wyniki na Drive są bezpieczne.
