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