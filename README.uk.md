# lilnormalizer-uk

🌐 [English](README.md) · **Українська**

**Чисто нейромережевий нормалізатор українського тексту перед TTS** — `12.69M` параметрів, навчений з нуля, **без жодного препроцесингу чи правил/регулярок**, **без `<unk>`-токенів**, із **0.00% хибних спрацювань на чистих текстах**, швидкістю **~44 мс/речення на 1 CPU-потоці** (ONNX) і можливістю працювати **100% локально у браузері** через WebAssembly SIMD.

- **Живі браузерні демо (100% WASM):** [HF Space (`skypro1111/lilnormalizer`)](https://huggingface.co/spaces/skypro1111/lilnormalizer?lang=uk) · [normalize.skravchenko.dev](https://normalize.skravchenko.dev/)
- **Ваги моделі (PyTorch + KV-cached ONNX + Stage-1 енкодер):** [huggingface.co/skypro1111/lilnormalizer-uk](https://huggingface.co/skypro1111/lilnormalizer-uk) (`Apache-2.0`)
- **Датасет (спліти без ліків, морфотаблиці, синтетичні пакети):** [huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset](https://huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset) (`CC-BY-4.0`)
- **Ліцензія коду:** `MIT`

---

## Навіщо створена ця модель

Традиційні нормалізатори тексту перед TTS зазвичай впадають в одну з двох крайнощів:
1. **Правила / регулярні вирази / FST:** ламаються на контекстно-залежній українській морфології (відмінки, рід, істотність, порядкові vs кількісні числівники, збірні числівники *двоє студентів* vs *два студенти*), багатозначних скороченнях (*м.* = *місто* / *метрів* / *мільярдів*) та небачених англійських словах і URL.
2. **End-to-end seq2seq LLM (наприклад, 270M+ параметрів):** повільні на CPU/edge, важкі для браузера й схильні тихо галюцинувати або змінювати звичайні українські слова поза межами нестандартних фрагментів.

`lilnormalizer-uk` вирішує обидві проблеми через **3-компонентну спанову нейромережеву архітектуру**:
- **Звичайні українські слова ніколи не проходять через генеративний декодер.** Part 1 знаходить лише нестандартні спани (BIOES+CRF); Part 3 вербалізує кожен знайдений спан окремо, після чого результат детерміновано підставляється у вихідний рядок справа наліво.
- **Нуль препроцесингу.** Сирий UTF-8 текст подається напряму в модель (посимвольний словник + 256 UTF-8 byte-fallback токенів = нуль `<unk>`).
- **У 21× менша за Gemma-3 270M і випереджає її на зовнішніх бенчмарках із нульовим перетином** (`+1.5%` на доменному бенчмарку, `+10.3%` на транслітерації небаченої англійської, `+27.5%` на реальних репортах користувачів).

---

## Швидкий старт

### Встановлення

```bash
# Легкий CPU-інференс через ONNX Runtime (БЕЗ PyTorch)
pip install "git+https://github.com/skypro1111/lilnormalizer-uk.git#egg=lilnormalizer-uk[onnx]"

# Інференс на PyTorch (CPU / CUDA / MPS, підтримує beam search)
pip install "git+https://github.com/skypro1111/lilnormalizer-uk.git#egg=lilnormalizer-uk[pytorch]"

# Повне середовище для розробки та навчання
git clone https://github.com/skypro1111/lilnormalizer-uk.git
cd lilnormalizer-uk
pip install -e ".[train,export,dev]"
```

### Чистий ONNX-інференс (рекомендовано для CPU та продакшену)

```python
from lilnormalizer import OnnxNormalizer

norm = OnnxNormalizer.from_pretrained("skypro1111/lilnormalizer-uk", threads=1)

text = "Замовлення №2103-А на суму $150,50 доставлять 12.05.2026 о 14:30 (напруга 220 В / 50 Гц)."
print(norm.normalize(text))
# -> Замовлення номер дві тисячі сто три а на суму сто п'ятдесят доларів п'ятдесят центів
#    доставлять дванадцятого травня дві тисячі двадцять шостого року о чотирнадцятій тридцять
#    (напруга двісті двадцять вольт / п'ятдесят герців).

# Поспановий аналіз (семіотичний клас + передбачена українська морфологія)
res = norm.analyze("Опитування охопило 5 мешканців і 3 бригади.")
for sp in res["spans"]:
    print(sp["raw"], "->", sp["norm"], "|", sp["semiotic_class"], sp["case"], sp["gender"], sp["number"], sp["animacy"])
```

### Інференс на PyTorch

```python
from lilnormalizer import Normalizer

norm = Normalizer.from_pretrained("skypro1111/lilnormalizer-uk", device="cpu")
print(norm.normalize("Двигун 2.0 TDI витрачає 5,4 л/100 км."))
print(norm.normalize_batch(["Тест 1/250 с.", "PyTorch + HuggingFace"], beam_size=1))
```

### CLI (`lilnorm`)

```bash
# Нормалізація одного речення (автоматично обирає ONNX, якщо встановлений, інакше PyTorch)
lilnorm "Купили 2 1/4 кг борошна за 185,50 грн."

# JSON-аналіз кожного знайденого спану
lilnorm --analyze "Гол забили на 90+3-й хв матчу."

# Потокова обробка зі stdin
cat sentences.txt | lilnorm --backend onnx --threads 4 > normalized.txt
```

### Браузерне WASM-демо (`web/`)

Спробуй онлайн на **[HF Space](https://huggingface.co/spaces/skypro1111/lilnormalizer?lang=uk)** або **[normalize.skravchenko.dev](https://normalize.skravchenko.dev/)**, або розгорни статичний фронтенд локально за інструкцією в [web/README.md](web/README.md).

---

## Архітектура (`12,693,734` параметрів)

```mermaid
flowchart TD
    IN["Сирий UTF-8 текст (нуль препроцесингу)"] --> WIN["Ковзні вікна (макс. 320 символів, перекриття 64)"]
    WIN --> VOC["Символьний словник + UTF-8 byte-fallback (564 токени, 0 UNK)"]
    VOC --> P1["Part 1: Depthwise Conv Stem (k=3,5,7) + 6L RoPE Transformer (d=256, 8h, ff=1024) — 5.42M"]
    P1 --> CRF["BIOES Linear-Chain CRF (Viterbi) -> неперетинні спани"]
    P1 --> CLS["Span Attention Pooler + класифікатор 28 семіотичних класів"]
    P1 --> P2["Part 2: Планувальник морфології та режиму читання (d=384) — 0.74M<br/>case(8), gender(5), number(3), animacy(3), reading_mode(14)"]
    CLS --> COND["2-токенний префікс кондиціонування (м'які розподіли + z_morph)"]
    P2 --> COND
    P1 --> MEM["Спан + ±48 символів контексту з відносними позиційними ембедингами"]
    COND --> P3["Part 3: 6L RoPE каузальний символьний декодер + Cross-Attention + KV-кеш — 6.53M"]
    MEM --> P3
    P3 --> SPLICE["Детермінована підстановка (splice) справа наліво в оригінал"]
```

### Деталі компонентів

| Компонент | Параметри | Призначення |
|---|---:|---|
| **Словник (`Vocab`)** | — | `564` токени: `4` спеціальні (`<pad>`, `<bos>`, `<eos>`, `<mask>`) + `256` байтів UTF-8 + `304` часті символи. Будь-який небачений Unicode-символ або емодзі кодується без втрат у байти UTF-8 (`0` `<unk>`). |
| **Part 1 — Детектор та енкодер** | `5,421,637` (5.42M) | Багатомасштабний depthwise conv stem (`k=3, 5, 7`) + 6 двонаправлених шарів Transformer (`d=256`, `8` голів, `ff=1024`, RoPE) + 5-становий BIOES CRF + span pooler + класифікатор на 28 семіотичних класів. |
| **Part 2 — Планувальник морфології** | `740,257` (0.74M) | На основі представлення спану та його меж передбачає 5 м'яких розподілів (`case`, `gender`, `number`, `animacy`, `reading_mode`) + латентний вектор `z_morph`. Навчається через **marginal NLL** по всіх допустимих морфологічних альтернативах (`morph_alts`), щоб неоднозначні випадки не штрафувались за коректні синонімічні розбори. |
| **Part 3 — Вербалізатор спанів** | `6,531,840` (6.53M) | 6-шаровий каузальний RoPE Transformer-декодер із cross-attention по спану та `±48` символам навколишнього контексту Part 1 (позначених ембедингами `in_span`, `rel_start`, `rel_end`, `ctx_dist`), з 2-токенним префіксом від Part 1 + Part 2, tied output head та KV-кешем. |
| **Модулі лише для тренування** | `0` на інференсі | (1) Проєктор контекстної дистиляції з `xlm-roberta-large` (Stage 1); (2) Допоміжна голова `WordMorphHead` для граматичних ознак кожного кириличного слова на Part 1 (Stages 2–3). Обидва відкидаються при збереженні `best.pt`. |

**М'яке кондиціонування + відпал teacher forcing:** під час навчання Part 3 отримує суміш золотих і передбачених розподілів Part 1/Part 2, де частка вчителя лінійно спадає до `0%` ще до завершення тренування. На інференсі модель працює виключно на власних передбаченнях без train/test розриву.

**Єдиний ONNX без дублювання ваг:** `scripts/export_onnx.py` експортує 3 FP32 графи opset-17 (`encoder.onnx` 20.75 МБ, `spans.onnx` 7.76 МБ, `decoder_step.onnx` 23.63 МБ = **52.15 МБ разом**). Замість окремих графів prefill і decode, один `decoder_step.onnx` обслуговує `pos=0` (префікс 0), `pos=1` (префікс 1), `pos=2` (`<bos>`) і `pos>=3` (авторегресивна генерація) через прапорці `use_prefix` та `past_valid` — точність збігається з PyTorch до `max_diff <= 4.6e-5` і **29/29 точних збігів рядків**.

---

## Повний шлях навчання (`v1` → `v10`)

Модель не з'явилася за один запуск. Кожна ітерація діагностувала конкретний клас помилок на небачених бенчмарках і реальних реченнях та вирішувала його системно на рівні даних, функції втрат або архітектури:

| Версія | Архітектура (Enc+Dec) | Рядків train | Ініціалізація / Претрейн | Ключові зміни та мотивація | Val EM (Усі) | Val Не-heldout EN | Val Heldout EN | Val Span F1 | Clean FPR |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **`v1`** | 6+4 (10.3M) | ~210k | З нуля | Перший end-to-end 3-компонентний прототип (Part 1 BIOES+CRF + Part 2 morph + Part 3 char decoder) на базовому українському корпусі + витяг спанів + LLM-розмітка + чисті й складні негативи. Підтвердив `0.00%` clean FPR і `>99%` span F1. | ~78.5% | ~94.0% | ~60.0% | ~99.4% | 0.00% |
| **`v2_ft`** | 6+4 (10.3M) | ~246k | Fine-tune з `v1` | Додано `synthetic_v2` (+36k рядків) під реальні кейси: великі 4–13-значні числа, змішаний укр.+англ. техносленг, URL/ніки, соцмережі, нестандартні `N°`/`№`, складені одиниці. Додано посимвольне розширення словника (`init_weights.py`). | ~80.8% | ~95.3% | ~62.5% | ~99.5% | 0.00% |
| **`v3_ft`** | 6+4 (10.3M) | ~263k | Fine-tune з `v2_ft` | Додано `synthetic_v3` (+17k мультидоменних прикладів: розумний дім, новини, медицина, авіація) + **два train-time-only механізми** (нуль вартості на інференсі): (1) онлайн-аугментація (`augment.py`: неузгодження іменників з `pymorphy3`/ВЕСУМ + типографіка/валюти/апострофи/дужки); (2) `WordMorphHead` для UPOS/відмінка/роду/числа кожного кириличного слова на Part 1. | ~81.6% | ~95.9% | ~64.0% | ~99.6% | 0.00% |
| **`v4`** | **6+6 (12.69M)** | ~270k | З нуля | Збільшено декодер Part 3 з 4 до 6 шарів (`+2.4M` параметрів) після аналізу помилок на складних вкладених одиницях/датах/дробах. Додано `synthetic_v4` (кубічні метри `м³`/`м3`/`м^3`, складні дроби, крайові одиниці). | ~82.1% | ~96.2% | ~64.8% | ~99.6% | 0.00% |
| **`v5`** | 6+6 (12.69M) | ~280k | **Stage-1 дистиляція з `xlm-roberta-large`** | **Прорив в українській граматиці та узгодженні відмінків.** Дистиляція контекстних ознак із замороженої `FacebookAI/xlm-roberta-large` (середнє 4 останніх шарів) у Part 1 на нерозміченій українській Вікіпедії + UberText (30k кроків, masked feature distillation + char-span MLM, суворе виключення eval). Додано `synthetic_v5` (контрастивні GEN/ACC, складні прикметники, прийменники діапазонів, IT/мережі, укр. скорочення). Модель обігнала Gemma-3 270M на зовнішніх бенчмарках (`testset_domains_v2`: **93.6%** проти 91.8%, `evalslice_feedback2`: **92.6%** проти 63.4%). | 82.73% | 96.51% | 66.43% | 99.69% | 0.00% |
| **`v6`** | 6+6 (12.69M) | 328,428 | Stage-1 енкодер `v5` | Масштабне розширення англійського G2P та IT-лексикону (`synthetic_v6`: +27,800 рядків = 23k Bucket A загальної англійської через 54 шарди Claude Haiku + CMUdict ARPAbet пофонемний DP-вирівнювач + 2 рев'ю Claude Opus, плюс 4.8k Bucket B IT-брендів/акронімів/крайових фіксів після 5 раундів незалежного Opus QA). Тренування з нуля 70k кроків (`21.9` епохи) сильно покращило небачену англійську, але трохи недонавчило базову українську морфологію та виявило 2 тонкі баги розмітки у `v6_edge_fixes` (збірні числівники на `ANIM NOM`, тег `RANGE` на відніманні). | 82.58% | 96.42% | 66.91% | 99.68% | 0.00% |
| **`v6_ft`** | **6+6 (12.69M)** | **328,428** | **Fine-tune з `v5/best.pt`** | **Найкраще з обох світів.** Хірургічно виправлено обидва баги у `v6_edge_fixes` (додано контраст `ANIM NOM` + змінено віднімання на `MATH/SYMBOL_VERBAL`), після чого проведено fine-tune зі стабільного `v5/best.pt` на 30,000 кроків (`BATCH=96`, `LR=2e-4`, `WARMUP=500`, `tf 0.10→0.0` на 40%, `WORD_MORPH_WEIGHT=0.10`). Зберегло залізну українську морфологію `v5` і повністю засвоїло фонетичний та IT-лексикон `v6` — **абсолютні рекорди** на `val` EM (`83.11%`), `heldout_english` (`67.14%`), `non_heldout_english` (`96.78%`), `span_f1` (`99.71%`) та зовнішній небаченій англійській (`86.7%`). | **83.11%** | **96.78%** | **67.14%** | **99.71%** | **0.00%** |
| **`v7`** | **6+6 (12.69M)** | **328,428** | **Fine-tune з `v6_ft/best.pt`** | Виправлено два реальні класи помилок із релізу `ha-holos-tts` v2.4.0: прибрано однину `NOM/ACC` із `disagree_v3.json` і видалено 1,407 конфліктних рядків із `train.jsonl` (збережено всі множинні неузгодження), додано `synthetic_v7` (+9,187 рядків, 4 раунди Opus QA, 0 P0/P1: 4,489 порядкових без закінчення + контрасти та 4,698 довгих англ. речень 6–18 слів / 39–114 симв.). Fine-tune 25k кроків (`BATCH=96`, `LR=2e-4`, `tf 0.10→0.0`). | **82.60%** *(test **83.41%**)* | **96.64%** | **66.20%** *(test **66.15%**)* | **99.65%** *(test **99.70%**)* | **0.00%** |
| **`v10` (Фінал)** | **6+6 (12.69M)** | **328,428** | **Fine-tune з `v7/best.pt`** | Виправлено омонімію одиниць виміру у `build_v3_tables.py` (39 чоловічих одиниць із нульовим `GEN PL` позначено як MASC + GEN + PL, заблоковано хибні жіночі `вата`/`біта`/`вольта` та `градусу`) + додано `synthetic_v8` (+4,799 рядків, 5 раундів Opus QA, 0 P0/P1: zero-ending одиниці, чоловічі `ват`/`ватт`, межі речень `<слово>. <число>`, `градуса`, квантифікатори + `...1`, істоти ACC `2/3/4` та pluralia tantum `2`). Fine-tune 20k кроків (`BATCH=96`, `LR=2e-4`, `tf 0.10→0.0`). | **83.26%** *(test **83.40%**)* | **96.79%** | **67.44%** *(test **65.69%**)* | **99.67%** *(test **99.71%**)* | **0.00%** |

---

## Бенчмарки

### 1. Внутрішні спліти без ліків (`val` = 10,646 рядків, `test` = 10,664 рядки, greedy `beam=1`)

Усі спліти `val` і `test` **згруповані за шаблонами** та мають **жорсткий held-out список англійських слів** (жодне слово з `heldout_english` ніколи не трапляється в `train.jsonl` або в корпусі Stage-1 дистиляції).

| Метрика | `val` (`n=10,646`) | `test` (`n=10,664`) |
|---|---:|---:|
| **Точний збіг речення (Усі)** | **83.26%** | **83.40%** |
| **Точний збіг — Не-heldout англійська** | **96.79%** | **96.69%** |
| **Точний збіг — Held-out небачена англійська** | **67.44%** | **65.69%** |
| **Точний збіг — 4–13-значні числа** | **94.98%** | **95.46%** |
| **Точний збіг — Багатоспанові речення** | **86.38%** | **84.89%** |
| **Великі числа (точність до цифри)** | **98.60%** | **99.45%** |
| **F1 меж спанів (Precision / Recall)** | **99.67%** (`99.66%` / `99.68%`) | **99.71%** (`99.70%` / `99.72%`) |
| **Хибні спрацювання на чистих текстах (`spans=[]`)** | **0.00%** (`0 / 1,000`) | **0.00%** (`0 / 965`) |
| **Хибні спрацювання на складних негативах** | **0.20%** (`2 / 994`) | **0.10%** (`1 / 1,010`) |
| **Part 2 Gold: Семіотичний клас / Відмінок@inflected** | `94.56%` / `84.51%` | `94.56%` / `85.71%` |
| **Part 2 Gold: Нормалізація на золотих межах** | **95.82%** | **94.66%** |

### 2. Зовнішній бенчмарк із нульовим перетином проти Gemma-3 270M (`overlap = 0`, `clean = 100.0%` на всіх 7 наборах)

Порівняння з [`skypro1111/gemma-3-270m-uk-verbalizer`](https://huggingface.co/skypro1111/gemma-3-270m-uk-verbalizer) (~270M параметрів, **у 21× більша**):

| Зовнішній набір | Рядків | Gemma-3 270M (Толерант. / Суворий) | `lilnormalizer-uk` `v5` (12.7M) | `lilnormalizer-uk` `v10` (12.7M) | Різниця до Gemma-3 |
|---|---:|---:|---:|---:|---:|
| `testset_domains_v2` (мультидоменний) | 2,564 | 91.8% / 90.5% | **93.6%** / **92.2%** | **93.1%** / **91.9%** | **+1.3% / +1.4%** |
| `evalslice_translit_v2` (трансліт EN) | 380 | 76.3% / 75.8% | 85.3% / 85.3% | **90.3% / 90.3%** | **+12.4% / +12.9%** |
| ↳ *Піднабір небачених англ. слів* | 180 | — | 82.8% | **86.7%** (`156/180`) | **Рекорд** |
| `evalslice_v4` (фінанси/абревіатури) | 33 | 87.9% / 78.8% | **93.9%** / **93.9%** | **90.9% / 90.9%** | **+3.0% / +12.1%** |
| `evalslice_feedback2` (реальні репорти) | 175 | 63.4% (v56) | **92.6%** | **93.1% / 92.0%** | **+29.7%** |
| `evalslice_feedback` | 22 | — | — | **77.3% / 72.7%** | — |
| `evalslice_agree2` (узгодження)* | 63 | 100.0% | 98.4% | 90.5% | *5 із 6 розбіжностей — нормативні збірні (`двоє/троє студентів`)* |
| `testset_big_v15` | 557 | 98.0% / 90.3% | 94.8% / 88.3% | 90.7% / 84.2% | -7.3% / -6.1% |

### 3. Швидкість і розмір

| Середовище | Розмір | Залізо | Середній час |
|---|---|---|---|
| **ONNX Runtime (FP32, KV-кеш)** | **52.15 МБ** (3 графи) | Apple Silicon CPU (1 потік) | **44.1 мс / речення** (батарея з 29 різних речень) |
| **Браузер WASM SIMD (`ort-web 1.20.1`)** | **52.15 МБ** | Chromium (4 потоки, COOP/COEP) | **~50–260 мс** (180-символьне речення з 7 спанами = 261 мс) |
| **PyTorch (`best.pt`)** | **48.5 МБ** | NVIDIA 24 ГБ GPU (`bf16`) | ~3–5 мс / речення (у батчі) |

---

## Повне відтворення та довідник для AI-агентів

Цей розділ містить точні детерміновані команди, щоб і інженери, і автономні AI-агенти могли відтворити кожен артефакт з нуля.

### Крок 0: Середовище та датасет

```bash
git clone https://github.com/skypro1111/lilnormalizer-uk.git
cd lilnormalizer-uk
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,export,dev]"

# Завантажити спліти + морфотаблиці з Hugging Face і перевірити SHA-256
python3 scripts/download_data.py
```

Перевірені SHA-256 префікси (16 hex-символів), які автоматично валідує `scripts/train_gpu.sh`:
- `data/normalizer/train.jsonl` — `5747586af05fa735` (`328,428` рядків)
- `data/normalizer/val.jsonl` — `1b8e477f67b0f4a6` (`10,646` рядків)
- `data/normalizer/test.jsonl` — `e7863a963ff01d9a` (`10,664` рядків)
- `data/normalizer/gold_spans.jsonl` — `bc787055e738750c` (`2,022` перевірені спани)
- `data/normalizer/heldout_words.json` — `68203b95357ab3f2`
- `data/normalizer/disagree_v3.json` — `b8452c538a8378ff`
- `data/normalizer/word_morph_v3.json` — `a38c42cf99e07986`

### Крок 1: Stage-1 дистиляція енкодера Part 1 (опціонально — готові ваги опубліковані)

Можна взяти готовий Stage-1 енкодер (`pretrain/encoder_xlmr_distill.pt` з [`skypro1111/lilnormalizer-uk`](https://huggingface.co/skypro1111/lilnormalizer-uk)) або повторити дистиляцію з `FacebookAI/xlm-roberta-large` на будь-якому чистому українському корпусі (`.txt`, `.jsonl`, `.jsonl.zst`):

```bash
python3 scripts/pretrain_encoder.py \
    --vocab-file data/normalizer/train.jsonl \
    --train-file data/normalizer/train.jsonl \
    --corpus data/unlabeled_uk.jsonl.zst \
    --exclude-eval data/normalizer/val.jsonl data/normalizer/test.jsonl \
    --heldout data/normalizer/heldout_words.json \
    --teacher FacebookAI/xlm-roberta-large \
    --out runs/enc_distill --device cuda --bf16 --steps 30000 --batch-size 128
```

### Крок 2: Спільне навчання 3 частин (архітектура 6+6, 24 ГБ GPU)

```bash
GPU=0 STEPS=80000 BATCH=96 LR=6e-4 WARMUP=2000 \
ENC_LAYERS=6 DEC_LAYERS=6 AUGMENT=1 AUG_P_NOUN=0.25 WORD_MORPH_WEIGHT=0.15 \
INIT_ENCODER=runs/enc_distill/encoder.pt \
scripts/train_gpu.sh v6_scratch
```

### Крок 3: Fine-tuning на розширених даних (рецепт `v6_ft`)

```bash
GPU=0 STEPS=30000 BATCH=96 LR=2e-4 WARMUP=500 \
AUGMENT=1 AUG_P_NOUN=0.25 WORD_MORPH_WEIGHT=0.10 \
INIT_WEIGHTS=runs/v5/best.pt \
scripts/train_gpu.sh v6_ft --tf-start 0.10 --tf-end-frac 0.40
```

> **Примітки щодо VRAM (для AI-агентів):**
> - На 24 ГБ GPU (RTX 3090 / 4090) у `bf16` з шарами `6+6`: `BATCH=96` споживає ~14–16 ГБ VRAM і проходить 30k кроків за ~70 хв (~7.1 step/s); `BATCH=112` також поміщається без OOM.
> - `train.py` зберігає `last.pt` (з оптимізатором і `word_morph_head` для `--resume`) та `best.pt` (лише інференс-ваги без допоміжних голів).

### Крок 4: Оцінка, ONNX-експорт і unit-тести

```bash
# Оцінка на val/test
python3 scripts/eval.py --ckpt runs/v6_ft/best.pt --split val test --device cuda --beam 1

# Експорт 3 KV-cached ONNX-графів + перевірка паритету 29/29 із PyTorch
python3 scripts/export_onnx.py --ckpt runs/v6_ft/best.pt --out-dir exported_onnx --version v6_ft

# Unit-тести
pytest tests/
```

### Ключові інваріанти (не порушувати)

1. **Інваріант splice:** для кожного рядка датасету застосування `splice(row["original"], [(s["start"], s["end"], s["norm"]) for s in row["spans"]])` МУСИТЬ посимвольно дорівнювати `row["verbalized"]` (перевіряє `augment.check_row(row)`).
2. **Нуль зайвих параметрів у `best.pt`:** `best.pt` НІКОЛИ не містить ключів `word_morph_head` або проєктора дистиляції Stage-1.
3. **Гігієна сплітів:** `val.jsonl`, `test.jsonl` і `heldout_words.json` заморожені. Онлайн-аугментація спрацьовує виключно коли `row["split"] == "train"`.
4. **Тензорний контракт `decoder_step.onnx`:**
   - Входи: `tok_id (N,) int64`, `prefix_vec (N, 256) f32`, `use_prefix (1,) bool`, `pos (1,) int64`, `past_k (6, N, 8, P, 32) f32`, `past_v (6, N, 8, P, 32) f32`, `past_valid (P,) bool`, `cross_k (6, N, 8, W, 32) f32`, `cross_v (6, N, 8, W, 32) f32`, `mem_mask (N, W) bool`.
   - На `pos=0` передати фіктивні нулі `P=1` із `past_valid=[False]`, `use_prefix=[True]`, `prefix_vec=prefix[:, 0, :]`.
   - На `pos=1` передати `k0, v0`, `past_valid=[True]`, `use_prefix=[True]`, `prefix_vec=prefix[:, 1, :]`.
   - На `pos=2` передати `tok_id=[BOS]*N`, `use_prefix=[False]` і конкатеновані `k0..k1`.
   - На `pos>=3` авторегресивно подавати передбачені токени до `EOS` (`id=2`).

---

## Подяки та використані ресурси

Проєкт побудований на основі відкритих інструментів, моделей і лінгвістичних корпусів:

- **Учитель дистиляції:** [`FacebookAI/xlm-roberta-large`](https://huggingface.co/FacebookAI/xlm-roberta-large) — заморожений учитель для Stage-1 контекстної дистиляції ознак у Part 1.
- **Базові українські корпуси та бейзлайн:**
  - [`skypro1111/uk-text-normalization`](https://huggingface.co/datasets/skypro1111/uk-text-normalization)
  - [`skypro1111/ubertext-2-news-verbalized`](https://huggingface.co/datasets/skypro1111/ubertext-2-news-verbalized)
  - [`skypro1111/gemma-3-270m-uk-verbalizer`](https://huggingface.co/skypro1111/gemma-3-270m-uk-verbalizer) (270M бейзлайн-бенчмарк)
- **Українська морфологія (лише під час тренування):** [`pymorphy3`](https://github.com/no-plagiarism/pymorphy3) + `pymorphy3-dicts-uk` на базі **ВЕСУМ** ([`brown-uk/dict_uk`](https://github.com/brown-uk/dict_uk)) — генерація таблиць `disagree_v3.json` і `word_morph_v3.json` (на інференсі не потрібні).
- **Англійський фонетичний словник:** **CMU Pronouncing Dictionary** ([`cmusphinx/cmudict`](https://github.com/cmusphinx/cmudict)) — ARPAbet-фонеми для фонетичного пакета `v6` та DP-вирівнювача (`v6_phon.py`).
- **Нерозмічені українські тексти:** Українська Вікіпедія та [UberText 2.0](https://lang.org.ua/en/corpora/) — для Stage-1 дистиляції та чистих негативних речень.
- **Фреймворки та рантайми:** [PyTorch](https://pytorch.org/), [ONNX](https://onnx.ai/), [ONNX Runtime](https://onnxruntime.ai/) та [`onnxruntime-web`](https://www.npmjs.com/package/onnxruntime-web) (браузерний WASM SIMD).
- **AI-допомога у синтетиці та QA:** генерація синтетичних даних G2P, крайових пакетів, фонетичний аудит та 5-раундова незалежна перевірка якості виконані за допомогою **Anthropic Claude** (Haiku & Opus) та **Google DeepMind Antigravity** (Gemini).
- **Суміжні українські проєкти з локальним браузерним інференсом:**
  - Живе демо нормалізатора: [HF Space](https://huggingface.co/spaces/skypro1111/lilnormalizer?lang=uk) · [normalize.skravchenko.dev](https://normalize.skravchenko.dev/)
  - Український наголошувач (stressor): [stressor.skravchenko.dev](https://stressor.skravchenko.dev/)
  - Український TTS: [tts.skravchenko.dev](https://tts.skravchenko.dev/) · [github.com/skypro1111/liltts](https://github.com/skypro1111/liltts) · [huggingface.co/skypro1111/liltts](https://huggingface.co/skypro1111/liltts)

---

## Ліцензія

Код поширюється під ліцензією [MIT](LICENSE). Ваги моделі — під [Apache-2.0](https://huggingface.co/skypro1111/lilnormalizer-uk), датасет — під [CC-BY-4.0](https://huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset).
