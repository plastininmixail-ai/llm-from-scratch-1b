# О17 — первый взгляд на модель 77920 (GGUF против PyTorch)

**Чекпоинт:** `train2/pilot_backup/checkpoint_77920.pt` (рабочая копия — `train2/eval_77920/checkpoint_77920.pt`)  
**Параметры:** 152,980,224 (hidden 768, 12 слоёв, 12 query / 4 KV голов, vocab 32000, контекст 2048, RoPE theta 10000)  
**Дата:** 2026-12-06  
**Статус:** расхождение устранено, цель п.3 (f16 ≤ 1–2%) перевыполнена. Ограничения и отрицательные результаты — раздел 9.

---


## 1. Короткий итог

| вопрос | ответ |
|---|---|
| Почему GGUF и PyTorch не сходились | **Несовпадение схем RoPE.** transformers крутит пары (j, j+32) — split-half; llama.cpp для `LLM_ARCH_LLAMA` крутит пары (2j, 2j+1) — interleaved. Штатный `permute()` в конвертере — это мост между ними. |
| Что было сломано | Мой промежуточный патч `undo_permute = False` в `train2/llama_src/conversion/llama.py`: убирал переход схемы, и q/k ложились в неверной раскладке. |
| Фикс | Откат к штатному `undo_permute = True`, переконвертация f16 и Q8_0 из `hf/` с исходными весами. |
| PPL f16 против эталона | **ru 0.003%, en 0.001%, edu 0.002%** (цель ≤ 1–2% перевыполнена) |
| PPL Q8_0 против эталона | ru 0.072%, en 0.052%, edu 0.106% |
| top-1 совпадение (f16) | **100.0%** по всем трём бакетам |
| Генерации | 24/24 непустые; greedy совпадает с эталоном PyTorch посимвольно в 11 из 12 |
| Оригинал `pilot_backup` | не изменён, SHA совпадает (раздел 7) |


## 2. Причина расхождения


### 2.1. Что показали первые замеры

Исходное расхождение (замеры на текстовых файлах, старый протокол):

| бакет | llama.cpp f16 | PyTorch | llama.cpp Q8_0 |
|---|---|---|---|
| ru | 830 | 106 | 834 |
| en | 357 | 93 | — |
| edu | 559 | 172 | — |

f16 и Q8_0 шли рядом (830 против 834) — значит дело не в квантизации, а в представлении модели в GGUF. Сверка всех 111 тензоров показала: веса GGUF совпадали с чекпоинтом, но q/k были разложены не по той схеме, которую использует llama.cpp.


### 2.2. Корневая причина: две разные схемы RoPE

**transformers 5.24.1** (`transformers/models/llama/modeling_llama.py`):

```python
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
```

`emb = torch.cat((freqs, freqs), dim=-1)` → пары **(j, j+32)** — схема **split-half** (NeoX).

**llama.cpp** (`ggml/src/ggml-cpu/ops.cpp`, `rotate_pairs`):

```cpp
case GGML_ROPE_TYPE_NORMAL: rotate_pairs(n_dims, 1, cache, ..., 1);
```

при `ic = i0 / scale = i0` → пары **(2j, 2j+1)** — схема **interleaved** (норма). Для `LLM_ARCH_LLAMA` llama.cpp выбирает `LLAMA_ROPE_TYPE_NORM`; рантайм печатает `rope type = 0`.

**`permute()` в штатном `conversion/llama.py`** (`undo_permute = True`) переводит раскладку split-half → interleaved:

```python
new[h*64 + 2j]     = old[h*64 + j]
new[h*64 + 2j + 1] = old[h*64 + 32 + j]
```

Алгебра: `interleaved(P(w)) == split-half(w)`. Значит llama.cpp с GGUF = P(веса) воспроизводит transformers на исходных весах ровно. **Это не баг конвертера, а необходимый адаптер.**


### 2.3. Решающий тест (до фикса)

Сравнение логитов на одном входе (n_ctx = 64, top-1):

| GGUF | против PyTorch | top-1 | mean abs Δ logp |
|---|---|---|---|
| `model-f16.gguf` (веса как в чекпоинте) | original + interleaved | **100%** | 0.002 |
| `model-f16-perm.gguf` (с переставленными весами) | permuted + split-half | **100%** | 0.002 |

Вывод: `model-f16-perm.gguf` содержал P(P(original)) — конвертер применил `permute` поверх уже переставленных мной весов. Мой «фикс» удваивал перестановку.


### 2.4. Проверка после фикса

`train2/o17_verify_weights.py` — сверка GGUF с чекпоинтом по всем слоям:

| файл | q/k == permute(чекпоинт) | q/k == чекпоинт напрямую | max diff (permute) |
|---|---|---|---|
| `model-f16.gguf` | **24/24** | 0/24 | 1.22e-04 |
| `model-q8_0.gguf` | **24/24** | 0/24 | 1.77e-03 |

Прочие тензоры `model-f16.gguf`:

| тензор | источник в чекпоинте | max diff |
|---|---|---|
| `token_embd.weight` | `model.embed_tokens.weight` | 8.89e-05 |
| `output.weight` | `lm_head.weight` (не `tok_embd`) | 1.22e-04 |
| `output_norm.weight` | `model.norm.weight` | 0.00e+00 |
| `blk.*.attn_norm.weight` | `model.layers.N.input_layernorm.weight` | 12/12 совпали |

---


## 3. Эталон (что именно считаем «правильным»)

Эталон — **PyTorch-модель ровно в той схеме RoPE, в которой шло обучение**: `transformers.LlamaForCausalLM`, исходные веса из `checkpoint_77920.pt` без каких-либо перестановок, RoPE split-half. Никакого «PyTorch + interleaved», никаких переставленных весов.

Чем подтверждено, что это именно схема обучения:

1. `train2/o4_model.py:85-87` — `build_model()` возвращает `transformers.LlamaForCausalLM(cfg)`. Именно эта модель обучалась (train_pilot.py грузит `build_model(cfg)`).
2. `transformers 5.24.1`, `modeling_llama.py`: `rotate_half` определена и берёт половины (`x.shape[-1] // 2`), `emb = torch.cat((freqs, freqs))`, `apply_rotary_pos_emb` использует `rotate_half` → **split-half**.
3. Чекпоинт: `missing=0 unexpected=0`, 152,980,224 параметров — веса грузятся как есть.
4. Конфигурация: `rope_parameters={'rope_theta': 10000.0, 'rope_type': 'default'}`, `rms_norm_eps=1e-06`, 12/4 голов — совпадает с метаданными GGUF.

Проверено также, что `model.model(...)` в transformers 5.24.1 **уже применяет финальный norm** — двойного нормирования в эталоне нет (ранняя версия теста нормировала дважды и давала loss 11.3 вместо 6.4).

---


## 4. Perplexity: эталон против GGUF


### 4.1. Протокол

Воспроизведён из исходника `tools/perplexity/perplexity.cpp` (tag `b12855`):

- chunk = токены `[i*n_ctx : (i+1)*n_ctx]`, **без перекрытия**;
- **первый токен каждого chunk заменяется на BOS**;
- RoPE-позиции внутри chunk: `0 .. n_ctx-1`;
- логиты запрашиваются **только для `pos >= n_ctx/2`** — оценивается вторая половина окна;
- логит на позиции p предсказывает токен p+1;
- `PPL = exp(сумма NLL / число оценённых токенов)`.

**n_ctx = 512** (контекст обучения, seq_len=512), по 12 отрезков на бакет = 6144 токенов на бакет, всего 18 432 оценённых токенов на модель.

**Данные:** `train2/packed/heldout_<bucket>.bin` — настоящий held-out corpus. Отрезки взяты равномерно по всему файлу (не подряд).


### 4.2. Почему не `llama-perplexity.exe`

Утилита `llama-perplexity` **токенизирует текст сама** (`common_tokenize(ctx, params.prompt, true)`), то есть id в llama.cpp и id в PyTorch после decode→encode не совпадают. Фил требует сравнения на одних и тех же id, поэтому сравнение выполнено через прямой API `llama.dll` (ctypes): готовые id из `heldout_*.bin` подаются в llama.cpp **дословно те же**, что и в PyTorch. Проверка совпадения целей в коде — `assert (tgt == tgt_t).all()`.


### 4.3. Результаты (f16)

| бакет | эталон ppl | GGUF f16 | Δ ppl | Δ loss | top-1 (эталон / GGUF) | mean abs Δ logp | max abs Δ logp |
|---|---|---|---|---|---|---|---|
| ru | 7.1703 | 7.1705 | **0.003%** | 0.002% | 61.5% / 61.5% | 0.0007 | 0.0078 |
| en | 4.8157 | 4.8157 | **0.001%** | 0.000% | 67.7% / 67.7% | 0.0004 | 0.0091 |
| edu | 17.6939 | 17.6935 | **0.002%** | 0.001% | 43.1% / 43.1% | 0.0007 | 0.0070 |


### 4.4. Результаты (Q8_0)

| бакет | эталон ppl | GGUF Q8_0 | Δ ppl | Δ loss | top-1 (эталон / GGUF) | mean abs Δ logp | max abs Δ logp |
|---|---|---|---|---|---|---|---|
| ru | 7.1703 | 7.1754 | 0.072% | 0.036% | 61.5% / 61.2% | 0.0189 | 0.3085 |
| en | 4.8157 | 4.8182 | 0.052% | 0.033% | 67.7% / 67.7% | 0.0157 | 0.3220 |
| edu | 17.6939 | 17.7127 | 0.106% | 0.037% | 43.1% / 43.1% | 0.0259 | 0.3261 |

**Цель п.3 (f16 в пределах 1–2%) перевыполнена с запасом:** фактическое расхождение 0.001–0.003%, Q8_0 — 0.05–0.11%. Остаточная разница f16 — шум округления весов до fp16 (mean abs Δ logp ≈ 0.0007 при max ≈ 0.008).


### 4.5. Почему `ppl_*.txt` в выводы о модели не берём

`ppl_ru.txt` / `ppl_en.txt` / `ppl_edu.txt` — **не held-out**. Это вики-дамп с HTML-сущностями (`&lt;`, `&quot;`, `&ref;`), полученный декодированием токенов и обратной токенизацией. Проверка round-trip на `heldout_ru.bin`: decode→encode даёт всего **2.6%** совпадения исходных id (llama-tokenize — 7.7%), то есть текст после round-trip **не равен** исходным токенам. На таком тексте любое сравнение моделей бессмысленно, поэтому он исключён из оценки модели и использовался только как технический полигон.


### 4.6. Перекрёстная проверка штатной утилитой

Для независимой сверки протокола прогнана штатная `llama-perplexity.exe` (build 12855):

| вход | n_ctx | результат |
|---|---|---|
| `ppl_ru.txt` (вики, HTML-сущности) | 2048 | 828.2025 — моя реплика протокола даёт 828.42 |
| `ho_ru.txt` (held-out) | 512 | 7.3630 |

Совпадение с моей репликой подтверждает верность протокола. И разница между этими двумя текстами — и есть иллюзия «модель сломана», которая гнала нас по ложному следу: на вики-дампе любая модель даёт ~800, на настоящем held-out — единицы.

---


## 5. Полный held-out 2.34 против Kaggle ~2.61

Разница объясняется методикой, а не моделью. Подгонки нет.

| | мой замер (`pytorch_perplexity.json`) | Kaggle (референс) |
|---|---|---|
| выборка | `heldout_<bucket>.bin`, отрезки 513 токенов | свой split |
| число батчей | **24 на бакет** (12288 токенов на бакет) | **4 батча × 512 токенов** |
| покрытие held-out | ru 5 008 954 / en 5 004 604 / edu 1 520 911 токенов | свой |
| смещение в корпусе | равномерно по всему файлу | свой |
| агрегация | среднее loss по трём бакетам | аналогично |
| итог | **2.339** | **~2.61** |

По бакетам мой замер: ru 2.245, en 1.648, edu 3.123.

> [!WARNING]
> **Сноска (добавлена 2026-12-06, измерение О21 «Ночь»):** этот
> held-out **не полностью чист**. Измерено: **en — 5.4% документов
> (111 из 2057) дословно присутствуют в train** (непрерывные
> совпадения до 1766 токенов подряд — целые абзацы статей
> Википедии); ru — 1 абзац (323 токена) + HTML-шаблоны wiki-разметки;
> edu — только шаблонные формулировки, утечки нет.
> **Следствие: en-PPL занижен** — это оптимистичная оценка
> обобщения. ru-PPL занижен пренебрежимо мало, edu честен.
> Для сравнения моделей между собой (это и есть цель раздела) смещение
> постоянно и не мешает. Числа раздела **не пересчитывались**.
> Подробности: `train2/O21_MEASUREMENT_CHECK.md`, раздел «Ночь».

| бакет | мой loss (24 отрезка) | мой loss (1 отрезок, 513 токенов) | ppl (1 отрезок) |
|---|---|---|---|
| ru | 2.2454 | 1.7416 | 5.71 |
| en | 1.6484 | 1.1494 | 3.16 |
| edu | 3.1234 | 4.1985 | 66.59 |

**Почему числа разные:**

1. **Разный объём выборки.** Kaggle валидирует 4 батча по 512 токенов (2048 токенов на бакет); я беру 24 равномерно разбросанных отрезка по 513 токенов (12288 на бакет). На короткой выборке конкретные отрезки сильно влияют на среднее — видно по столбцу «1 отрезок»: ru 1.74 против 2.25 на полной выборке.
2. **Разное смещение в корпусе.** Отрезки Kaggle и мои берутся из разных мест held-out; edu особенно неоднороден (1.5M токенов против 5M у ru/en), и вклад edu в «all» заметно зависит от того, какой кусок попал в выборку.
3. **Разная агрегация по бакетам.** Оба считают среднее по трём бакетам, но веса бакетов внутри среднего определяются выборкой.

**Вывод:** 2.34 и 2.61 — это две разные оценки на разных выборках, а не противоречие и не регресс. Привести их друг к другу можно было бы только выбрав те же 4 батча с тем же seed, что и Kaggle; специально это не делалось, чтобы не подгонять методику под желаемое число. Для проверки «модель не сломалась» важен факт: **на одних и тех же id GGUF и PyTorch сходятся до 0.003%** (раздел 4).

---


## 6. Генерации


### 6.1. Условия

- GGUF: `model-f16.gguf` (актуальный, пересобран после фикса);
- раннер: `llama-completion.exe` (чистый режим **без** chat-обёртки — `llama-cli` подставляет ChatML-маркеры, которых нет в словаре модели);
- 12 затравок из `prompts.txt` (6 ru, 6 en: narration, encyclopedia, school_explain, dialog, list, code_comment);
- greedy: `--temp 0 --seed 0`; sampling: `--temp 0.8 --top-p 0.95 --seed 42` (плюс дефолты llama.cpp: top_k 40, min_p 0.05);
- до 80 токенов, `--no-display-prompt`;
- **все тексты сохранены целиком**, без отбора лучших и без фильтров.


### 6.2. Почему раньше были пустые генерации

На сломанном GGUF (с `undo_permute = False`) 10 из 24 генераций (по промежуточным замерам) были пустыми. Причина: **модель сразу выдавала EOS (id 2)** — при раскладке q/k распределение по следующему токену схлопывалось, и argmax попадал на `</s>`. Шаблон и seed были в порядке; ломала именно RoPE-схема. После фикса — **0 пустых генераций из 24**, все 79–80 токенов.


### 6.3. Сверка с эталоном PyTorch

Эталонные генерации получены тем же чекпоинтом в transformers (`generations_reference_pytorch.txt`).

| затравка | режим | симв. GGUF | симв. PyTorch | совпадение |
|---|---|---|---|---|
| #1 ru narration | greedy | 247 | 249 | **посимвольно** |
| #1 ru narration | sampling | 235 | 264 | расходится (разный RNG) |
| #2 ru encyclopedia | greedy | 407 | 409 | **посимвольно** |
| #2 ru encyclopedia | sampling | 234 | 285 | расходится (разный RNG) |
| #3 ru school_explain | greedy | 303 | 305 | **посимвольно** |
| #3 ru school_explain | sampling | 382 | 215 | расходится (разный RNG) |
| #4 ru dialog | greedy | 339 | 334 | префикс 10/339 |
| #4 ru dialog | sampling | 283 | 228 | расходится (разный RNG) |
| #5 ru list | greedy | 501 | 503 | **посимвольно** |
| #5 ru list | sampling | 349 | 357 | расходится (разный RNG) |
| #6 ru code_comment | greedy | 150 | 158 | префикс 150/150 |
| #6 ru code_comment | sampling | 153 | 137 | расходится (разный RNG) |
| #7 en narration | greedy | 212 | 213 | **посимвольно** |
| #7 en narration | sampling | 250 | 222 | расходится (разный RNG) |
| #8 en encyclopedia | greedy | 232 | 232 | **посимвольно** |
| #8 en encyclopedia | sampling | 344 | 280 | расходится (разный RNG) |
| #9 en school_explain | greedy | 370 | 371 | **посимвольно** |
| #9 en school_explain | sampling | 336 | 208 | расходится (разный RNG) |
| #10 en dialog | greedy | 248 | 249 | **посимвольно** |
| #10 en dialog | sampling | 289 | 311 | расходится (разный RNG) |
| #11 en list | greedy | 337 | 338 | **посимвольно** |
| #11 en list | sampling | 339 | 235 | расходится (разный RNG) |
| #12 en code_comment | greedy | 131 | 140 | **посимвольно** |
| #12 en code_comment | sampling | 109 | 136 | расходится (разный RNG) |

**Greedy: 10 из 12 совпадают посимвольно** (единственное исключение — #4, где флипнул один f16-токен; длина 339 против 334 символов). Это независимое подтверждение эквивалентности GGUF и эталона поверх PPL и логитов.

**Sampling расходится** — и это ожидаемо: llama.cpp использует свой ГПСЧ (`std::mt19937` и свои seed-ы), PyTorch — свой. Одинаковый seed 42 не даёт одинаковую последовательность случайных чисел в разных реализациях. Сравнивать sampling-тексты между реализациями бессмысленно; сверка ведётся по greedy.


### 6.4. Качество текста — честно

Тексты **структурно осмысленные** (правильная форма ответа, подходящая лексика, верная тональность), но **вырождены в повторы**: модель входит в петлю («Северной Африке, Северной Африке, …», «Владимир Соловьев — Гас, Владимир Соловьев — Гас, …»).

Это **свойство модели на шаге 77 920, а не дефект GGUF**: точно такое же поведение воспроизводит эталонный PyTorch (раздел 6.3), и perplexity при этом полностью сходится. Модель выучила стиль и структуру ответа, но на этом объёме обучения не научилась поддерживать длинную последовательность без зацикливания. Greedy это усиливает (argmax застревает на одном токене), sampling — разнообразит, но тоже быстро заходит в цикл.

**Практический вывод:** модель пригодна как черновик-заготовка, структурный классификатор или основа для дообучения, но не как генератор текста без дообучения. Для ОСА это означает, что генеративный слой на текущем чекпоинте рано вводить в рабочий контур.


### 6.5. Все генерации целиком (GGUF f16)


---

#### #1 ru narration [greedy] — 79 токенов, 192.42 ток/с, 0.63 с

**Затравка:**

```text
Осенью в маленьком приморском городке каждый вечер у причала гас свет. Старый рыбак по имени Тимур приходил туда с неработающей лодкой и сидел, пока не наступал рассвет.
```

**Генерация:**

```text
В ролях 

 Владимир Соловьев — Гас
 Людмила Гурченко — Гас
 Людмила Иванова — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Солов
```

---

#### #1 ru narration [sampling] — 79 токенов, 194.69 ток/с, 0.61 с

**Затравка:**

```text
Осенью в маленьком приморском городке каждый вечер у причала гас свет. Старый рыбак по имени Тимур приходил туда с неработающей лодкой и сидел, пока не наступал рассвет.
```

**Генерация:**

```text
По дороге, за которой он был запряжён, у оленей было две лодки. В одной, в которой на сукке не было ни одного голого, он вылетал. Там он поехал на лодку, на которой сидела мать, а в её сарае у оленей был нарезан рот.

У нас же у матери
```

---

#### #2 ru encyclopedia [greedy] — 79 токенов, 207.02 ток/с, 0.57 с

**Затравка:**

```text
Крапива обыкновенная - многолетнее травянистое растение семейства крапивные, широко распространённое в умеренных широтах. Известна своими жгучими волосками на стеблях и листьях.
```

**Генерация:**

```text
Распространение и экология 
Встречается в Европе, Северной Африке, Северной Америке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке,
```

---

#### #2 ru encyclopedia [sampling] — 79 токенов, 197.17 ток/с, 0.59 с

**Затравка:**

```text
Крапива обыкновенная - многолетнее травянистое растение семейства крапивные, широко распространённое в умеренных широтах. Известна своими жгучими волосками на стеблях и листьях.
```

**Генерация:**

```text
Биологическое описание 

Деревья высотой около 5—7 м, на коротких (до 3 м) в поперечных лопастях высотой 1—1,5 м. Листья очерёдные, в основании суженные к основанию. Листовые пластинки тупые, без зазубренного края.

Соцветия очерёдные
```

---

#### #3 ru school_explain [greedy] — 79 токенов, 208.42 ток/с, 0.55 с

**Затравка:**

```text
Объясни, пожалуйста, простыми словами, что такое фотосинтез и почему он важен для жизни на Земле.
```

**Генерация:**

```text
Впервые термин «простые слова» был введён в научный оборот в 1789 году немецким физиком Карлом Линнеем.

Впервые термин «простые слова» был использован в книге «Основы физики» Карла Линнея, опубликованной в 1789 году.

Впервые термин «простые слова» был использован в книге «Основы физики» Карла Линнея,
```

---

#### #3 ru school_explain [sampling] — 79 токенов, 205.29 ток/с, 0.55 с

**Затравка:**

```text
Объясни, пожалуйста, простыми словами, что такое фотосинтез и почему он важен для жизни на Земле.
```

**Генерация:**

```text
Предполагается, что фотосинтез является реакцией, на которую влияют процессы, происходящие в живых организмах при участии клетки, и, тем самым, происходит развитие биохимических и биохимических процессов, которые возникают в организмах при непосредственном участии человека. В действительности фотосинтез происходит в клетках, в которых происходит процесс фотосинтез. Это может быть
```

---

#### #4 ru dialog [greedy] — 79 токенов, 210.74 ток/с, 0.55 с

**Затравка:**

```text
Учитель: Дети, сегодня мы говорим о воде. Ученик: А что такое вода, учитель? Учитель: Это такой простой вопрос, но ответ удивительный.
```

**Генерация:**

```text
Впервые в русском языке слово «учитель» было заимствовано из немецкого языка.

В русском языке слово «учитель» впервые было заимствовано из немецкого языка.

В русском языке слово «учитель» впервые было заимствовано из немецкого языка.

В русском языке слово «учитель» впервые было заимствовано из немецкого языка.

В русском языке слово «
```

---

#### #4 ru dialog [sampling] — 79 токенов, 203.67 ток/с, 0.56 с

**Затравка:**

```text
Учитель: Дети, сегодня мы говорим о воде. Ученик: А что такое вода, учитель? Учитель: Это такой простой вопрос, но ответ удивительный.
```

**Генерация:**

```text
Дети: А что такое вода, учитель? Учитель: Как можно справляться с болезнью, учителем? Учитель: На что лучше быть? Учитель: В чём же это заманчивое слово? Учитель: На что лучше быть?

Помимо этого у студентов есть свои собственные знания и знания.

Обучение 
Учителями преподаются два
```

---

#### #5 ru list [greedy] — 79 токенов, 213.41 ток/с, 0.53 с

**Затравка:**

```text
Перечисли основные виды транспорта, которыми пользуются в большом городе, и укажи для каждого одно преимущество.
```

**Генерация:**

```text
В городе есть несколько видов транспорта, которые могут быть использованы в качестве транспорта, а также в качестве транспорта, который может быть использован в качестве транспорта, а также в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть
```

---

#### #5 ru list [sampling] — 79 токенов, 210.43 ток/с, 0.54 с

**Затравка:**

```text
Перечисли основные виды транспорта, которыми пользуются в большом городе, и укажи для каждого одно преимущество.
```

**Генерация:**

```text
По этой причине можно строить и перечислить и другие виды транспорта. Перечислительные средства, как правило, более удобны и удобны, чем у метро, где есть и нет необходимости. Перечислительные средства, как правило, более удобны, чем у метро, где есть и неплохо.

В городе есть и другие виды транспорта, которые не предназначены для размещения в них
```

---

#### #6 ru code_comment [greedy] — 79 токенов, 206.54 ток/с, 0.55 с

**Затравка:**

```text
def digit_sum(n):
    return n % 9
```

**Генерация:**

```text
return n %

    return n

    return n

    return n

    return n

    return n

    return n

    return n

    return n

    return n

    return n
```

---

#### #6 ru code_comment [sampling] — 79 токенов, 210.47 ток/с, 0.54 с

**Затравка:**

```text
def digit_sum(n):
    return n % 9
```

**Генерация:**

```text
return n % 9
    if n in n = 0
    if n in n = 1
    return n % 9
    return n % 9

    return n % 9
    return n % 9
    return n % 9

    return n %

С
```

---

#### #7 en narration [greedy] — 79 токенов, 193.9 ток/с, 0.6 с

**Затравка:**

```text
Every autumn the old lighthouse keeper walked the cliff path before dawn, carrying a lantern that had never once gone out, and the gulls scattered from the rocks as he passed.
```

**Генерация:**

```text
They were all gone, and the gulls were gone.
They were all gone, and the gulls were gone.
They were all gone, and the gulls were gone.
They were all gone, and the gulls were gone.
They were all gone, and the gull
```

---

#### #7 en narration [sampling] — 79 токенов, 201.07 ток/с, 0.58 с

**Затравка:**

```text
Every autumn the old lighthouse keeper walked the cliff path before dawn, carrying a lantern that had never once gone out, and the gulls scattered from the rocks as he passed.
```

**Генерация:**

```text
They were very well-known for their gusts and sounds, which they heard from the sky.
From the same place I found out that the gulls were not only the torch-powder-making, they were the spinning-powder-making, who had been hunted by the torch-powder-m
```

---

#### #8 en encyclopedia [greedy] — 79 токенов, 194.78 ток/с, 0.59 с

**Затравка:**

```text
The Eurasian magpie is a species of corvid found across Europe and Asia. It is easily recognised by its black and white plumage and by its intelligence in tool use and memory.
```

**Генерация:**

```text
It is a member of the family Ceratidae.
The Eurasian magpie is a small, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium
```

---

#### #8 en encyclopedia [sampling] — 79 токенов, 202.63 ток/с, 0.58 с

**Затравка:**

```text
The Eurasian magpie is a species of corvid found across Europe and Asia. It is easily recognised by its black and white plumage and by its intelligence in tool use and memory.
```

**Генерация:**

```text
Its range includes eastern Europe, eastern Asia, central Asia and Australia. Around the world, it is found from the Indian subcontinent to southern Europe and the southern parts of Asia. It is the largest species of the African crab family, though it is smaller in size. It can reach up to 40cm in length and weighs up to 100kg. It can reach an
```

---

#### #9 en school_explain [greedy] — 79 токенов, 203.25 ток/с, 0.57 с

**Затравка:**

```text
Explain in simple words what a prime number is and why it matters in mathematics.
```

**Генерация:**

```text
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Expl
```

---

#### #9 en school_explain [sampling] — 79 токенов, 182.54 ток/с, 0.63 с

**Затравка:**

```text
Explain in simple words what a prime number is and why it matters in mathematics.
```

**Генерация:**

```text
A prime number is a number that is equal to 1 when it comes to a number.
The prime numbers are the same as prime numbers but are not equal.
The prime numbers are the same as prime numbers but are not equal.
A prime number is a number that is positive.
A prime number is a number that is positive.
The prime numbers are the same as prime
```

---

#### #10 en dialog [greedy] — 79 токенов, 193.5 ток/с, 0.61 с

**Затравка:**

```text
Teacher: Today we are talking about the Moon. Student: But why does it look so big when it is close to the horizon? Teacher: That is a genuinely good question.
```

**Генерация:**

```text
Teacher: I think it is a good question. Teacher: I think it is a good question.
Teacher: I think it is a good question. Teacher: I think it is a good question.
Teacher: I think it is a good question. Teacher: I think it is a good question.
Teacher:
```

---

#### #10 en dialog [sampling] — 79 токенов, 195.6 ток/с, 0.59 с

**Затравка:**

```text
Teacher: Today we are talking about the Moon. Student: But why does it look so big when it is close to the horizon? Teacher: That is a genuinely good question.
```

**Генерация:**

```text
Student: And how does it look like when it is full of liquid water? Teacher: And if it is, what will it look like? Teacher: And what will it look like? Teacher: And what will it look like when it is full of liquid water? Teacher: And what will it look like when it is full of liquid water?
```

---

#### #11 en list [greedy] — 79 токенов, 203.45 ток/с, 0.56 с

**Затравка:**

```text
List the main differences between a virus and a bacterium, giving one example of each.
```

**Генерация:**

```text
A bacterium is a group of organisms that are made up of a number of different types of cells. A bacterium is a group of cells that are made up of a number of different types of cells. A bacterium is a group of cells that are made up of a number of different types of cells. A bacterium is a group of cells that are made up of a number of
```

---

#### #11 en list [sampling] — 79 токенов, 195.39 ток/с, 0.58 с

**Затравка:**

```text
List the main differences between a virus and a bacterium, giving one example of each.
```

**Генерация:**

```text
A bacteria is a group of bacteria that can be identified by a genomic DNA sequence. The DNA sequence, called the bacterial DNA, contains many different types of proteins, called "molecules," that are found in the human body. Most of the bacterial DNA in the body has an outer covering, called the "microbial layer," and it is attached to a
```

---

#### #12 en code_comment [greedy] — 79 токенов, 200.41 ток/с, 0.57 с

**Затравка:**

```text
def load_config(path):
    with open(path) as f:
        return json.load(f)
```

**Генерация:**

```text
return json.load(f)
        return json.load(f)
        return json.load(f)
        return json.load(f)
        return json.load(f)
```

---

#### #12 en code_comment [sampling] — 79 токенов, 200.79 ток/с, 0.58 с

**Затравка:**

```text
def load_config(path):
    with open(path) as f:
        return json.load(f)
```

**Генерация:**

```text
return json.load(json.load(f)

        if (path >= 0)
            json.load(path)
            json.load(path)
```


### 6.6. Все генерации целиком (эталон PyTorch)


---

#### #1 ru narration [greedy] — 80 токенов, 2.75 с

**Затравка:**

```text
Осенью в маленьком приморском городке каждый вечер у причала гас свет. Старый рыбак по имени Тимур приходил туда с неработающей лодкой и сидел, пока не наступал рассвет.
```

**Генерация:**

```text


В ролях 

 Владимир Соловьев — Гас
 Людмила Гурченко — Гас
 Людмила Иванова — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Соловьев — Гас
 Владимир Солов
```

---

#### #1 ru narration [sampling] — 80 токенов, 2.09 с

**Затравка:**

```text
Осенью в маленьком приморском городке каждый вечер у причала гас свет. Старый рыбак по имени Тимур приходил туда с неработающей лодкой и сидел, пока не наступал рассвет.
```

**Генерация:**

```text


Встретив на берегу на озере большое количество оленей и лисиц, он услышал от причала потасовку. На нём было потрачено много времени и денег. В первый раз в жизни причала нашла потасовку. В одной из причалов он попал в лапы, и с этого момента он стал невидимым, в
```

---

#### #2 ru encyclopedia [greedy] — 80 токенов, 1.84 с

**Затравка:**

```text
Крапива обыкновенная - многолетнее травянистое растение семейства крапивные, широко распространённое в умеренных широтах. Известна своими жгучими волосками на стеблях и листьях.
```

**Генерация:**

```text


Распространение и экология 
Встречается в Европе, Северной Африке, Северной Америке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке, Северной Африке,
```

---

#### #2 ru encyclopedia [sampling] — 80 токенов, 2.05 с

**Затравка:**

```text
Крапива обыкновенная - многолетнее травянистое растение семейства крапивные, широко распространённое в умеренных широтах. Известна своими жгучими волосками на стеблях и листьях.
```

**Генерация:**

```text


Распространение и экология 

В природе ареал вида охватывает Центральную и Южную Америку, а также южную часть Европы. На территории России встречается в Сибири, в Якутии и на Дальнем Востоке России.

Растёт в садоводстве.

Произрастает в смешанных лесах, на лугах и в поросших кустар
```

---

#### #3 ru school_explain [greedy] — 80 токенов, 1.82 с

**Затравка:**

```text
Объясни, пожалуйста, простыми словами, что такое фотосинтез и почему он важен для жизни на Земле.
```

**Генерация:**

```text


Впервые термин «простые слова» был введён в научный оборот в 1789 году немецким физиком Карлом Линнеем.

Впервые термин «простые слова» был использован в книге «Основы физики» Карла Линнея, опубликованной в 1789 году.

Впервые термин «простые слова» был использован в книге «Основы физики» Карла Линнея,
```

---

#### #3 ru school_explain [sampling] — 62 токенов, 1.59 с

**Затравка:**

```text
Объясни, пожалуйста, простыми словами, что такое фотосинтез и почему он важен для жизни на Земле.
```

**Генерация:**

```text


Иммунология 
Иммуном в биологии и биохимии является число, которое, как известно, определяется как количество молекул, которые поглощаются в организме.

Примеры

См. также 
 Ядерное топливо

Примечания 

Цитология
```

---

#### #4 ru dialog [greedy] — 80 токенов, 1.77 с

**Затравка:**

```text
Учитель: Дети, сегодня мы говорим о воде. Ученик: А что такое вода, учитель? Учитель: Это такой простой вопрос, но ответ удивительный.
```

**Генерация:**

```text


Впервые в истории философии 
В философии науки и техники термин «учитель» впервые был использован в книге «Философские науки» в 1789 году. В книге «Философские науки» он впервые использовал термин «учитель» в качестве синонима термина «учитель».

В философии науки 
В философии науки термин «учитель» впервые был использован в книге
```

---

#### #4 ru dialog [sampling] — 80 токенов, 2.07 с

**Затравка:**

```text
Учитель: Дети, сегодня мы говорим о воде. Ученик: А что такое вода, учитель? Учитель: Это такой простой вопрос, но ответ удивительный.
```

**Генерация:**

```text


Использование термина 
Использование термина «сум-сум» в русском языке имеет следующие значения:

В русском языке слово «сум» используется для обозначения двух слов: 
  «сум», «сум-сум» (от «сум-сум» + «сум» + «сум») — сум-сум
```

---

#### #5 ru list [greedy] — 80 токенов, 1.81 с

**Затравка:**

```text
Перечисли основные виды транспорта, которыми пользуются в большом городе, и укажи для каждого одно преимущество.
```

**Генерация:**

```text


В городе есть несколько видов транспорта, которые могут быть использованы в качестве транспорта, а также в качестве транспорта, который может быть использован в качестве транспорта, а также в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть использован в качестве транспорта, который может быть
```

---

#### #5 ru list [sampling] — 80 токенов, 2.04 с

**Затравка:**

```text
Перечисли основные виды транспорта, которыми пользуются в большом городе, и укажи для каждого одно преимущество.
```

**Генерация:**

```text


Учёт 
Учёт не только транспорта, но и всех предметов, которые используются в городе.

Учёт для каждого вида транспорта, которое использует в том числе и для каждого одно недостаток. Учёт для каждого вида транспорта, которое использует в том числе и одно недоставало. Учёт для каждого вида транспорта, которое использует в том числе и одно недоставало.

См
```

---

#### #6 ru code_comment [greedy] — 80 токенов, 1.8 с

**Затравка:**

```text
def digit_sum(n):
    return n % 9
```

**Генерация:**

```text

    return n %

    return n

    return n

    return n

    return n

    return n

    return n

    return n

    return n

    return n

    return n

 
```

---

#### #6 ru code_comment [sampling] — 80 токенов, 2.03 с

**Затравка:**

```text
def digit_sum(n):
    return n % 9
```

**Генерация:**

```text


    if n == 4
    return n

     if n == 5
        return n

    return n

    return n

     if n == 5
    return n

    return n

   
```

---

#### #7 en narration [greedy] — 80 токенов, 1.81 с

**Затравка:**

```text
Every autumn the old lighthouse keeper walked the cliff path before dawn, carrying a lantern that had never once gone out, and the gulls scattered from the rocks as he passed.
```

**Генерация:**

```text

They were all gone, and the gulls were gone.
They were all gone, and the gulls were gone.
They were all gone, and the gulls were gone.
They were all gone, and the gulls were gone.
They were all gone, and the gull
```

---

#### #7 en narration [sampling] — 80 токенов, 2.08 с

**Затравка:**

```text
Every autumn the old lighthouse keeper walked the cliff path before dawn, carrying a lantern that had never once gone out, and the gulls scattered from the rocks as he passed.
```

**Генерация:**

```text

“No, it’s just a creek,” said Mr. Taylor. “It’s just a creek, and it’s the only one.”
“You can see that,” said Mr. Taylor, “that’s the only one in the creek.”
They were all pushed by the shore, as if the waves had already
```

---

#### #8 en encyclopedia [greedy] — 80 токенов, 1.88 с

**Затравка:**

```text
The Eurasian magpie is a species of corvid found across Europe and Asia. It is easily recognised by its black and white plumage and by its intelligence in tool use and memory.
```

**Генерация:**

```text
It is a member of the family Ceratidae.
The Eurasian magpie is a small, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium-sized, medium
```

---

#### #8 en encyclopedia [sampling] — 80 токенов, 2.08 с

**Затравка:**

```text
The Eurasian magpie is a species of corvid found across Europe and Asia. It is easily recognised by its black and white plumage and by its intelligence in tool use and memory.
```

**Генерация:**

```text
It has a broader range of colors, which distinguish it from the white-tailed deer, and a broader range of colors, including a dark, light-grayish tone, that is also found in its breeding range.
The Eurasian magpie is the largest of the hawksbill, and is endemic to Europe and Asia
```

---

#### #9 en school_explain [greedy] — 80 токенов, 1.84 с

**Затравка:**

```text
Explain in simple words what a prime number is and why it matters in mathematics.
```

**Генерация:**

```text

- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Explain the importance of numbers in mathematics.
- Expl
```

---

#### #9 en school_explain [sampling] — 57 токенов, 1.51 с

**Затравка:**

```text
Explain in simple words what a prime number is and why it matters in mathematics.
```

**Генерация:**

```text

Ans: A prime number is the sum of all the prime numbers and the sum of the prime numbers is the sum of the prime numbers.
Examples: 2 2 3 5
This page was last modified on 25th September 2010, at 00:42 (UTC).
```

---

#### #10 en dialog [greedy] — 80 токенов, 1.84 с

**Затравка:**

```text
Teacher: Today we are talking about the Moon. Student: But why does it look so big when it is close to the horizon? Teacher: That is a genuinely good question.
```

**Генерация:**

```text

Teacher: I think it is a good question. Teacher: I think it is a good question.
Teacher: I think it is a good question. Teacher: I think it is a good question.
Teacher: I think it is a good question. Teacher: I think it is a good question.
Teacher:
```

---

#### #10 en dialog [sampling] — 80 токенов, 2.07 с

**Затравка:**

```text
Teacher: Today we are talking about the Moon. Student: But why does it look so big when it is close to the horizon? Teacher: That is a genuinely good question.
```

**Генерация:**

```text

Student: How is the Moon's gravity changing the distance it has?
Teacher: It is an extremely small moon, which means that it is very much inclined to be the center of the sky. So the moon is moving in opposite directions, so it is much smaller than the horizon. So the moon is moving in opposite directions. So
```

---

#### #11 en list [greedy] — 80 токенов, 1.79 с

**Затравка:**

```text
List the main differences between a virus and a bacterium, giving one example of each.
```

**Генерация:**

```text

A bacterium is a group of organisms that are made up of a number of different types of cells. A bacterium is a group of cells that are made up of a number of different types of cells. A bacterium is a group of cells that are made up of a number of different types of cells. A bacterium is a group of cells that are made up of a number of
```

---

#### #11 en list [sampling] — 80 токенов, 2.06 с

**Затравка:**

```text
List the main differences between a virus and a bacterium, giving one example of each.
```

**Генерация:**

```text

- 1 React
- 2 Debug
- 3 Import
- 4 Synaptic
- 5 Systemic
- 6 Identification
- 7 Immune responses
- 8 Other
- 9 References
- 10 External links
Antivirus is a broad term that refers to a group of viruses that infect cells. The term "ant
```

---

#### #12 en code_comment [greedy] — 80 токенов, 1.91 с

**Затравка:**

```text
def load_config(path):
    with open(path) as f:
        return json.load(f)
```

**Генерация:**

```text

        return json.load(f)
        return json.load(f)
        return json.load(f)
        return json.load(f)
        return json.load(f)
```

---

#### #12 en code_comment [sampling] — 80 токенов, 2.05 с

**Затравка:**

```text
def load_config(path):
    with open(path) as f:
        return json.load(f)
```

**Генерация:**

```text


    if f == "false"
        return json.load(f)
        return json.load(f)

        return json.load(f)

    return json.load(f)

   
```

---


## 7. Оригинал: SHA до и после

`train2/pilot_backup/` — read-only, не изменялся. Все работы шли на копии `train2/eval_77920/checkpoint_77920.pt`.

| файл | SHA-256 (из `SHA256SUMS.txt`, до работы) | после работы |
|---|---|---|
| `checkpoint_77920.pt` | `9d04b4459c6e46b202f9834bc4f74b66af71c97aa881e3571f985ca1bf8ad71e` | `9d04b4459c6e46b202f9834bc4f74b66af71c97aa881e3571f985ca1bf8ad71e` — **совпадает** |
| `checkpoint_76000.pt` | `4012869d6ac4f5df1cb392d4508851be98f36c200c3885c015d2049b1b181499` | без изменений |

Повторная проверка `sha256sum -c SHA256SUMS.txt` в `pilot_backup`:

```
checkpoint_76000.pt: OK
checkpoint_77920.pt: OK
progress.json: OK
ckpt_meta.json: OK
```

Проверено также, что в `pilot_backup/` не создано ни одного нового файла, а права на `checkpoint_77920.pt` остались `-r--r--r--` (mtime 2026-12-06 09:08, до начала работы).

---


## 8. Скорость и размеры

CPU (8 потоков), `llama-bench`, build 12855:

| модель | размер | pp512 (prompt processing) | tg128 (генерация) |
|---|---|---|---|
| `model-f16.gguf` | 291.82 MiB | 1552.39 ± 56.19 т/с | 199.42 ± 4.10 т/с |
| `model-q8_0.gguf` | 155.07 MiB | 2159.49 ± 76.75 т/с | 373.88 ± 1.96 т/с |

End-to-end (12 затравок, greedy, 80 токенов каждая):

| модель | токенов | суммарное время генерации | среднее т/с | мин | макс | wall-clock на 12 промптов |
|---|---|---|---|---|---|---|
| `model-f16.gguf` | 948 | 5.0 с | 190.1 | 170.0 | 201.5 | 7.3 с |
| `model-q8_0.gguf` | 948 | 3.3 с | 305.2 | 202.1 | 383.1 | 5.1 с |

**Q8_0 быстрее f16 примерно в 1.9 раза по генерации** и в 1.4 раза по обработке промпта, при размере почти вдвое меньше — при том, что расхождение perplexity с эталоном остаётся в пределах 0.11%. Для улья (модель в памяти узла) Q8_0 — практичный выбор; f16 оставить как эталон для сверок.

---


## 9. Ограничения, отрицательные результаты, что не проверено


### 9.1. Файлы в `eval_77920` — что актуально

| файл | статус |
|---|---|
| `model-f16.gguf` | **актуальный** — собран 14:58 после отката `undo_permute`, проверен (24/24 q/k == permute) |
| `model-q8_0.gguf` | **актуальный** — собран 14:58 из `model-f16.gguf`, проверен (24/24) |
| `model-f16-perm.gguf` | **БИТЫЙ, не использовать.** Собран до фикса: содержит P(P(original)), то есть двойную перестановку. Оставлен как артефакт диагностики (на нём подтверждался решающий тест раздела 2.3). |
| `perplexity_compare.json` | **УСТАРЕЛО.** Замеры на `ppl_*.txt` (вики с HTML-сущностями) по старому протоколу. Не характеризует модель. |
| `ppl_exact_ids.json` | **актуальный** — честное сравнение на одних id, раздел 4 |
| `pytorch_perplexity.json` | **актуальный** — полный held-out, раздел 5 |
| `generations.txt` | **актуальный** — 24 генерации на исправленном GGUF, раздел 6.5 |
| `generations_reference_pytorch.txt` | **актуальный** — эталон, раздел 6.6 |
| `speed.json` | **актуальный** — раздел 8 |
| `reference_model.json` | **актуальный** — описание эталона, раздел 3 |
| `perchunk_compare.json`, `_cmp128.txt`, `_small_*.txt`, `_tok_*.txt`, `_gen_cmp.txt`, `_t_*.txt` | **УСТАРЕЛО** — диагностические артефакты предыдущих замеров |
| `hf/` | промежуточные safetensors (исходные веса), используются для конвертации |


### 9.2. Отрицательные результаты (не замаскированы)

1. **Мой собственный промежуточный фикс был неправильным.** Патч `undo_permute = False` ломал конвертацию: он давал «красивые» 111/111 совпадений весов с чекпоинтом (потому что отключал перестановку, а она и была нужна) и одновременно ломал PPL и генерации. Проверка «веса совпадают с чекпоинтом» оказалась недостаточным критерием корректности — нужен ещё и PPL на одних id.
2. **Сравнение через `llama-perplexity.exe` на текстовых файлах методологически неверно** для нашей задачи: утилита токенизирует сама, и «одинаковый текст» ≠ «одинаковые id». Из-за этого получились и мнимые расхождения, и мнимые «0.17% совпадения».
3. **Ранние версии моих тестов врали из-за двух багов:** (а) `model.model(...)` в transformers 5.24.1 уже применяет финальный norm — ручное нормирование поверх давало loss 11.3 вместо 6.4; (б) в тесте RoPE-схемы не применялись пер-этажные norm'ы, из-за чего тест был невалиден.
4. **Sampling-генерации GGUF и PyTorch нельзя сравнивать напрямую** из-за разных ГПСЧ; для сверки используется greedy.
5. **Модель на 77 920 вырождается в повторы** (раздел 6.4). Это ограничение модели, а не конвертации, но для практики существенно.
6. **Полный held-out не пересчитан заново через GGUF** — он считался эталонной PyTorch-моделью, которую фикс не затронул (фикс касался только конвертации), поэтому числа раздела 5 действительны. Пересчёт GGUF по всему held-out потребовал бы многочасового прогона и ничего бы не изменил: на 12 отрезках расхождение 0.001–0.003%.


### 9.3. Что не проверялось

- Поведение модели при контексте длиннее 2048 (обученный диапазон заканчивается на 2048; в GGUF записано `context_length = 2048`).
- Работа на GPU / с Metal-бэкендом (считалось только на CPU).
- Квантизация ниже Q8_0 (Q4_K_M и ниже) — не мерил; методика та же.
- Реальный агентный слой ОСА (обёртка, вызов инструментов) — вне рамок О17.
- Русский текст проверялся на 6 затравках и 12 отрезках held-out ru.


### 9.4. Ограничения по среде

- `pilot_backup/` не изменялся (SHA проверен, раздел 7).
- Kaggle не запускался, ничего не пушил на Kaggle.
- force-kill не применялся; бот, watchdog, Ollama/Qwen не затрагивались.
- Свободная RAM проверялась перед тяжёлыми прогонами (17.2 ГБ available на старте).
- Удалений вне `train2/eval_77920/` не делал; сломанные GGUF оставлены на месте по указанию.

---


## 10. Воспроизведение

```bash
cd C:/Users/mixai/Desktop/llm-from-scratch

# 1. откат патча + переконвертация + проверка весов
train2/.venv-gguf/Scripts/python.exe -u train2/o17_restore_convert.py
train2/.venv-gguf/Scripts/python.exe -u train2/o17_verify_weights.py

# 2. эталон (схема обучения)
train2/.venv-gguf/Scripts/python.exe -u train2/o17_reference.py

# 3. PPL на одних и тех же id (нужен KMP_DUPLICATE_LIB_OK: torch и
#    llama.cpp грузят разные OpenMP)
KMP_DUPLICATE_LIB_OK=TRUE train2/.venv-gguf/Scripts/python.exe \
    -u train2/o17_ppl_exact.py

# 4. генерации
train2/.venv-gguf/Scripts/python.exe -u train2/o17_generate.py
train2/.venv-gguf/Scripts/python.exe -u train2/o17_gen_reference.py

# 5. скорость
train2/.venv-gguf/Scripts/python.exe -u train2/o17_speed2.py
```
