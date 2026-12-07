# Аудит AI.Next — DeepSeek V4.1 Flash

Дата: 2026-12-06. Режим: read-only, аудит по чтению кода и сверке с
`research.md` / `realised.md`. **Ничего не изменено, тесты и ruff не
запускались** (в режиме плана запуск кода запрещён). Каждое утверждение ниже
привязано к файлу и строке; где вывод сделан из кода, а не из запуска, это
сказано явно.

Область: `libcore.py`, `libdatas.py`, `libgraphs.py`, `pipeline.py`,
`callbacks.py`, `markers_store.py`, `analyze_markers.py`, `collect_markers.py`,
`layout.py`, `state.py`, `app.py`, `tests/`.

---

## 1. Ошибки логики: данные матрицы, волны, прогноз

### A1. `calcWavesMinMax` — столбцы волн сейчас правильные, `research.md` устарел

`libcore.py:160-168`:

```python
diff_deep = matchDiffDeep(deep, deep_mode)
y_min = float(min(w1[:, diff_deep].min(), w2[:, deep].min()))
y_max = float(max(w1[:, diff_deep].max(), w2[:, deep].max()))
```

Код **исправлен** относительно того, что описано в `research.md` §4.3 как
«не исправлено» (`w1[:, deep]`, `w2[:, diff_deep]`). Проверка:
`tests/test_libcore.py:61` (`test_calc_waves_min_max_uses_diff_deep`) ожидает
`(1.0, 40.0)` для `diff_waves=[[1,10],[2,20]]`, `matrix_waves=[[3,30],[4,40]]`,
`deep=1`, `deep_mode=1` — это `w1[:,0]` и `w2[:,1]`, то есть текущая формула.

**Вывод:** дефекта в коде нет, устарел `research.md` §4.3. Править нужно
документацию, а не код.

### A2. `matchPrognosis` — глубина берётся по номеру зоны, а не по глубине трека

`libdatas.py:358-425`. Переменная `deep` инициализируется `1` и
инкрементируется на каждой зоне трека:

```python
deep = 1
for zone_pos, zone in enumerate(track_zones):
    if deep >= max_deep:
        break
    ...
    deep += 1
```

Трек с 30 зонами проверяется на глубинах `1..30`, трек с 5 зонами — только
`1..5`. Шансы треков (`signs_weight / n_zones`) считаются по разным наборам
глубин и несравнимы. Это же зафиксировано в `research.md` §4.2 («Нюанс кода»).

**Влияние:** меняет таблицу маркеров и всё, что в `markers.db`
(`matrix_markers.deep`, `matrix_tracks.chance`). Исправление меняет числа —
нужно решение автора метода.

### A3. `compute_prognosis_series` — `track_len` на 1 меньше

`pipeline.py:175-177`:

```python
track_len = cumulative[end, track_index] - cumulative[hist_back - 1, track_index]
```

`cumulative[i]` — сумма строк `0..i`. Окно матрицы — строки
`hist_back .. end = hist_back + m_size - 1`, а вычитается
`cumulative[hist_back - 1]`, то есть строка `hist_back - 1` (сам
тираж-победитель) **не входит** в разность. Правильно:
`cumulative[end] - cumulative[hist_back - 2]` при `hist_back >= 2`, иначе
`cumulative[end]`.

Подтверждение тестом: `tests/test_pipeline.py:113`
(`test_compute_prognosis_series_gap_and_class`) для данных
`[[1,2],[1,2],[3,4],[1,2],[5,6],[7,8]]`, `matrix_size=3`, `hist_back=1`
ожидает `track_len == 2`, хотя число 1 стоит в окне (строки 0, 1, 3) три раза.

**Влияние:** `track_len` уходит в `matrix_tracks.max_deep` и через
`track_freq_class` — в `freq_class` (класс частотности) в истории. Значения
в базе занижены на 1 для всех матриц с `hist_back >= 1`.

### A4. `collect_markers` — `hist_to` не включается в диапазон

`collect_markers.py:103-105`:

```python
step = -1 if hist_from >= hist_to else 1
for hist_back in range(hist_from, hist_to - 1, step):
```

`range(3, 0, -1)` даёт `3, 2` — глубина `1` теряется. При этом
`callbacks.handle_collect` (`callbacks.py:1071-1083`) передаёт `hist_to = 1`,
и текущая матрица (`hist_back = 1`) в базу не попадает. Тест
`tests/test_markers_store.py:91` (`test_collect_saves_one_matrix_per_depth`)
ожидает 3 матрицы для `(3, 1)` — по коду будет 2; это надо проверить
запуском.

**Исправление:** `range(hist_from, hist_to + step, step)`.

### A5. `handle_prognosis` — ложное «данных хватает» при `stride > 1`

`callbacks.py:496`:

```python
expected = (hist_to - hist_from + 1) * int(entry.orders or 1)
if len(stored) >= expected:
    return stored
```

Если серия собрана с шагом (`collect --stride 5`), строк в окне в 5 раз
меньше, условие не выполняется и серия пересчитывается на каждый вызов —
лишняя работа. Обратный случай хуже: если в БД лежат строки только для части
`hist_back` (например, сбор с `hist_to = 1` потерял глубину 1 по A4),
`len(stored)` может совпасть с `expected` при дублях по ордерам, и график
покажет дыры. Надёжнее проверять покрытие: множество `hist_back` в окне равно
`hist_from..hist_to`.

### A6. `homoPrognosis` — нормировка не соответствует докстрингу

`libdatas.py:428-456`. Докстринг: «каждая ячейка раздаёт равные доли
проходящим трекам». Код:

```python
weights += passing          # +1 каждому проходящему треку
total += count              # +число проходящих
...
return (weights / total).tolist()
```

Трек, прошедший две выбранные ячейки, получает вдвое больше, чем прошедший
одну, — это не «равные доли на ячейку», а «доля пропорциональна числу
ячеек». Тест `tests/test_libdatas.py:121` закрепляет текущее поведение
(`[0.2, 0.2, 0.1, 0.1, 0.1, 0.3]`). Если задумано среднее по ячейкам, нужно
`weights / len(selected_cells)` и сумма шансов = 1.

**Влияние:** метод Homo's в `chances_for_methods` складывается с
Test-Marker, поэтому масштаб Homo's меняет итоговую гистограмму.

### A7. `calcWavesMinMax` — `min()`/`max()` Python по numpy-скалярам

`libcore.py:165-166` использует встроенные `min`/`max` на numpy-скалярах
вместо `.min()`/`.max()`. На 200 точках не критично, но функция вызывается
на каждый клик и на каждую зону (`combined_shapes_annotations`).

### A8. `matchPrognosis` — `xp`/`xn` считаются от `len(rw)`, а не от зон

`libdatas.py:389-390`: `xp = max(x - 1, 0)`, `xn = min(x + 1, len(rw) - 1)`.
Корректно (окно не выходит за границы), но для последней зоны `xn == x`,
поэтому окно `[x-1, x, x]` содержит повтор. Поведение осознанное (клэмп),
стоит зафиксировать в докстринге.

### A9. `winnerTrack` и `compute_prognosis_series` — разные определения окна

`libdatas.winnerTrack` берёт строку `hist_back - 1` (тираж перед матрицей),
`compute_prognosis_series` для `hist_back` берёт `data[hist_back - 1]` как
победителя и окно `hist_back .. hist_back + m_size - 1` — согласовано.
Но `handle_prognosis` ограничивает окно `rows - m_size` (`callbacks.py:456`),
а `collect_markers` — `rows - 2` (`collect_markers.py:106`). При `hist_back`
вблизи `rows - m_size` матрица в сборе короче, чем в графике прогноза.
Разные окна — источник расхождений между графиком и базой.

---

## 2. Оптимизация вычислений

| ID | Место | Что дорого | Предложение |
|----|-------|-----------|-------------|
| B1 | `libdatas.calcPassport` | `np.arange(rows)[:,None]*max_deep + matrix` создаёт индекс `rows×cols` int64 | `np.bincount` по `(row*max_deep + value).ravel()` без промежуточной матрицы или `np.add.at` |
| B2 | `libdatas.extract_track_xy` | цикл Python по точкам перехода | векторизовать сдвиг `x`/`y` через `np.repeat` |
| B3 | `libdatas.calcLeapPoints` | двойной цикл `for tr / for px` | `np.repeat`/`np.concatenate` по всем трекам сразу |
| B4 | `libdatas.matchPrognosis` | на каждую зону `np.array([...])` и `tobytes` | срезы numpy, сравнение соседних зон без создания массивов |
| B5 | `analyze_markers.pair_table` / `deep_table` | `iterrows()` и `groupby(...).apply(set)` | `itertuples` и словари из numpy-массивов |
| B6 | `markers_store.resolve` | `SELECT MAX(id)+1` на каждый новый маркер | `INSERT ... RETURNING id` (SQLite ≥ 3.35) |
| B7 | `callbacks.handle_history` | `load_occurrences` тянет все вхождения при каждом фильтре | фильтр по `order_index` в SQL |
| B8 | `callbacks._chances_values` | при `all_orders` пересчёт всех ордеров | ключ `ChancesCache` не включает `sorted` — добавить |
| B9 | `pipeline.compute_core` | `matrix_f` считается всегда, даже если не рисуется | ленивый расчёт по `calc_f` |
| B10 | `pipeline.compute_core` | `prepare_wave_fft_data` считает FFT по всем глубинам, а рисуется одна | FFT для выбранной глубины или кэш по `deep` |

---

## 3. Оптимизация отрисовки

| ID | Место | Проблема | Предложение |
|----|-------|----------|-------------|
| C1 | `libgraphs.matrix_traces` | `~np.isnan(leaps)` и `np.nanmax` по всей матрице на каждый пересчёт | маска и `cmax` считаются в `compute_core` один раз |
| C2 | `libgraphs.drawPrognosisChart` | `series[series["order"] == order]` в двух циклах (O(n·k)) | `groupby` один раз |
| C3 | `callbacks._track_patch` / `_deep_patch` / `_cell_patch` | три почти одинаковые функции, каждая пересобирает все shapes | общий `_decorations_patch` |
| C4 | `libgraphs.drawChancesBar` | `tickvals = range(max_num + 1)` и `add_hline` в цикле | оставить (нужны разные цвета), убрать лишние тики |
| C5 | `libgraphs.createCombinedSubplot` | `fig.update_traces(xaxis=..., selector=...)` обходит все трейсы | задавать `xaxis` при создании трейса |

---

## 4. Рефакторинг

| ID | Место | Проблема | Предложение |
|----|-------|----------|-------------|
| D1 | `callbacks.py` (1478 строк) | чистые функции и регистрация в одном модуле | вынести `handle_*` в `handlers.py`, оставить реэкспорт для тестов |
| D2 | `state.py` | три LRU-класса с одинаковым кодом | базовый `_LRU` |
| D3 | `callbacks.py` | `_track_patch`/`_deep_patch`/`_cell_patch` дублируются | одна функция (см. C3) |
| D4 | `libcore.chancesToPercentes` | `np.argsort` и магия `round(1000 - floors.sum())` | детерминированный остаток, без `round` |
| D5 | `libdatas.py` | `_load_csv_as_array` дублирует `_parse_numeric_csv` при `delimiter` | один путь разбора |
| D6 | `libdatas.py` | `calcInverseMatrix` принимает `matrix_size`/`max_nums` и заново строит one-hot | переиспользовать `calcAllTracks` на `order_data[::-1]` |
| D7 | `libgraphs.py` | `drawDeepLevelWaves`/`drawMatrix` — тонкие обёртки, используются только тестами | оставить, пометить как legacy |
| D8 | `layout.py` | `_cellCount` и `mrTableData` знают про формат ячеек `list`/`str` | вынести формат в `libcore` |

---

## 5. Документация

- `research.md` §4.3: утверждение «в `calcWavesMinMax` столбцы перепутаны» —
  устарело, код исправлен (см. A1).
- `research.md` §4.2: «Нюанс кода» про `deep` по номеру зоны — актуален (A2).
- `realised.md`: нет записи о A3/A4 — значения `track_len` и диапазон сбора
  не описаны.

---

## 6. Что требует решения автора до правок

1. **A2** — менять ли глубину в `matchPrognosis` на глубину трека. Меняет
   числа в `markers.db`; старые и новые матрицы станут несравнимы.
2. **A3, A4, A6** — исправления меняют `track_len`, число собранных матриц и
   масштаб Homo's. После правки базу нужно пересобрать (кнопка «Очистить БД»
   и повторный сбор).
3. **A5, A7, A8, B*, C*, D*** — поведение не меняется, можно делать сразу.

---

## 7. Порядок работ (предложение)

1. Прогнать `pytest` и `ruff check .` — зафиксировать базовую линию
   (в режиме плана запуск был запрещён).
2. A5, A7, A8 (докстринг) + тесты.
3. B1–B10, C1–C5 — поведение не меняется, тесты должны пройти без правок.
4. D1–D8 — рефакторинг, тесты без правок.
5. A2, A3, A4, A6 — после решения автора; с записью в `realised.md` о
   необходимости пересбора базы.
6. `pytest` + `ruff` + smoke `create_app()`.
