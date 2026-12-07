# Аудит кода AI.Next — Gemini 4 Neon

Дата: 2026-12-06.
Режим: только чтение (исходный код проекта не изменялся).
Охват: `app.py`, `app_next.py`, `config.py`, `state.py`, `libcore.py`, `libdatas.py`, `libgraphs.py`, `pipeline.py`, `layout.py`, `callbacks.py`, `markers_store.py`, `collect_markers.py`, `analyze_markers.py`, `assets/*.js`, выборочная сверка с `tests/`.

---

## 1. Ошибки логики: данные матрицы, волновые функции, прогнозная вероятность и статистика

### N1. [Критический] Сдвиг 0-based vs 1-based для `track` в `analyze_markers.py`

В БД (`matrix_markers.track` и `matrix_tracks.track`) номера треков хранятся **0-based** (`0 .. max_nums - 1`):
- `libdatas.py:375, 408`: `for tr in range(tracks_num): ... MarkerOccurrence(track=tr, ...)`
- `markers_store.py:321`: сохраняет `int(occ.track)` без сдвига.
- `markers_store.py:426-433`: `for track, chance in enumerate(core.chances): ... int(win_track == track + 1)` — `is_winner` сравнивает `track + 1` с 1-based `win_track`.

Однако в `analyze_markers.py:111-120, 134` колонка `df["track"]` (полученная из `mm.track`) трактуется как **1-based** (`1 .. max_nums`):
- `lo = np.where(sorted_flag, df["order_index"] + 1, 1)` и `hi = ...` — границы 1-based.
- `df["in_range"] = (df["track"] >= lo) & (df["track"] <= hi)` — сравнивает 0-based `track` с 1-based `[lo, hi]`.
- `index = tracks[positions] - 1` (`analyze_markers.py:134`) — вычитает `1` из уже 0-based индекса.
- Та же ошибка в `pair_table` (`analyze_markers.py:261-267`: `if lo <= track <= hi`).

**Последствия:**
1. Трек `0` (число `1` в тираже) **всегда** выпадает из `in_range` (`0 < lo`), получает `win_prob = 0.0`, но при победе всё равно учитывается в `won = 1` (`analyze_markers.py:170` не фильтрует по `in_range`).
2. Для `sorted=True, order_index=0` число `1` имеет самую высокую вероятность победы (для 4×20 это `C(19,3)/C(20,4) = 20%`), но в `expected_hits` оно даёт `0%`. Любой маркер, часто встречающийся на треке `0`, получает завышенное превышение `excess` и искусственно малый `p_value`/`q_value`.
3. Все остальные треки сдвинуты на 1: трек `1` (число `2`) получает вероятность `probs[0]` (числа `1`), а невозможный для `order 1` трек `17` (число `18`) попадает в `in_range` с `probs[16]`.
4. Даже для `sorted=False` трек `0` (5% всех побед) даёт `0` в ожидание.
5. Юнит-тест `tests/test_markers_store.py:308` не поймал ошибку, потому что собрал синтетический DataFrame с 1-based `for track in range(1, 18)`.

**Исправление:** везде в `analyze_markers.py` перевести `track` в 1-based (`track_num = df["track"] + 1`) либо привести `lo`/`hi` и индексацию `probs` к 0-based (и добавить интеграционный тест через реальный `MarkerStore` + `save_core`).

---

### N2. [Критический] Математическое вырождение `diff_waves` и неработающий режим `Smart mode`

*(Примечание: с учётом истории проекта — вопрос о задуманной формуле дифференциальных волн требует решения автора; ниже зафиксирован фактический математический результат текущего кода.)*

В `libdatas.py:338-344`:
```python
next_val = np.zeros_like(passport)
next_val[:, :-1] = passport[:, 1:]
levels = passport - next_val
diff_waves = passport - levels
return levels, diff_waves
```
Алгебраически:
- `levels[:, d] = passport[:, d] - passport[:, d + 1]`
- `diff_waves[:, d] = passport[:, d] - (passport[:, d] - passport[:, d + 1]) = passport[:, d + 1] = next_val[:, d]` (и нули в последнем столбце `max_deep - 1`).

То есть `diff_waves` **не является дифференциальной волной** — это просто сдвинутый на один столбец влево `passport`.

Кроме того, в `libcore.py:145-157`:
- При `deep_mode == 0` (`Stazis`): `w1 = diff_waves[:, deep] = passport[:, deep + 1]`.
- При `deep_mode == 1` (`Deep Y`): `diff_deep = deep - 1` (при `deep > 0`), т.е. `w1 = passport[:, deep]`.
- При `deep_mode == 2` (`Smart mode`): ветка отсутствует, возвращается `deep` — режим полностью идентичен `Stazis` (`0`), хотя представлен в UI (`layout.py:422`) и в CLI (`collect_markers.py:45`).

---

### N3. [Критический] Смешение частотной и временной областей в `prepare_wave_fft_data`

В `libdatas.py:196-228`:
1. `fft_full = np.fft.fft(levels * window[:, None], axis=0)` вычисляет комплексный спектр в **частотной области** (индекс `k = 0 .. N-1` — частотный бин, причём вторая половина симметрична первой для вещественного сигнала).
2. Далее `masked = fft_y * masks`, где `masks = np.sign(levels)` — знак волны во **временной области** (индекс `x = 0 .. N-1` — номер тиража). Умножение частотного бина `k` на знак временного отсчёта `x = k` физически и математически некорректно.
3. В `libgraphs.py:249-260` массивы `fft_y[0]` и `fft_y[1]` рисуются барами на той же оси `x` (ось тиражей), что и волны `w1`/`w2`.
4. При линейном масштабировании `scaled = normalized * (wmax - wmin) + wmin` (`libdatas.py:216-220`) нулевой уровень не сохраняется: точки с `masks == 0` (где `levels == 0`) уезжают из `0` в произвольное ненулевое значение, если `fmin != 0` или `wmin != 0`. А если столбец `levels[:, c]` константен (`fmax == fmin`), то `normalized == 0`, и `scaled` заполняется константой `wmin` вместо `0`.

---

### N4. [Высокий] Логические искажения в расчёте прогнозной вероятности (`matchPrognosis`, `homoPrognosis`, `chances_for_methods`)

1. **`matchPrognosis` (`libdatas.py:358-425`):**
   - `track_chance = signs_weight / n_zones` (`libdatas.py:420`) считает долю зон, где `not (cp == cc == cn) and not (rp == rc == rn)`. При этом **все маркеры имеют одинаковый вес `+1`** независимо от их статистической ценности.
   - Трек, выпавший 1 раз в окне (`n_zones = 1`) в неконстантной точке, получает максимальный шанс `1.0`, обгоняя трек с `14 / 15 = 0.933`. Трек, не выпадавший в окне (`n_zones = 0`), получает `0.0`.
   - `deep_mode` вообще не передаётся в `matchPrognosis` — расчёт всегда идёт по `diff_waves[:, deep]`.
   - На границах окна `x = 0` и `x = matrix_size - 1` клэмп `xp = max(x - 1, 0)` и `xn = min(x + 1, len(rw) - 1)` (`libdatas.py:388-389`) дублирует граничную точку (`[c0, c0, c1]` или `[c_{n-2}, c_{n-1}, c_{n-1}]`), порождая искусственные маркеры.
2. **`homoPrognosis` (`libdatas.py:428-454`):**
   - Докстринг обещает: каждая выбранная ячейка раздаёт равные доли проходящим через неё трекам.
   - Код делает `weights += passing; total += count` — каждый проходящий трек получает `+1`, а не `1 / count`. В результате «людная» ячейка с 10 треками вносит в сумму в 10 раз больший вклад, чем «узкая» ячейка с 1 треком. Чтобы реализовать докстринг с суммой `1.0`, нужно `weights += passing / count` и нормировать на число непустых ячеек.
3. **Несовместимые масштабы в `chances_for_methods` (`pipeline.py:208-220`):**
   - `Test-Marker` возвращает вектор сырых долей в `[0, 1]` с суммой порядка `15–18` (для 20 треков).
   - `Homo's` возвращает нормированный вектор с суммой строго `1.0`.
   - `chances_for_methods` складывает их напрямую (`total += chances; total += homoPrognosis(...)`). При выборе обоих методов `Homo's` подавляется примерно в 16 раз.
4. **Неверные ячейки при `all_orders=True` (`callbacks.py:352-360, 402`):**
   - `handle_chances` передаёт в `_chances_values` ячейки только текущего ордера (`_cells_for_order(selected_cells, order + 1)`), а затем при `all_orders=True` применяет **эти же ячейки** к матрицам `sum_tracks` всех остальных ордеров, хотя `id-cell-store` хранит ячейки раздельно по ордерам.

---

### N5. [Критический] Каскад багов с состоянием `sorted` в `callbacks.py`

1. **Необратимая сортировка при загрузке (`callbacks.py:534`):**
   `handle_upload` вызывает `ld.readFileContent(contents, bool(sorted_flag))`, который сортирует `csv_arr` **до** сохранения в `FileStore`. Если пользователь загрузил файл при включённом переключателе `Sorted`, в `FileEntry.data` сохраняются уже отсортированные строки, и последующее выключение `Sorted` в `handle_recalc` (`data = np.sort(entry.data, axis=1) if sorted_flag else entry.data`, `callbacks.py:707`) не может вернуть исходный порядок.
2. **Игнорирование `sorted` в `_order_chances` и `ChancesCache` (`callbacks.py:317, 324`):**
   При включённом `All orders` функция `_order_chances` берёт `entry.data` напрямую (без сортировки) и кэширует результат по ключу `(upload_id, order, hist_back, matrix_size)` без `sorted_flag`.
3. **Игнорирование `sorted` в `handle_chances` (`callbacks.py:390-392`):**
   `window_context(entry.data, ...)` вызывается на несортированном `entry.data`, из-за чего линии победителей (`win_track`, `other_win_tracks`) на графике `Next` становятся неверными после переключения `Sorted` и смены метода/галочки `All orders`.
4. **Устаревший `file_props["sorted"]` в `handle_collect` (`callbacks.py:817, 1080`):**
   `handle_recalc` обновляет в `file_props` только `"deep"` (`file_props={**file_props, "deep": deep}`), но никогда не обновляет `"sorted"`. При нажатии кнопки сбора `handle_collect` читает `file_props.get("sorted", False)` и собирает историю с устаревшим флагом.

---

### N6. [Высокий] Сдвинутый позиционный кортеж в `handle_recalc` при потере файла

В `callbacks.py:686-689`:
```python
entry = store.get(file_props.get("upload_id"))
if entry is None:
    error_text, error_style = _error("Файл не найден, загрузите CSV заново")
    return (no_update,) * 7 + (error_text, error_style, no_update)
```
В `RECALC_OUTPUTS` (`callbacks.py:60-71`) `error_text` стоит на индексе **6**, `error_style` — на индексе **7**, `file_props` — на индексе **8**. Из-за `(no_update,) * 7`:
- `error_text` получает `no_update`;
- `error_style` получает строку `error_text` (невалидный `style` для React);
- `id-file-props-store` перезаписывается словарём `{"display": "block"}`.

Нужно заменить на `outputs(RECALC_OUTPUTS, error_text=error_text, error_style=error_style)`.

---

### N7. [Средний] Ошибка границы цикла в `collect_markers.py` при `hist_from < hist_to`

В `collect_markers.py:103-105`:
```python
step = -1 if hist_from >= hist_to else 1
for hist_back in range(hist_from, hist_to - 1, step):
```
- При `hist_from >= hist_to` (например `3 .. 1`): `step = -1`, `range(3, 0, -1)` даёт `[3, 2, 1]` — работает корректно.
- При `hist_from < hist_to` (например `1 .. 10`): `step = 1`, `range(1, 9, 1)` даёт `[1..8]` — теряются две последние глубины (`9` и `10`), а при `hist_from=1, hist_to=2` цикл не выполняется вовсе.

**Исправление:** `range(hist_from, hist_to + step, step)`.

---

### N8. [Средний] Отрицательная координата `x = -1` в `extract_track_xy`

В `libdatas.py:281-297`: если трек выпал в первой строке окна (`idx[0] == 0`), то `x = [0, 0, ...]`, и на итерации `i = 1` выполняется `new_x.append(int(x[i]) - 1)` → `-1`. Полилиния трека уходит влево за пределы матрицы `[0, matrix_size - 1]`.

---

### N9. [Низкий / UX] Мелкие логические и интерфейсные дефекты

- **`set_diff_mode` не обновляет график (`callbacks.py:1331-1341`):** меню `Stazis / Deep Y / Smart` меняет `id-file-props-store` и иконку, но `id-file-props-store` в `recalc_matrix` подключён как `State`, а не `Input` — волны не перерисовываются до ручного Recalc.
- **Жёсткий предел `max=20` для `id-markov-deep` (`layout.py:373`):** при больших окнах реальная глубина превышает 20, но `NumberInput` не позволяет ввести значение выше 20 (при клике по матрице значение может превысить `max`).
- **`toggle_foot_drawer` (`callbacks.py:1383-1386`):** заменяет иконку кнопки в шапке (`majesticons:table-line`) на шеврон (`tabler:chevron-up/down`).
- **Две разные метрики под одним именем `freq_class`:** в `matrix_tracks` (`markers_store.py:434`) это класс по среднему циклу `matrix_size / track_len` (`track_freq_class`), а в `prognosis_v2` (`pipeline.py:186`) — класс по интервалу с последнего выпадения `gap` (`gap_freq_class`).
- **Несовпадение верхнего предела `hist_back`:** `handle_prognosis` останавливается на `rows - m_size` (`callbacks.py:456`), а `collect_markers` идёт до `rows - 2` с уменьшающимся `m_size` (`collect_markers.py:106-110`).

---

## 2. Оптимизация вычислений

1. **Пакетный сбор `collect_markers.py:123` делает огромный объём лишней работы:**
   На каждую матрицу вызывается полный `pipeline.compute_core`, который считает `prepare_wave_fft_data` (FFT + `log2` + нормировка по всем глубинам), полилинии `tracks_points`, матрицу `heatmap_leaps`, `matrix_h` и `pd.DataFrame` (`mr_table`) — ни один из этих артефактов не сохраняется в SQLite. Выделение лёгкого пути (только `calcAllTracks` → `calcPassport` → `calcWavesForDeepLevels` → `matchPrognosis` без DataFrame) кратно ускорит сбор.
2. **Транзакции SQLite в `markers_store.py:289, 399`:**
   `commit()` вызывается на каждый новый маркер в `resolve()` и на каждую матрицу в `save_matrix()`. При сборе 1000 матриц это >1000 отдельных fsync-транзакций (и без `PRAGMA journal_mode = WAL`). Батч-транзакция на прогон и `WAL` ускорят запись на порядок.
3. **Лишние вычисления в `pipeline.compute_chances` (`pipeline.py:108-115`):**
   Вызывает `extract_all_tracks` (строит полные полилинии `new_x, new_y`) и `calcLeapPoints` (выделяет и транспонирует `heatmap_leaps`) только ради `leaps_zones`, хотя `leaps_zones` — это просто `[np.flatnonzero(mark_tracks[:, tr]) for tr in range(max_nums)]`. Также `matchPrognosis` строит `mr_list`, `occurrences` и `pd.DataFrame`, которые сразу выбрасываются.
4. **Повторная сортировка, хэширование и запись в БД на каждый `recalc` (`callbacks.py:486, 707, 768-779`):**
   - `np.sort(entry.data, axis=1)` сортирует весь архив на каждый `recalc`, хотя нужен только срез `h_back : h_back + m_size` (или однократное кэширование отсортированной копии в `FileEntry`).
   - `archive_digest(data)` считает SHA-256 всего массива на каждый `recalc` и `_prognosis_window` — достаточно вычислить один раз при создании `FileEntry`.
   - `marker_store.save_core(...)` вызывается даже при попадании `core` в `calc_cache`.
5. **Узкие места в `analyze_markers.py` и `handle_history` (`callbacks.py:974`):**
   - `load_occurrences` всегда выгружает из SQLite всю таблицу вхождений, даже при фильтре по одному `order_value`.
   - `_add_range` и `_per_matrix_stats` пересчитываются повторно в `marker_table`, `depth_table`, `deep_table`, `holdout_table`, `cross_order_table`, `robustness_table`.
   - `pair_table` (`analyze_markers.py:245-252`) и `deep_table` (`analyze_markers.py:341-344`) используют `iterrows()` и `groupby().apply(set)`.
6. **Микрооптимизации в `libdatas.py`:**
   - В `matchPrognosis` (`libdatas.py:395-398`) на каждую зону создаются 3 новых numpy-массива (`c_data`, `r_data`, `mr`) и `tobytes()`.
   - В `extract_track_xy` и `calcLeapPoints` — вложенные Python-циклы, легко заменяемые векторизацией (`np.repeat` / `np.concatenate`).

---

## 3. Оптимизация отрисовки графиков и фронтенда

1. **Каскад лишних перерисовок в графе callback'ов (`callbacks.py:1243-1305`):**
   - При изменении `order`, `hist_back`, `matrix_size`, `sorted`: `recalc_matrix` строит и отправляет `id-chances`, одновременно обновляя `id-calc-store` и `id-cell-store`. Следом срабатывает `update_chances` (подписан на `id-calc-store`, `id-cell-store`, `id-order-select`) и **второй раз** строит и отправляет `id-chances`.
   - При смене трека (`id-track-select`): `recalc_matrix` обновляет `id-calc-store` и `id-cell-store`, что запускает `update_chances` **и** `update_prognosis`, хотя ни один из этих графиков не зависит от выбранного трека.
   - `update_prognosis` подписан на `id-calc-store` и `id-file-props-store` (`callbacks.py:1281-1282`), из-за чего весь график `Prognosis Analysis` (до 40 трейсов: 20 bar + 20 scatter) перестраивается и пересылается при любом клике по глубине, смене трека или `deep_mode`.
2. **Шторм серверных callback'ов при перетаскивании сплиттера (`assets/splitter.js:55-60`):**
   Обработчик `mousemove` вызывает `window.dash_clientside.set_props("id-slider-balance", { value: clamped })` на каждый пиксель движения мыши, что отправляет десятки HTTP-запросов в секунду к `recalc_matrix`. Нужен `throttle`/применение по `mouseup` либо clientside `Plotly.relayout` во время перетаскивания.
3. **Неотключаемый `MutationObserver` на весь документ (`assets/cell_select.js:72-75`):**
   `new MutationObserver(schedule).observe(document.documentElement, { childList: true, subtree: true })` остаётся активным навсегда и планирует `requestAnimationFrame → scan()` на любую мутацию DOM во всём приложении.
4. **Двойной проход и сортировка в `drawPrognosisChart` (`libgraphs.py:527-566`):**
   `series[series["order"] == order].sort_values("hist_back")` выполняется дважды для каждого ордера (отдельно для баров и для линий) вместо одного `series.sort_values("hist_back").groupby("order")`.
5. **Тяжёлый SVG-рендер волн и декораций (`libgraphs.py:172-196, 261-280`):**
   Для волн используется `go.Scatter(..., mode="lines+markers", line=dict(shape="spline"), fill="tozeroy")`, а для зон перехода — `2 * N` `shapes` и `N` `annotations`. На больших окнах (`matrix_size >= 500`) SVG-отрисовка сплайнов и десятков аннотаций заметно тормозит браузер.
6. **Мелкие издержки в `libgraphs.py`:**
   - `matrix_traces` (`libgraphs.py:781-783`) на каждую полную пересборку заново ищет `~np.isnan(leaps)` и `np.nanmax(leaps)`.
   - `createCombinedSubplot` (`libgraphs.py:882`) делает дополнительный обход `fig.update_traces(xaxis=LEAPS_XAXIS, selector=dict(uid="leaps"))` вместо задания оси при создании трейса.
   - В `drawChancesBar` (`libgraphs.py:368`) `tickvals = list(range(max_num + 1))` включает лишний тик `0` (треки начинаются с `1`).

---

## 4. Рефакторинг кода и архитектура

1. **Декомпозиция `callbacks.py` (1478 строк):**
   Смешаны бизнес-логика (`window_context`, `_chances_values`, `_prognosis_window`), управление состоянием ячеек, сборка `Patch` и регистрация Dash-callback'ов. Имеет смысл вынести чистые обработчики и сборщики патчей в отдельные модули, сохранив реэкспорты для тестов.
2. **Дублирование в `state.py` и отсутствие потокобезопасности:**
   - 4 практически одинаковых LRU-класса (`FileStore`, `HistoryCache`, `ChancesCache`, `PrognosisCache`) + `CalcCache` повторяют логику `OrderedDict`/`move_to_end`/`popitem`. Достаточно одного обобщённого `LRUCache[K, V]`.
   - В отличие от `MarkerStore` (где есть `threading.RLock`), ни один кэш в `state.py` не защищён блокировкой, хотя Flask/Dash обрабатывает запросы многопоточно (`OrderedDict.move_to_end` / `popitem` при конкурентном доступе может привести к `RuntimeError` или повреждению кэша).
3. **Статический `app.layout` и вытеснение стартового файла (`app.py:36-44, 170`):**
   `create_app()` фиксирует стартовый `upload_id` в статическом `app.layout`, а `FileStore` имеет `max_items=4`. После 4 загрузок CSV стартовый `upload_id` вытесняется из `FileStore`, и любая новая открытая вкладка браузера получает «Файл не найден, загрузите CSV заново» (что вдобавок активирует баг N6).
4. **Дублирование кода и констант:**
   - `app.py` дублирует логику `window_context` и `_prognosis_window` из `callbacks.py`.
   - `PROGNOSIS_COLUMNS` продублирована в `pipeline.py:118` и `markers_store.py:20`.
   - `_track_patch`, `_deep_patch`, `_cell_patch` (`callbacks.py:151-207, 284-305`) дублируют сборку `subplot_domains` + `combined_shapes_annotations`.
   - `modebar=dict(remove=[...])` продублирован 4 раза в `libgraphs.py` (`382, 434, 480, 660`).
   - `_load_csv_as_array` (`libdatas.py:47-65`) дублирует `_parse_numeric_csv` при заданном `delimiter`.
5. **Чистота API и мёртвый код:**
   - Смешение `camelCase` и `snake_case` в `libdatas.py` и `libgraphs.py`; затенение встроенной функции `sorted` как имени параметра (`libdatas.py:68, 161`).
   - Неиспользуемые параметры: `track_num` и `hist_back` в `setTrackList` (`libdatas.py:114`), `max_deep` в `calcWavesForDeepLevels` (`libdatas.py:338`), `track_num` в `createCombinedSubplot` (`libgraphs.py:852`), `triggered_id` в `handle_toggle_section` (`callbacks.py:924`), `cancel_clicks` в `handle_clear_db` (`callbacks.py:1096`).
   - Неиспользуемые ветки `hamming`/`hann`/`gaussian` в `get_fft_window` (`libdatas.py:185-193`).
   - Legacy-обёртки `drawDeepLevelWaves` и `drawMatrix` (`libgraphs.py`) используются только в тестах.

---

## 5. Сравнение с аудитом DeepSeek (`docs/audit_deepseek41.md`) и разбор аргументов

### 5.1. Построчная проверка утверждений DeepSeek

| ID (DeepSeek) | Утверждение DeepSeek | Вердикт | Аргументация по коду |
|---|---|---|---|
| **A1** | `calcWavesMinMax` уже исправлен, `research.md` §4.3 устарел | **Подтверждено** | `libcore.py:166-168` использует `w1[:, diff_deep]` и `w2[:, deep]`. |
| **A2** | В `matchPrognosis` `deep` берётся по номеру зоны, а не по глубине трека | **Неточно** | В `calcAllTracks` на каждом тираже трек прибавляет ровно `+1`, поэтому глубина трека на `k`-й зоне **действительно равна `k`** (`1, 2, ..., n_zones`). Реальная проблема в том, что `signs_weight / n_zones` не различает маркеры и даёт перевес коротким трекам (`1/1 > 14/15`), `deep_mode` игнорируется, а `diff_waves` вырожден (N2, N4). |
| **A3** | В `compute_prognosis_series` `track_len` занижен на 1; нужно `cumulative[end] - cumulative[hist_back - 2]` | **Опровергнуто (опасная ошибка)** | Окно матрицы — строки `hist_back .. end` (включительно). Строка `hist_back - 1` — это **тираж-победитель** (будущее событие), она **не входит** в окно! Сумма по `hist_back .. end` равна `cumulative[end] - cumulative[hist_back - 1]`. В примере из `tests/test_pipeline.py:113` для `[1, 1, 3, 1, 5, 7]`, `hist_back=1, m_size=3` окно — `[1, 3, 1]` (строки 1, 2, 3), где `1` встречается **2 раза**, а не 3. Исправление DeepSeek внесло бы **утечку данных из будущего** (data leakage). Кроме того, `compute_prognosis_series` пишет в `prognosis_v2`, а не в `matrix_tracks.max_deep` (`markers_store.py:427` берёт `core.track_max_deep`). |
| **A4** | `range(3, 0, -1)` даёт `3, 2`, теряется глубина `1` | **Ошибочный диагноз (фикс случайно полезен)** | В Python `list(range(3, 0, -1))` == `[3, 2, 1]` — глубина `1` **не теряется**, и `hist_from >= hist_to` работает исправно. Реальный баг — при **`hist_from < hist_to`** (`step = 1`, `range(1, 3-1, 1)` = `[1]`, теряются 2 последних элемента). Замена на `hist_to + step` чинит именно обратный случай (N7). |
| **A5** | `handle_prognosis`: `len(stored) >= expected` ломается при `collect --stride 5` и дублях | **Частично опровергнуто** | `collect --stride` пишет в `matrices`, а `handle_prognosis` читает из `prognosis_v2`, которая всегда заполняется целиком с шагом 1 (`save_prognosis`). Дубли по ордерам невозможны из-за `PRIMARY KEY (archive, archive_hash, matrix_size, sorted, hist_back, order_index)` (`markers_store.py:124`). Проверка множества `hist_back` всё равно аккуратнее, но исходная мотивация DeepSeek неверна. |
| **A6** | `homoPrognosis`: нормировка не соответствует докстрингу; фикс `weights / len(selected_cells)` | **Диагноз верен, фикс неверен** | Расхождение с докстрингом действительно есть (N4). Но предложенный DeepSeek фикс `weights / len(selected_cells)` при `weights += passing` **не даёт сумму 1** (сумма будет равна среднему числу треков в ячейке). Правильно: `weights += passing / count` и делить на число непустых ячеек. |
| **A7** | `calcWavesMinMax` использует Python `min`/`max` на numpy-скалярах | **Не является багом** | Это микродеталь (~200 нс на 2 скаляра), не имеющая отношения к «ошибкам логики». |
| **A8** | Клэмп `xp`/`xn` в `matchPrognosis` дублирует крайнее значение | **Подтверждено** | Верно (причём не только для последней зоны `xn == x`, но и для `x == 0`, где `xp == x`). |
| **A9** | Разные верхние границы `hist_back`: `rows - m_size` vs `rows - 2` | **Подтверждено** | Верно (`callbacks.py:456` vs `collect_markers.py:106`). |
| **B1** | `calcPassport`: заменить `arange*max_deep + matrix` на `(row*max_deep + value).ravel()` или `np.add.at` | **Опровергнуто** | В `libdatas.py:332-333` уже используется именно `np.bincount` по `ravel()`, а `np.add.at` в NumPy медленнее `np.bincount`. |
| **B2–B5, B7** | Векторизация циклов, `iterrows`, SQL-фильтр в `handle_history` | **Подтверждено** | Все пункты валидны (с учётом того, что в B4 главный выигрыш — не строить DataFrame в `compute_chances` и `collect_markers`). |
| **B6** | `markers_store.resolve`: `INSERT ... RETURNING id` вместо `SELECT MAX(id)+1` | **Частично верно** | Из-за колонки `name = f"M{id - 1}"` с `NOT NULL UNIQUE` одного `INSERT ... RETURNING id` недостаточно (нужен либо счётчик в памяти под `_lock`, либо пересмотр схемы `name`). |
| **B8** | Добавить `sorted` в ключ `ChancesCache` | **Неполно** | Верно, но DeepSeek не заметил, что `_order_chances` вообще **не сортирует** `entry.data` при `sorted=True`, а `handle_upload` сортирует `entry.data` необратимо (N5). |
| **B9** | `compute_core`: `matrix_f` считается всегда, даже если не рисуется | **Опровергнуто (галлюцинация)** | `pipeline.py:66-70`: `matrix_f = ld.calcInverseMatrix(...) if calc_f else []` — уже считается лениво только при `calc_f=True`. |
| **B10** | `prepare_wave_fft_data` считает FFT по всем глубинам | **Частично верно** | Для интерактивного UI предрасчёт всех ~20 глубин за 1 вызов FFT оправдан (мгновенный `_deep_patch`), но для `collect_markers.py` расчёт FFT полностью лишний. |
| **C1–C5** | Мелкие оптимизации `libgraphs.py` и `_*_patch` | **Подтверждено** | Валидные локальные улучшения, но самые тяжёлые проблемы отрисовки (каскад callback'ов, `splitter.js`, `cell_select.js`) не затронуты. |
| **D1–D3, D5, D7, D8** | Рефакторинг `callbacks.py`, `state.py`, `_load_csv_as_array`, legacy-обёртки, `_cellCount` | **Подтверждено** | Валидно (уточнение по D2: в `state.py` 4 однотипных LRU-класса + `CalcCache`, а не 3). |
| **D4** | `chancesToPercentes`: убрать `round(1000 - floors.sum())` | **Спорно** | Это стандартный метод наибольшего остатка (Гамильтона); `round` защищает от дрейфа float (`999.9999999999999`). Убирать `round` нельзя; максимум — добавить `kind="stable"` в `argsort`. |
| **D6** | `calcInverseMatrix` якобы заново строит one-hot вместо `calcAllTracks` | **Опровергнуто (галлюцинация)** | `libdatas.py:466` **уже** вызывает `_, arr_matrix_f = calcAllTracks(input_arr, matrix_size, max_nums)`. |

---

### 5.2. Что DeepSeek пропустил (критические находки нашего аудита)

1. **N1 (`analyze_markers.py:111-134, 263-267`):** критический баг 0-based vs 1-based для `track`, который исключает трек `0` (число `1`) из нулевой модели и искажает всю статистику благоприятности маркеров (особенно в `sorted`).
2. **N2 (`libdatas.py:338-344`, `libcore.py:145-157`):** алгебраическое вырождение `diff_waves == next_val` и отсутствие реализации `Smart mode` (`deep_mode == 2`).
3. **N3 (`libdatas.py:196-228`):** смешение частотной и временной областей в `prepare_wave_fft_data` и сдвиг нуля при нормировке.
4. **N5 (`callbacks.py:324, 390, 534, 817, 1080`):** необратимая сортировка `entry.data` при загрузке, несортированные данные в `_order_chances`/`handle_chances`, устаревший `file_props["sorted"]` в `handle_collect`.
5. **N6 (`callbacks.py:689`):** сдвинутый кортеж возврата при отсутствии файла, ломающий `error_style` и перезаписывающий `id-file-props-store`.
6. **N4 (`pipeline.py:208-220`, `callbacks.py:352-360`):** несовместимость масштабов `Test-Marker` и `Homo's` (~16:1) и применение ячеек текущего ордера ко всем ордерам при `all_orders=True`.
7. **N8 (`libdatas.py:294`):** выход полилинии трека в `x = -1` при выпадении на строке `0`.
8. **Производительность и фронтенд:** каскад лишних перерисовок `id-chances` и `id-prognosis` (`callbacks.py:1243-1305`), шторм `mousemove` в `assets/splitter.js:55-60`, неотключаемый `MutationObserver` в `assets/cell_select.js:72-75`, лишний `compute_core` (с FFT и DataFrame) и поштучные `commit()` в `collect_markers.py` / `markers_store.py`, отсутствие потокобезопасности в `state.py` и проблема статического `app.layout` с `FileStore(max_items=4)`.

---

### 5.3. Итоговая оценка аудита DeepSeek

Аудит `docs/audit_deepseek41.md` поверхностно затронул структуру (D1–D3, B5, C2) и пару реальных несоответствий (A1, A6, A9), но содержит **серьёзные фактические ошибки** (ложный баг A3 с риском data leakage, неверная арифметика `range` в A4, неверная формула фикса в A6, галлюцинации B9 и D6 о коде, который уже написан иначе) и **пропустил главные логические и архитектурные дефекты проекта** (N1, N2, N3, N5, N6, фронтенд-узкие места и каскад callback'ов). Использовать план работ из §7 `audit_deepseek41.md` напрямую без фильтрации опасно — правки по A3 и A6 сломали бы корректные вычисления.
