# Контракт измерений AI.Next

Версия: 1.0 (2026-12-11).
Статус: v1.0, обязателен для DB v4 и всех динамических экспериментов.
Область: определения, границы данных, метрики, хранение, протокол проверки.
Не является: техническим заданием на код и не отменяет `research.md`.

Реализация 2026-12-11: схема v4 и методы записи/чтения плотного ряда уже
в `MarkerStore`; расчёт признаков и плотный сборщик — следующий этап.

Связанные документы:

- `research.md` — рамка метода, §4.2 «Грабли», §15.1 «Хранение v4»,
  §16.11 «Этап 10 — динамика»;
- `docs/audit_qwen4.md` — аудит текущей реализации, P0-дефекты;
- `docs/dense_dynamics_experiment.md` — дизайн первого плотного
  эксперимента.

---

## 0. Зачем этот контракт

Проект уже один раз потерял контроль над числами не из-за математики волн,
а из-за границ: 1-based/0-based, чётность трека/глубины, `deep_mode` в
шансах, stale `Sorted`, кэш History, `stride=1` по умолчанию. Каждая граница
по отдельности выглядела мелочью, вместе они дали разные ответы на один
вопрос.

Контракт фиксирует один набор определений **до** эксперимента. Если
определение меняется, это новая версия контракта и новый эксперимент, а не
тихая правка старого результата.

---

## 1. Данные и координаты

### 1.1. Архив

- `N` — число строк архива (тиражей), `O` — число ордеров, `K` — максимум
  номера (`max_nums`).
- Строка `0` — **самый свежий** тираж; история уходит вниз по файлу.
- Значения в строке — номера треков `1..K`, без нулей и пропусков.
- Архив — единственный источник истины. БД хранит производные срезы и
  признаки, но не заменяет CSV.

### 1.2. Окно и горизонт

- `W` — длина окна матрицы в тиражах (`matrix_size`).
- `x` — `hist_back`, начало окна; `x` 1-based.
- История матрицы: строки `x .. x + W - 1`.
- Ближайший исход: строка `x - 1`; это `winner_1`.
- Исходы на горизонте `h`: строки `x - 1, x - 2, ..., x - h`.
- Допустимые `x`: `h + 1 <= x` и `x + W - 1 <= N - 1`.
- `winner_h` — номер трека из строки `x - h`, 1-based.

Ориентация не переворачивается: «вперёд» — это `x - 1`, а не `x + 1`.
Именно так уже работает `winnerTrack`; это не обсуждается в каждом
эксперименте.

### 1.3. Номера треков

- На границе БД, CSV, UI, CLI, отчётов — **1-based** (`1..K`).
- Внутри numpy-массивов — **0-based** (`0..K-1`).
- Преобразование делается один раз в одной функции; смешанные сравнения
  запрещены.
- Любая функция, принимающая `winner_track`, документирует, 1-based она
  или 0-based. `argsort` всегда 0-based.

---

## 2. Определения шансов и комочка

### 2.1. Шансы

- `test_score` — сырой вес Test-Marker: доля зон трека, где оба окна
  непостоянны.
- `homo_score` — сырые доли `homoPrognosis` по выбранным ячейкам.
- `score` — сумма выбранных методов после нормировки каждого метода на
  единичную сумму.
- `p` — проценты для отображения; **для расчётов используются сырые
  `score`, а не округлённые до 0.1 % значения**. Округление создаёт ties и
  убивает энтропию/отрыв лидера.

### 2.2. Комочек

- `comochek = {track: score[track] > 0}`.
- `comochek_size = |comochek|`; выводится всегда.
- `top_m` — до `m` треков из комочка с наибольшим `score`; если
  `comochek_size < m`, `top_m = comochek` и **никакого добирания нулями**.
- Ties разрешаются детерминированно: `score desc`, затем `track asc`.
  Число ties фиксируется отдельным полем.
- Если нужен «top-11 с заполнением» как отдельная бюджетная метрика, она
  называется `top_budget_11` и не называется комочком.

### 2.3. Hit

- `hit(x, h, m) = 1`, если `winner_h` имеет `score > 0` **и** входит в
  `top_m(x)`.
- Победитель с нулевым шансом не может быть hit, даже если `argsort`
  поставил его в top-m из-за ties.
- Для h > 1 используются:
  - `coverage_h = |{winner_1..winner_h} ∩ top_m| / h`;
  - `hit_any_h = 1`, если хотя бы один из h победителей в `top_m`;
  - `mean_rank_h` — средний 1-based ранг победителей в `score`.
- Базовая линия для coverage — `comochek_size / K` на каждом x, а не
  фиксированные 11/20.

### 2.4. Упорядоченность

- `entropy(x) = -Σ p_i log p_i / log K`, где `p_i = score_i / Σ score`;
  `0 log 0 = 0`; при нулевой сумме — `null`, не 0.
- `herfindahl(x) = Σ p_i²`.
- `top1_share`, `top3_share`, `top5_share` — доли суммы score.
- `orderliness_pred(x) = 1 - entropy(x)` (или `herfindahl`; выбрать одну
  основную до эксперимента).
- `orderliness_real(x, h)` — по следующим h исходам: `coverage_h` или
  `1 - mean_rank_h / K`; основная формула фиксируется в дизайне
  эксперимента. Это **не** top-11 hit.
- `leader_gap(x)` — разница между лучшим и лучшим **отличным**
  положительным score; при равенстве — 0 и флаг `tie=1`.

### 2.5. Мутация и зона

- **Мутация** — обнаруженная смена уровня/состава признаков в ряду `x`,
  а не отдельный тираж. Метод, параметры и версия фиксируются в `runs`.
- `M` — окно последних мутаций (50, 100 или 200), используемое как
  локальная база «относительной упорядоченности». Если мутаций меньше M,
  используется расширяющееся окно; фактическое число пишется в результат.
- **Зона благоприятности** — эпизод, где `orderliness_pred` выше
  зафиксированного порога не менее `min_duration` подряд. Вход/выход —
  первый/последний x эпизода.
- `zone_entry`, `zone_exit`, `zone_age`, `zone_survival` — отдельные
  признаки/цели, не смешиваются с hit.

---

## 3. Выборка и независимость

### 3.1. Два контура

| Контур | Шаг | Назначение | Что можно утверждать |
|---|---|---|---|
| Динамика | `x=1` | увидеть фазу, циклы, change points, вход/выход в зону | описательные и предрегистрированные эффекты с поправкой на автокорреляцию |
| Подтверждение | якоря с зазором или block CV | независимая проверка | статистические утверждения |

### 3.2. Псевдорепликация

- Соседние окна делят `W-1` строк; это не независимые наблюдения.
- Для оконных уровневых статистик эффективный размер выборки порядка
  `N / W`; для 7001 строки и W=240 это ~29. Указывать это в каждом отчёте.
- Нельзя считать 7000 перекрывающихся окон 7000 независимыми испытаниями.
- Нельзя делать вывод «сигнал/нет сигнала» по in-sample покрытию без
  блочной нулевой модели.

### 3.3. Якоря и зазор

- Якорь — `x`, выбранный до просмотра результатов (детерминированная сетка
  или хеш), с зазором не меньше `W + h` между якорями.
- Обучение/калибровка/тест разделяются по времени, а не случайно.
- Для walk-forward: на каждом шаге модель видит только `x' > x` (более
  старые строки) и исходы, доступные к этому моменту; зазор `W + h`
  запрещает пересечение окон обучения и теста.

---

## 4. Метрики и нулевая модель

### 4.1. Основные метрики динамики

1. `coverage_h` и `hit_any_h` для `h = 1,2,3`, `m = 5` (основная) и
   `m = 11` (чувствительность).
2. `orderliness_real` и калибровка `orderliness_pred`:
   - корреляция Спирмена;
   - доля попаданий в квартиль;
   - Brier/log loss для бинарного «зона активна/нет».
3. Зона: precision/recall входа, lead time до концентрированного исхода,
   survival/exit.
4. `mean_rank_h` — дополнительно; не заменяет coverage.

### 4.2. Базовая линия

- равномерная: `m / K`;
- глобальная частотность треков;
- статический комочек (текущий метод) на том же x;
- persistence: `top_m(x) = top_m(x-1)`;
- `orderliness_pred = orderliness_pred(x-1)`.

### 4.3. Нуль

- Stationary/block bootstrap по времени, сохраняющий автокорреляцию и
  маргинальное распределение победителей.
- Длина блока фиксируется до результата: `B ∈ {W, 2W, 480, 960}`;
  основная — `B=2W`, остальные — чувствительность.
- Для проверки зон/мутаций нуль должен сохранять локальную структуру
  признаков; iid-перемешивание запрещено.
- Результат — конверт (среднее, p05/p95), а не p-value.
- Если нуль разрушает гипотетическую структуру (например, блок 240 режет
  цикл 20), он не является честным нулём для этой гипотезы.

---

## 5. Хранение: DB v4

### 5.1. Принцип

Хранить **ряд признаков**, а не полный словарь вхождений на каждом x.
Точный маркер — линза для якоря/кластера, не единица динамики.

Переходный компромисс 2026-12-11: legacy-таблицы `matrices`,
`matrix_markers`, `matrix_tracks` пока сохранены для статического UI и
старого пакета. Плотный динамический путь v4 их **не пишет**; после
перевода History/анализа на `matrix_state` их можно удалить.

### 5.2. Таблицы

| Таблица | Содержимое | Ключ |
|---|---|---|
| `runs` | архив, hash, W, шаг, версия признаков, параметры, статус | `id` |
| `matrix_state` | один x: `order`, `hist_back`, `W`, признаки, `state_hash` | `(run_id, order, hist_back, W)` |
| `targets` | исходы `winner_1..winner_h` для оценки | `(run_id, order, hist_back, h)` |
| `mutations` | change points: x, признак, delta, метод, версия | `(run_id, order, x)` |
| `zones` | вход/выход/длительность/амплитуда | `(run_id, order, entry_x)` |
| `anchors` | независимые x для подтверждения | `(run_id, order, x)` |
| `clusters` | эпизоды семей (если нужны) | `(run_id, order, onset_x)` |
| `feature_catalog` | имя, формула, версия, единица | `name` |

### 5.3. Что не хранить

- `matrix_markers` для каждого x — запрещено; это и есть распухание
  словаря.
- `matrix_tracks` для каждого x — запрещено; достаточно `matrix_state`.
- `is_winner`, `repeated`, `freq_class`, `deep_parity` как поля признаков —
  запрещено: это производные/будущие величины.
- Полный словарь `markers` глобально — не обязателен; допустим только для
  якорей/кластеров и с ограничением.
- `chances` можно хранить как `BLOB float32[K]` в `matrix_state`, если это
  нужно для recurrence; это не словарь маркеров.
- `targets` хранится отдельно и **никогда** не соединяется с признаками
  при обучении; только при оценке после прогноза.

### 5.4. Происхождение

- `archive_hash` — единственный ключ содержимого; имя файла — только
  отображение.
- `run_id` обязателен для пакетных матриц; UI-снимки не попадают в
  динамический ряд.
- `save_core`/UI не должны перезаписывать `run_id` пакетной матрицы
  (`COALESCE`).
- Кэш History/шансов инвалидируется по монотонной `data_revision`.

### 5.5. Черновик DDL (не выполнять до утверждения)

```sql
PRAGMA user_version = 4;

CREATE TABLE runs (
    id INTEGER PRIMARY KEY,
    archive_hash TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    matrix_size INTEGER NOT NULL,
    stride INTEGER NOT NULL DEFAULT 1,
    window_policy TEXT NOT NULL,          -- dense | anchors
    feature_version TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at TEXT
);

CREATE TABLE matrix_state (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    matrix_size INTEGER NOT NULL,
    entropy REAL,
    herfindahl REAL,
    top1_share REAL,
    top3_share REAL,
    top5_share REAL,
    comochek_size INTEGER NOT NULL,
    leader_gap REAL,
    tie_flag INTEGER NOT NULL DEFAULT 0,
    jaccard_1 REAL,
    jaccard_3 REAL,
    family_entropy REAL,
    top_family_share REAL,
    new_family_rate REAL,
    wave_ac1 REAL,
    wave_smoothness REAL,
    mutation_age INTEGER,
    mutation_rate_m REAL,
    relative_order_m REAL,
    state_hash TEXT NOT NULL,
    chances BLOB,                          -- float32[K], optional
    PRIMARY KEY (run_id, order_index, hist_back, matrix_size)
);

CREATE TABLE targets (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    horizon INTEGER NOT NULL,             -- 1..3
    winner_track INTEGER NOT NULL,        -- 1-based
    PRIMARY KEY (run_id, order_index, hist_back, horizon)
);

CREATE TABLE mutations (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    feature TEXT NOT NULL,
    delta REAL NOT NULL,
    method TEXT NOT NULL,
    version TEXT NOT NULL
);

CREATE TABLE zones (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    entry_hist_back INTEGER NOT NULL,
    exit_hist_back INTEGER,
    duration INTEGER NOT NULL,
    amplitude REAL,
    threshold REAL NOT NULL,
    min_duration INTEGER NOT NULL
);

CREATE TABLE anchors (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    order_index INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, order_index, hist_back)
);

CREATE TABLE feature_catalog (
    name TEXT PRIMARY KEY,
    formula TEXT NOT NULL,
    version TEXT NOT NULL,
    unit TEXT NOT NULL DEFAULT ''
);

CREATE INDEX idx_state_order_x
    ON matrix_state(run_id, order_index, hist_back);
CREATE INDEX idx_targets_order_x
    ON targets(run_id, order_index, hist_back);
CREATE INDEX idx_mutations_order_x
    ON mutations(run_id, order_index, hist_back);
```

Точные маркеры для якорей — отдельные таблицы `markers`/`anchor_markers`,
которые создаются только при необходимости. В плотном ряду их нет.

---

## 6. Протокол эксперимента

### 6.1. Режимы

- **Exploratory** — можно смотреть графики, менять признаки, искать идеи;
  результаты не объявляются доказательством.
- **Confirmatory** — параметры, признаки, горизонты, порог, нуль и метрика
  зафиксированы до запуска; результаты идут в отчёт.

### 6.2. Предрегистрация

До запуска записывается:

- W, M, m, h, набор признаков, формула `orderliness`;
- порог зоны и `min_duration`;
- метод change points и его параметры;
- разбиение/ walk-forward и зазор;
- основная метрика и правила решения;
- нуль и длины блоков;
- число ордеров и способ агрегации.

После результата параметры не меняются. Любая замена — новый эксперимент с
новой записью.

### 6.3. Множественные сравнения

- 4 ордера × 3 W × 3 h × 2 m — это много.
- Основная гипотеза фиксируется одна (например, W=240, m=5, h=2,
  все ордера раздельно); остальное — чувствительность.
- Нельзя выбирать лучший ордер/окно после просмотра и называть его
  основным.

---

## 7. Инварианты и ошибки

- Любой `winner_track` на границе — 1-based; `argsort` — 0-based.
- `hit` невозможен при `score == 0`.
- `top_m` не добивается нулями.
- `entropy` не считается по округлённым процентам.
- `leader_gap` при tie равен 0 и помечается.
- `x` и `h` проверяются на границы; окно не выходит за архив.
- `run_id`/`archive_hash`/`order`/`W` в признаках и целях совпадают.
- Нет `except Exception: return empty` в путях метрик; ошибка видна.
- Любая запись в БД увеличивает `data_revision`; кэш не может отдать
  старое.
- Golden-тесты на фиксированном архиве: ожидаемые counts, entropy,
  coverage, zone episodes; изменение только с новой версией контракта.

---

## 8. Сброс и адаптация БД

Сброс — destructive. Выполняется только по явному подтверждению.

1. Остановить приложение.
2. Сделать копию `data/markers.db` (если она нужна как свидетельство).
3. Удалить/переименовать файл; не мигрировать v3 → v4: семантика изменилась.
4. Создать БД v4 по схемам §5; `PRAGMA user_version = 4`.
5. `VACUUM`.
6. Прогнать smoke-тест: один run, один order, несколько x; проверить
   `matrix_state`, `targets` и что плотный путь не пишет `matrix_markers`.
7. Записать в `realised.md` дату, hash архива, версию контракта и результат
   smoke-теста.

Схема v4 и методы записи уже реализованы; рабочая БД остаётся v3 и будет
пересоздана при первом открытии приложения или отдельной destructive-
командой. До явного сброса старые данные не считаются частью v4-эксперимента.

---

## 9. Definition of done для инструмента

- [ ] P0 аудита исправлены: forward 1-based, surrogate `is_winner`,
      parity, stale `Sorted`, History cache.
- [ ] Контракт зафиксирован, версия и дата записаны.
- [ ] DB v4 создана с нуля; v3 не мигрирует.
- [ ] `matrix_state` считается на `x=1` и проходит golden-тест.
- [ ] `targets` отделены от признаков; future-поля не попадают в признаки.
- [ ] Нуль и block CV воспроизводимы; effective n указан.
- [ ] Один confirmatory-эксперимент проведён и записан, даже если результат
      отрицательный.
- [ ] History показывает только результаты, разрешённые контрактом.

---

## 10. Журнал изменений контракта

| Дата | Версия | Что изменено |
|---|---|---|
| 2026-12-11 | 1.0 | Первый контракт: координаты, комочек, hit, упорядоченность, DB v4, два контура, сброс |