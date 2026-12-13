# Результаты динамических экспериментов AI.Next

Дата: 2026-12-12.
Статус: описательные и предварительные проверки; не окончательный
confirmatory-отчёт.

Связанные документы:

- `docs/measurement_contract.md` — определения и запреты;
- `docs/dense_dynamics_experiment.md` — дизайн эксперимента;
- `docs/audit_qwen4.md` — аудит P0;
- `research.md` §4.2, §4.3, §15.1, §16.11;
- `realised.md` — журнал реализации.

---

## 1. Что собрано

DB v4 (`data/markers.db`, 67,7 МБ):

| Сущность | Количество |
|---|---:|
| `matrix_state` | 82 316 |
| `targets` | 246 948 |
| `mutations` | 2 866 |
| `zones` | 3 109 |
| `anchors` | 768 |
| `matrices` | 0 |
| `matrix_markers` | 0 |
| `markers` | 0 |

Плотный ряд `x=1` по четырём ордерам:

| W | Состояний |
|---|---:|
| 60 | 27 752 |
| 120 | 27 512 |
| 240 | 27 052 |

Ключевые свойства:

- точный словарь маркеров в плотном ряду не хранится;
- `matrix_state` содержит только агрегированные признаки и `chances`;
- `targets` отделены от признаков;
- точные `M#` разрешаются только для текущего anchor-окна в подсказках.

---

## 2. P0-исправления

До экспериментов исправлены дефекты аудита:

- forward: 1-based победитель, положительный временный кластер кандидатов без добивания нулями,
  `leader_gap` от лучшего отличного score;
- `surrogates.is_winner`: `winner == track + 1`;
- `local_maxima`: чётность глубины, а не номера трека; `parity=None` —
  полный временный кластер кандидатов;
- `deep_mode` больше не участвует в шансах;
- `Sorted` обновляется в `file_props`;
- History cache инвалидируется через `MarkerStore.revision`.

Актуальные числа static top-5 на пакете 116 матриц W=240:
55,17 / 37,93 / 62,07 / 51,72 %, общий 51,72 %, средний `comochek_size`
11,94.

---

## 3. Основные результаты

### 3.1. Static coverage top-5

| Проверка | Наблюдаемое | Null | Вывод |
|---|---:|---:|---|
| W=240, 200 block/stationary | 0,246–0,256 | mean ≈0,250; p95 0,256–0,263 | нет устойчивого прироста |
| W=60, 100 block/stationary | 0,245–0,262 | mean ≈0,250; p95 0,256–0,260 | только локальные края |
| W=120, 100 block/stationary | 0,241–0,257 | mean ≈0,250; p95 0,257–0,262 | нет |

### 3.2. Conditional recurrence

k=20 прошлых состояний, зазор `W+3`; top-5 по исходам соседей.

| Проверка | Наблюдаемое | Null | Вывод |
|---|---:|---:|---|
| W=240, euclidean, 100 | 0,236–0,255 | mean ≈0,250; p95 0,257–0,264 | нет; order 4 h=1 ниже p05 |
| W=60, euclidean, 20 | 0,241–0,260 | p95 0,255–0,260 | нет устойчивого |
| W=120, euclidean, 20 | 0,241–0,259 | p95 0,253–0,260 | нет; order 3 h=2 на границе |
| M=50, W=240, 20 | 0,240–0,258 | p95 0,253–0,261 | нет |
| M=200, W=240, 20 | 0,241–0,256 | p95 0,252–0,263 | нет |
| cosine, W=240, 20 | 0,235–0,261 | p95 0,255–0,264 | нет; часть ниже p05 |
| exact `state_hash` | 0 predicted | — | хеши слишком уникальны |
| coarse hash, W=240, 100 | 0,241–0,255 | mean ≈0,247; p95 0,253–0,258 | 6441 predicted, сигнала нет |

### 3.3. Другая target: realized orderliness

`orderliness_real = 1 - rank/K`; предсказание `1 - entropy`; Spearman.

| Ордер | h | Spearman | Null p95 |
|---|---:|---:|---:|
| 4 | 2/3 | 0,025 | 0,022 |
| 3 | 2 | 0,012 | 0,018 |
| 2 | 2 | −0,019 | 0,021 |
| 1 | 2 | 0,001 | 0,023 |

Устойчивой связи нет; локальное превышение ордера 4 не повторяется.

---

## 4. Вывод

Ни coverage, ни recurrence, ни orderliness, ни coarse hash не дают
устойчивого глобального сигнала. Для хаотической нестационарной системы это
ожидаемо и не является «провалом метода»: глобальная усреднённая метрика не
обязана ловить локальные режимы.

Практический результат — не одна цифра, а **локальные подсказки**:

- `hints.py` собирает карточки «Состояние / Волна / Маркеры / Режим / Срок»;
- CLI: `python hints.py --order 1 --hist-back 27 --matrix-size 240`;
- UI: карточка «Подсказки» в Matrix;
- точные `M#` — только для текущего anchor-окна.

График «Благоприятность прогноза» и таблица «Динамика: multi-scale» добавлены
в History.

---

## 5. Ограничения

- Это описательные/предварительные проверки, не подтверждающий протокол с
  полной предрегистрацией.
- Null-прогоны для W=60/120 и M=50/200 — 20–100, не 200.
- Подсказки ещё не оценены как эпизоды с matched controls; это следующий
  шаг, а не доказательство.
- Exact `state_hash` с зазором 243 не даёт recurrence; coarse hash —
  рабочий компромисс, но без predictive edge.
- `data/markers.db` не коммитится (в `.gitignore`), воспроизводится
  командами ниже.

## 6. Воспроизведение

```bash
python collect_dynamics.py --all-orders --matrix-size 60 --anchor-every 60
python collect_dynamics.py --all-orders --matrix-size 120 --anchor-every 120
python collect_dynamics.py --all-orders --matrix-size 240 --anchor-every 240

python analyze_dynamics.py --matrix-size 240 --null-runs 100
python analyze_dynamics.py --matrix-size 240 --recurrence \
  --null-runs 100 --mutation-window 100 --similarity coarse
python analyze_dynamics.py --matrix-size 240 --target orderliness \
  --null-runs 100

python hints.py --order 1 --hist-back 27 --matrix-size 240
```

Проверки: `ruff check .` — чисто; `pytest` — 234 passed.