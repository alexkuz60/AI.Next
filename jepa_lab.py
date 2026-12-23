from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

import libdatas as ld

DESCRIPTION = "Онлайн JEPA: перестройка геометрии треков, предупреждения и перенос опыта"
MATRIX_SIZE = 240
MAX_NUMS = 20
HORIZONS = (1, 5, 20)
SEGMENTS = 4
DEPTH_WIDTH = 4
MIN_TRACKS = 2
WARMUP = 600
CALIB = 600
RECALIB = 100
THRESHOLD_Q = 0.9
EMB = 12
EMA_DECAY = 0.95
LR_ENCODER = 0.02
LR_READER = 0.05
LR_RAW = 0.05
SPREAD_MIN = 0.01
SPREAD_WINDOW = 64
SERIES_MIN = 8
SIMILARITY = 0.6
TRANSFER_CAP = 400
EPISODES = 3
CONTROL_ROWS = 20 * MATRIX_SIZE
METHODS = ("jepa", "raw", "carry", "move")
METHOD_TITLES = {
    "jepa": "JEPA",
    "raw": "признаки без JEPA",
    "carry": "перенос состояния",
    "move": "продолжение движения",
}


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def track_features(sums, marks):
    rows = sums.shape[0]
    last = sums[-1] / rows
    mean = sums.mean(axis=0) / rows
    gap = marks.argmax(axis=0) / rows
    return np.concatenate((last, mean, gap))


def depth_bins(matrix_size):
    return matrix_size // DEPTH_WIDTH + 1


def maxima_distribution(sums, matrix_size=MATRIX_SIZE):
    rows = sums.shape[0]
    bins = depth_bins(matrix_size)
    passport = ld.calcPassport(sums, int(sums.max()) + 1)
    padded = np.pad(passport, ((0, 0), (1, 1)))
    bumps = (passport > padded[:, :-2]) & (passport > padded[:, 2:]) & (passport >= MIN_TRACKS)
    xs, deeps = np.nonzero(bumps)
    if not xs.size:
        return np.zeros(SEGMENTS * 2 * bins)
    segment = np.minimum(xs * SEGMENTS // rows, SEGMENTS - 1)
    parity = deeps % 2
    depth = np.minimum(deeps // DEPTH_WIDTH, bins - 1)
    counts = np.bincount(
        (segment * 2 + parity) * bins + depth, minlength=SEGMENTS * 2 * bins
    )
    return counts / counts.sum()


@dataclass
class Encoder:
    w: np.ndarray
    b: np.ndarray

    @classmethod
    def create(cls, n_in, emb, rng):
        return cls(rng.normal(0.0, 0.1, (n_in, emb)), np.zeros(emb))

    def encode(self, x):
        return np.tanh(x @ self.w + self.b)

    def clone(self):
        return Encoder(self.w.copy(), self.b.copy())

    def ema(self, other, decay):
        self.w = decay * self.w + (1.0 - decay) * other.w
        self.b = decay * self.b + (1.0 - decay) * other.b


@dataclass
class Predictor:
    p: np.ndarray
    c: np.ndarray

    @classmethod
    def create(cls, emb, rng):
        return cls(rng.normal(0.0, 0.1, (emb, emb)), np.zeros(emb))

    def clone(self):
        return Predictor(self.p.copy(), self.c.copy())


@dataclass
class Reader:
    w: np.ndarray
    b: float

    @classmethod
    def create(cls, size):
        return cls(np.zeros(size), 0.0)

    def clone(self):
        return Reader(self.w.copy(), float(self.b))

    def prob(self, x):
        return float(sigmoid(x @ self.w + self.b))


def jepa_update(encoder, predictor, target, past, future, rate):
    z = encoder.encode(past)
    goal = target.encode(future)
    predicted = z @ predictor.p + predictor.c
    delta = 2.0 * (predicted - goal) / predicted.size
    grad_p = np.outer(z, delta)
    grad_z = predictor.p @ delta
    predictor.p -= rate * grad_p
    predictor.c -= rate * delta
    grad_pre = grad_z * (1.0 - z * z)
    encoder.w -= rate * np.outer(past, grad_pre)
    encoder.b -= rate * grad_pre
    return float(np.mean((predicted - goal) ** 2))


def reader_update(reader, x, event, rate):
    error = reader.prob(x) - float(event)
    reader.w -= rate * error * x
    reader.b -= rate * error
    return abs(error)


def window_series(data, order, matrix_size, max_nums=MAX_NUMS):
    rows = data.shape[0]
    steps = rows - matrix_size + 1
    bins = depth_bins(matrix_size)
    features = np.zeros((steps, 3 * max_nums + SEGMENTS * 2 * bins))
    restructuring = np.zeros(steps - 1)
    previous_common = None
    for step in range(steps):
        start = rows - matrix_size - step
        window = data[start : start + matrix_size, order]
        marks, sums = ld.calcAllTracks(window, matrix_size, max_nums)
        distribution = maxima_distribution(sums, matrix_size)
        features[step] = np.concatenate((track_features(sums, marks), distribution))
        common = maxima_distribution(sums[1:], matrix_size)
        if previous_common is not None:
            restructuring[step - 1] = 0.5 * np.abs(previous_common - common).sum()
        previous_common = maxima_distribution(sums[:-1], matrix_size)
    return features, restructuring


def analyse(data, order, seed, matrix_size=MATRIX_SIZE, warmup=WARMUP):
    windows, restructuring = window_series(data, order, matrix_size)
    features = windows[1:]
    threshold = float(np.quantile(restructuring[:warmup], THRESHOLD_Q))
    scale = float(np.std(restructuring[:warmup])) or 1.0
    events = restructuring > threshold
    rng = np.random.default_rng(seed)
    encoder = Encoder.create(features.shape[1], EMB, rng)
    target = encoder.clone()
    predictors = [Predictor.create(EMB, rng) for _ in HORIZONS]
    readers = [Reader.create(EMB) for _ in HORIZONS]
    raw_readers = [Reader.create(features.shape[1]) for _ in HORIZONS]
    emb_hist = np.zeros((len(HORIZONS), events.size, EMB))
    hist = {name: np.full((len(HORIZONS), events.size), np.nan) for name in METHODS}
    records = {name: {horizon: [] for horizon in HORIZONS} for name in METHODS}
    thresholds = None
    eval_start = warmup + CALIB
    spread_buffer = []
    last_spread = 0.0
    low_spread = 0
    series = None
    run_start = None
    run_end = None
    run_before = None
    run_after = None
    for step in range(warmup, events.size):
        z = encoder.encode(features[step])
        spread_buffer.append(z)
        if len(spread_buffer) > SPREAD_WINDOW:
            spread_buffer.pop(0)
        last_spread = float(np.mean(np.std(np.array(spread_buffer), axis=0)))
        if last_spread < SPREAD_MIN:
            low_spread += 1
        if step >= eval_start and (step - eval_start) % RECALIB == 0:
            level = 1.0 - float(np.mean(events[warmup:step]))
            thresholds = {
                name: [
                    float(np.nanquantile(hist[name][index, step - CALIB : step], level))
                    for index in range(len(HORIZONS))
                ]
                for name in METHODS
            }
        for index, horizon in enumerate(HORIZONS):
            if step + horizon >= events.size:
                continue
            predicted = z @ predictors[index].p + predictors[index].c
            emb_hist[index, step] = predicted
            hist["jepa"][index, step] = readers[index].prob(predicted)
            hist["raw"][index, step] = raw_readers[index].prob(features[step])
            hist["carry"][index, step] = float(events[step])
            moved = restructuring[step] + horizon * (restructuring[step] - restructuring[step - 1])
            hist["move"][index, step] = float(sigmoid((moved - threshold) / scale))
            if thresholds is None:
                continue
            for name in METHODS:
                value = float(hist[name][index, step])
                warned = value >= 1.0 if name == "carry" else value >= thresholds[name][index]
                records[name][horizon].append([step, value, bool(warned), None])
        for horizon in HORIZONS:
            issued = step - horizon
            if issued < eval_start:
                continue
            position = issued - eval_start
            outcome = bool(events[step])
            for name in METHODS:
                records[name][horizon][position][3] = outcome
            if horizon != HORIZONS[0]:
                continue
            wrong = records["jepa"][horizon][position][2] != outcome
            if wrong:
                if run_start is None:
                    run_start = issued
                    run_before = (encoder.clone(), predictors[0].clone(), readers[0].clone())
                run_end = issued
            elif run_start is not None:
                if run_end - run_start + 1 >= SERIES_MIN and series is None:
                    series = (run_before, run_after, run_start, run_end)
                run_start = None
        for index, horizon in enumerate(HORIZONS):
            past = step - horizon
            if past >= warmup:
                jepa_update(
                    encoder, predictors[index], target, features[past], features[step], LR_ENCODER
                )
                reader_update(readers[index], emb_hist[index, past], events[step], LR_READER)
                reader_update(raw_readers[index], features[past], events[step], LR_RAW)
        target.ema(encoder, EMA_DECAY)
        if run_start is not None:
            run_after = (encoder.clone(), predictors[0].clone(), readers[0].clone())
    if run_start is not None and run_end - run_start + 1 >= SERIES_MIN and series is None:
        series = (run_before, run_after, run_start, run_end)
    transfer = None
    if series is not None:
        transfer = transfer_check(features, events, series, warmup, matrix_size)
    return {
        "features": features,
        "restructuring": restructuring,
        "threshold": threshold,
        "events": events,
        "records": records,
        "thresholds": thresholds,
        "eval_start": eval_start,
        "spread": last_spread,
        "low_spread": low_spread,
        "series": series,
        "transfer": transfer,
    }


def frozen_prob(model, x):
    encoder, predictor, reader = model
    z = encoder.encode(x)
    return reader.prob(z @ predictor.p + predictor.c)


def transfer_check(features, events, series, warmup, matrix_size, horizon_index=0):
    before, after, start, end = series
    horizon = HORIZONS[horizon_index]
    first = end + matrix_size + horizon
    mean = features[:warmup].mean(axis=0)
    scale = features[:warmup].std(axis=0) + 1e-9
    scaled = (features - mean) / scale
    anchor = scaled[start : end + 1].mean(axis=0)
    anchor_norm = float(np.linalg.norm(anchor)) or 1.0
    steps = []
    last = None
    for step in range(first, events.size - horizon):
        if last is not None and step < last + matrix_size + horizon:
            continue
        norm = float(np.linalg.norm(scaled[step]))
        similarity = float(scaled[step] @ anchor) / (norm * anchor_norm + 1e-9)
        if similarity >= SIMILARITY:
            steps.append(step)
            last = step
            if len(steps) >= TRANSFER_CAP:
                break
    rows = []
    for step in steps:
        outcome = float(events[step + horizon])
        rows.append(
            (step, frozen_prob(before, features[step]), frozen_prob(after, features[step]), outcome)
        )
    if rows:
        outcomes = np.array([row[3] for row in rows])
        brier_before = float(np.mean((np.array([row[1] for row in rows]) - outcomes) ** 2))
        brier_after = float(np.mean((np.array([row[2] for row in rows]) - outcomes) ** 2))
        sharp = [
            row for row in rows if abs(row[1] - row[3]) > 0.5 and abs(row[2] - row[3]) < 0.1
        ][:EPISODES]
    else:
        brier_before = None
        brier_after = None
        sharp = []
    return {
        "steps": steps,
        "count": len(steps),
        "brier_before": brier_before,
        "brier_after": brier_after,
        "sharp": sharp,
        "start": start,
        "end": end,
        "horizon": horizon,
        "first": first,
    }


def summarise(rows):
    known = [row for row in rows if row[3] is not None]
    if not known:
        return {
            "warnings": 0,
            "hits": 0,
            "misses": 0,
            "false": 0,
            "brier": float("nan"),
            "base": float("nan"),
            "rows": known,
        }
    probs = np.array([row[1] for row in known])
    outcomes = np.array([row[3] for row in known], dtype=float)
    warned = np.array([row[2] for row in known], dtype=bool)
    return {
        "warnings": int(warned.sum()),
        "hits": int(np.sum(warned & (outcomes > 0))),
        "misses": int(np.sum(~warned & (outcomes > 0))),
        "false": int(np.sum(warned & (outcomes == 0))),
        "brier": float(np.mean((probs - outcomes) ** 2)),
        "base": float(outcomes.mean()),
        "rows": known,
    }


def available_changes(changes, eval_start, horizon):
    return [change for change in changes if change - horizon >= eval_start]


def change_hits(rows, changes, horizon):
    warned = {row[0] + horizon for row in rows if row[2]}
    return sum(change in warned for change in changes)


def synthetic_regimes(rows, period, seed):
    rng = np.random.default_rng(seed)
    low = (np.arange(rows) // period) % 2 == 0
    data = np.empty((rows, 4), dtype=int)
    for column in range(4):
        first = rng.integers(1, 11, rows)
        second = rng.integers(11, 21, rows)
        data[:, column] = np.where(low, first, second)
    return data[::-1].copy()


def print_methods(result, horizon):
    for name in METHODS:
        stats = summarise(result["records"][name][horizon])
        print(
            f"  {METHOD_TITLES[name]:20} предупр. {stats['warnings']:5}  "
            f"попаданий {stats['hits']:4}  пропусков {stats['misses']:4}  "
            f"ложных {stats['false']:5}  Brier {stats['brier']:.3f}"
        )


def print_episodes(result, horizon):
    rows = result["records"]["jepa"][horizon]
    hits = [row for row in rows if row[2] and row[3]][:EPISODES]
    false = [row for row in rows if row[2] and not row[3]][:EPISODES]
    for title, chosen in (("попадание", hits), ("ложная тревога", false)):
        for step, prob, _warned, outcome in chosen:
            print(f"    {title}: шаг {step}, вероятность {prob:.3f}, событие {int(outcome)}")


def print_transfer(transfer):
    if transfer is None:
        print("  серии неожиданных ошибок не найдено")
        return
    print(
        f"  серия шагов {transfer['start']}..{transfer['end']}, "
        f"горизонт {transfer['horizon']}, первые похожие с шага {transfer['first']}"
    )
    if not transfer["count"]:
        print("  похожих фрагментов не найдено, сравнение не выполняется")
        return
    print(
        f"  фрагментов {transfer['count']}, Brier до {transfer['brier_before']:.3f}, "
        f"после {transfer['brier_after']:.3f}"
    )
    for step, before, after, outcome in transfer["sharp"]:
        print(
            f"    резкое улучшение: шаг {step}, до {before:.3f}, после {after:.3f}, "
            f"событие {int(outcome)}"
        )
    if not transfer["sharp"]:
        print("    резких улучшений не найдено")


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("csv")
    parser.add_argument("--order", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    started = time.perf_counter()
    needed = MATRIX_SIZE + WARMUP + CALIB + max(HORIZONS)
    print(
        f"Контроли: {CONTROL_ROWS} строк, M = {MATRIX_SIZE}, "
        f"порог перестройки по первым {WARMUP} шагам, seed {args.seed}"
    )
    changes = [row - MATRIX_SIZE for row in range(MATRIX_SIZE, CONTROL_ROWS, MATRIX_SIZE)]
    synthetic = synthetic_regimes(CONTROL_ROWS, MATRIX_SIZE, args.seed)
    uniform = np.random.default_rng(args.seed + 1).integers(1, 21, (CONTROL_ROWS, 4))
    for title, control_data, known in (
        ("Контроль: повторяющиеся известные смены режима", synthetic, changes),
        ("Контроль: независимый равномерный 1..20", uniform, []),
    ):
        control = analyse(control_data, args.order - 1, args.seed)
        print(f"\n{title}")
        print(
            f"  шагов {control['events'].size}, порог {control['threshold']:.4f}, "
            f"доля событий {control['events'][control['eval_start']:].mean():.3f}"
        )
        for horizon in HORIZONS:
            print(f"  горизонт {horizon}, опережение {horizon} шагов")
            print_methods(control, horizon)
            if known:
                usable = available_changes(known, control["eval_start"], horizon)
                hits = ", ".join(
                    f"{METHOD_TITLES[name]} "
                    f"{change_hits(control['records'][name][horizon], usable, horizon)}"
                    for name in METHODS
                )
                print(f"    известных смен {len(usable)} из {len(known)}, предупреждено: {hits}")
    data = ld._load_csv_as_array(args.csv)
    rows, orders = data.shape
    if not 1 <= args.order <= orders:
        parser.error(f"--order должен быть от 1 до {orders}")
    if rows < needed:
        parser.error(f"нужно не меньше {needed} строк, в архиве {rows}")
    print(
        f"\nАрхив {rows} x {orders}, чисел {int(data.max())}, M = {MATRIX_SIZE}, "
        f"ордер {args.order}, seed {args.seed}"
    )
    result = analyse(data, args.order - 1, args.seed)
    print(
        f"Шагов {result['events'].size}, порог перестройки по первым {WARMUP} шагам "
        f"{result['threshold']:.4f}, доля событий после прогрева "
        f"{result['events'][result['eval_start']:].mean():.3f}"
    )
    print(
        f"Пороги предупреждения по последним {CALIB} шагам истории: "
        + ", ".join(f"{value:.3f}" for value in result["thresholds"]["jepa"])
    )
    print(
        f"Разброс embedding {result['spread']:.4f}, шагов малого разброса "
        f"{result['low_spread']}"
    )
    for horizon in HORIZONS:
        print(f"\nГоризонт {horizon}, опережение {horizon} шагов")
        print_methods(result, horizon)
        print_episodes(result, horizon)
    print("\nПеренос после серии ошибок, горизонт 1")
    print_transfer(result["transfer"])
    print(
        "  сходство: косинус стандартизованных признаков с их средним по серии, "
        f"критерий не меньше {SIMILARITY}"
    )
    print(
        "  общие исходные строки исключены: первый фрагмент не раньше конца серии "
        "плюс окно и горизонт, отобранные фрагменты не перекрываются"
    )
    print(
        "  это не доказательство озарения: сравнение двух замороженных копий "
        "на похожих фрагментах"
    )
    print(f"\nВремя {time.perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()
