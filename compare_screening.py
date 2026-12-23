"""Сравнение методов отсева на архиве: кто сохраняет победителей среди 9 чисел из 20.

Скрипт только читает CSV и печатает таблицы. Окно каждого шага — строки
``H .. H+M-1``, результат — строка ``H-1``; в расчёт списка она не попадает.
"""

from __future__ import annotations

import argparse
import time
from math import comb

import numpy as np

import forward
import libdatas as ld

METHODS = (
    "Homo",
    "3 опорные точки",
    "3 точки + прореживание",
    "Частота",
    "Давность",
    "Случайный",
)
ANCHOR_COUNT = 3
ANCHOR_GAP = 30
ANCHOR_MIN_TRACKS = 2
STREAKS = (10, 20, 50)


def find_anchors(sum_tracks: np.ndarray, active: np.ndarray) -> list[tuple[int, int]]:
    """Highest depth bumps of the window, at least ``ANCHOR_GAP`` rows apart."""
    depths = sum_tracks[:, active]
    passport = ld.calcPassport(depths, int(depths.max()) + 1)
    padded = np.pad(passport, ((0, 0), (1, 1)))
    bumps = (
        (passport > padded[:, :-2])
        & (passport > padded[:, 2:])
        & (passport >= ANCHOR_MIN_TRACKS)
    )
    xs, deeps = np.nonzero(bumps)
    chosen: list[tuple[int, int]] = []
    for index in np.lexsort((deeps, xs, -passport[xs, deeps])):
        x = int(xs[index])
        if all(abs(x - other) >= ANCHOR_GAP for other, _ in chosen):
            chosen.append((x, int(deeps[index])))
            if len(chosen) == ANCHOR_COUNT:
                break
    return chosen


def crossing(
    sum_tracks: np.ndarray, cells: list[tuple[int, int]], active: np.ndarray
) -> np.ndarray:
    """How many of the cells every active track passes through."""
    score = np.zeros(sum_tracks.shape[1])
    for x, deep in cells:
        score += (sum_tracks[x] == deep) & active
    return score


def method_scores(window: np.ndarray, max_nums: int) -> list[np.ndarray]:
    """Scores of every method for one window, in the order of ``METHODS``."""
    size = window.shape[0]
    marks, sums = ld.calcAllTracks(window, size, max_nums)
    everyone = np.ones(max_nums, dtype=bool)
    homo = np.asarray(forward._homo_chances(sums))
    anchors = crossing(sums, find_anchors(sums, everyone), everyone)
    survivors = anchors > 0
    thinned = anchors.copy()
    if survivors.any():
        second = crossing(sums, find_anchors(sums, survivors), survivors)
        thinned = anchors * (ANCHOR_COUNT + 1) + second
    frequency = sums[-1].astype(float)
    recency = np.where(sums[-1] > 0, marks.argmax(axis=0), size).astype(float)
    return [homo, anchors, thinned, frequency, recency, np.zeros(max_nums)]


def keep_mask(score: np.ndarray, keep: int, rng: np.random.Generator) -> np.ndarray:
    """Mask of the ``keep`` best tracks; ties are broken at random."""
    mask = np.zeros(score.size, dtype=bool)
    mask[np.lexsort((rng.random(score.size), -score))[:keep]] = True
    return mask


def order_hits(masks: np.ndarray, winners: np.ndarray) -> np.ndarray:
    """Winner kept or not: methods x orders x steps."""
    orders, steps = masks.shape[1:3]
    return masks[:, np.arange(orders)[:, None], np.arange(steps)[None, :], winners.T - 1]


def row_hits(masks: np.ndarray, winners: np.ndarray) -> np.ndarray:
    """Winners of the whole row kept by the group window: methods x steps."""
    steps = np.arange(masks.shape[1])
    return masks[:, steps[:, None], winners - 1].sum(axis=2)


def streak_gap(hits: np.ndarray, length: int) -> tuple[float, float]:
    """Success after a good and after a bad streak, averaged over orders, in %."""
    good, bad = [], []
    for row in hits:
        series = row[::-1].astype(float)
        total = np.concatenate(([0.0], np.cumsum(series)))
        past = (total[length:-1] - total[: -length - 1]) / length
        following = series[length:]
        low, high = np.quantile(past, (1 / 3, 2 / 3))
        good.append(following[past >= high].mean())
        bad.append(following[past <= low].mean())
    return 100 * float(np.mean(good)), 100 * float(np.mean(bad))


def measures(order: np.ndarray, row: np.ndarray, orders: int) -> dict[str, np.ndarray]:
    """Every compared measure per method; index 0 of the steps is the newest."""
    half = order.shape[2] // 2
    result = {
        "ордер, %": 100 * order.mean(axis=(1, 2)),
        "ордер новая": 100 * order[:, :, :half].mean(axis=(1, 2)),
        "ордер старая": 100 * order[:, :, half:].mean(axis=(1, 2)),
        "строка, среднее": row.mean(axis=1),
        "строка новая": row[:, :half].mean(axis=1),
        "строка старая": row[:, half:].mean(axis=1),
        "все сохранены, %": 100 * (row == orders).mean(axis=1),
    }
    for length in STREAKS:
        gaps = [streak_gap(hits, length) for hits in order]
        result[f"полоса {length}, разница"] = np.array([g - b for g, b in gaps])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv")
    parser.add_argument("--matrix-size", type=int, default=240)
    parser.add_argument("--keep", type=int, default=9)
    parser.add_argument("--shifts", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    data = ld._load_csv_as_array(args.csv)
    rows, orders = data.shape
    max_nums = int(data.max())
    size = args.matrix_size
    steps = rows - size
    if steps < 2 * size + 1:
        parser.error(f"нужно не меньше {3 * size + 1} строк, в архиве {rows}")
    if not 0 < args.keep < max_nums:
        parser.error(f"--keep должен быть от 1 до {max_nums - 1}")
    if args.shifts < 1:
        parser.error("--shifts должен быть не меньше 1")

    rng = np.random.default_rng(args.seed)
    winners = data[:steps]
    masks = np.zeros((len(METHODS), orders + 1, steps, max_nums), dtype=bool)
    listed = np.zeros((len(METHODS), orders + 1, steps, max_nums), dtype=bool)
    started = time.perf_counter()
    for step in range(steps):
        window = data[step + 1 : step + 1 + size]
        for series in range(orders + 1):
            source = window if series == orders else window[:, series]
            for method, score in enumerate(method_scores(source, max_nums)):
                masks[method, series, step] = keep_mask(score, args.keep, rng)
                listed[method, series, step] = score > 0

    order = order_hits(masks[:, :orders], winners)
    row = row_hits(masks[:, orders], winners)
    actual = measures(order, row, orders)

    shifts = rng.integers(size, steps - size + 1, size=args.shifts)
    shifted: dict[str, list[np.ndarray]] = {name: [] for name in actual}
    for shift in shifts:
        moved = np.roll(winners, int(shift), axis=0)
        control = measures(
            order_hits(masks[:, :orders], moved),
            row_hits(masks[:, orders], moved),
            orders,
        )
        for name, values in control.items():
            shifted[name].append(values)

    duplicates = sum(len(set(line)) < orders for line in data.tolist())
    all_kept = 100 * comb(max_nums - orders, args.keep - orders) / comb(max_nums, args.keep) if (
        args.keep >= orders
    ) else 0.0
    print(f"Архив {rows} x {orders}, чисел {max_nums}, M = {size}, шагов {steps}")
    print(f"Строк с повтором числа: {duplicates}; время {time.perf_counter() - started:.1f} с")
    print(
        f"Случайный отсев, остаётся {args.keep}: ордер {100 * args.keep / max_nums:.1f} %, "
        f"строка {orders * args.keep / max_nums:.2f}, все сохранены {all_kept:.2f} %"
    )

    print("\nСохранён победитель по ордерам, %")
    for method, name in enumerate(METHODS):
        values = "  ".join(f"{100 * value:5.1f}" for value in order[method].mean(axis=1))
        print(f"  {name:24}{values}")

    print("\nHomo при фактической длине списка (все числа с положительной оценкой)")
    homo_order = order_hits(listed[:1, :orders], winners)[0]
    for index in range(orders):
        length = listed[0, index].sum(axis=1).mean()
        print(
            f"  Ордер {index + 1}: длина {length:5.2f}, попадания "
            f"{100 * homo_order[index].mean():5.1f} %, ориентир {100 * length / max_nums:5.1f} %"
        )
    length = listed[0, orders].sum(axis=1).mean()
    print(
        f"  Вся строка: длина {length:5.2f}, в списке "
        f"{row_hits(listed[:1, orders], winners)[0].mean():.2f}, "
        f"ориентир {orders * length / max_nums:.2f}"
    )

    print("\nУспех после удачной / неудачной полосы, %")
    for method, name in enumerate(METHODS):
        parts = []
        for streak in STREAKS:
            good, bad = streak_gap(order[method], streak)
            parts.append(f"{streak}: {good:.1f} / {bad:.1f}")
        print(f"  {name:24}{'   '.join(parts)}")

    print(f"\nФакт и диапазон {args.shifts} круговых сдвигов победителей")
    for name, values in actual.items():
        control = np.array(shifted[name])
        print(f"\n  {name}")
        for method, title in enumerate(METHODS):
            low, high = control[:, method].min(), control[:, method].max()
            mark = "выше" if values[method] > high else "ниже" if values[method] < low else "внутри"
            print(f"    {title:24}{values[method]:7.2f}   [{low:.2f} .. {high:.2f}]  {mark}")


if __name__ == "__main__":
    main()
