"""Суррогаты: нулевая картина при разрушенной связке «маркер → победитель».

Ряд победителей переставляется блоками по ``SURROGATE_BLOCK`` тиражей: внутри
блока локальная структура сохраняется, а привязка победителя к матрице
разрушается. Нулевая картина считается до чтения реальных чисел, чтобы порог
сравнения не подбирался после результата.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import clusters as cl
import config
import libcore as lc
import libdatas as ld


def block_permute(values: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Permute whole blocks of a series, keeping each block's internal order."""
    values = np.asarray(values)
    size = max(1, int(block))
    total = values.size
    if total == 0:
        return values.copy()
    blocks = [values[start : start + size] for start in range(0, total, size)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[index] for index in order])[:total]


def stationary_bootstrap(
    values: np.ndarray,
    avg_block: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample a series with stationary bootstrap blocks.

    Block lengths are geometric with mean ``avg_block``; blocks wrap around
    the series, so local order inside a block is preserved while the
    long-range alignment is destroyed.
    """
    values = np.asarray(values)
    total = values.size
    if total == 0:
        return values.copy()
    size = max(1, int(avg_block))
    result = np.empty(total, dtype=values.dtype)
    position = 0
    while position < total:
        start = int(rng.integers(total))
        length = int(rng.geometric(1.0 / size))
        for offset in range(length):
            result[position] = values[(start + offset) % total]
            position += 1
            if position >= total:
                break
    return result


def top_sets(
    matrices: pd.DataFrame,
    data: np.ndarray,
    matrix_size: int = config.PACK_MATRIX_SIZE,
    max_nums: int | None = None,
    top_k: int = config.HOMO_TOP_K,
) -> dict[int, set[int]]:
    """1-based top tracks of the positive homo comochek for every matrix.

    Winner is not used; zero-chance tracks are not added to fill ``top_k``.
    This is the same convention as :func:`forward.matrix_metrics`.
    """
    limit = int(max_nums) if max_nums is not None else int(np.max(data))
    result: dict[int, set[int]] = {}
    for row in matrices.itertuples(index=False):
        hist_back = int(row.hist_back)
        order_data = data[hist_back : hist_back + int(matrix_size), int(row.order_index)]
        _, sum_tracks = ld.calcAllTracks(order_data, int(matrix_size), limit)
        chances = ld.homo_chances(sum_tracks, count=config.HOMO_MAXIMA)
        top, _comochek_size = lc.positive_top_tracks(chances, top_k)
        result[int(row.matrix_id)] = top
    return result


def _permuted_winners(
    matrices: pd.DataFrame,
    data: np.ndarray,
    block: int,
    rng: np.random.Generator,
) -> dict[int, int | None]:
    """Winner track of every matrix after a block permutation of the draws."""
    winners: dict[int, int | None] = {}
    for order_index, frame in matrices.groupby("order_index", sort=False):
        column = data[:, int(order_index)]
        permuted = block_permute(column, block, rng)
        for row in frame.itertuples(index=False):
            winners[int(row.matrix_id)] = ld.winnerTrack(
                permuted.reshape(-1, 1), int(row.hist_back), 0
            )
    return winners


def null_picture(
    matrices: pd.DataFrame,
    occurrences: pd.DataFrame,
    families: pd.DataFrame,
    data: np.ndarray,
    top_map: dict[int, set[int]],
    params: cl.ClusterParams | None = None,
    runs: int = config.SURROGATE_RUNS,
    block: int = config.SURROGATE_BLOCK,
    seed: int = 0,
) -> pd.DataFrame:
    """Null distribution of cluster count and hit-rate over surrogate runs."""
    columns = ["run", "clusters", "hit_rate"]
    if matrices.empty or occurrences.empty:
        return pd.DataFrame(columns=columns)

    rng = np.random.default_rng(seed)
    base = occurrences.drop(columns=["is_winner"]).copy()
    rows: list[dict] = []
    for run in range(int(runs)):
        winners = _permuted_winners(matrices, data, block, rng)
        frame = base.copy()
        frame["is_winner"] = [
            int(winners.get(int(matrix)) == int(track) + 1)
            for matrix, track in zip(frame["matrix_id"], frame["track"], strict=True)
        ]
        found = cl.detect_clusters(frame, families, params)
        hits = 0
        for row in matrices.itertuples(index=False):
            matrix_id = int(row.matrix_id)
            winner = winners.get(matrix_id)
            hits += int(winner is not None and winner in top_map.get(matrix_id, set()))
        rows.append(
            {
                "run": run,
                "clusters": int(len(found)),
                "hit_rate": round(100.0 * hits / max(1, len(matrices)), 2),
            }
        )
    return pd.DataFrame.from_records(rows, columns=columns)


def envelope(null: pd.DataFrame) -> pd.DataFrame:
    """Summary of the null distribution: mean, min, max, 95th percentile."""
    columns = ["metric", "mean", "min", "max", "p95"]
    if null is None or null.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for metric in ("clusters", "hit_rate"):
        values = null[metric].to_numpy(dtype=float)
        rows.append(
            {
                "metric": metric,
                "mean": round(float(values.mean()), 2),
                "min": round(float(values.min()), 2),
                "max": round(float(values.max()), 2),
                "p95": round(float(np.percentile(values, 95)), 2),
            }
        )
    return pd.DataFrame.from_records(rows, columns=columns)
