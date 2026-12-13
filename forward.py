"""Чтение вперёд: временный кластер кандидатов по матрице против победителя этой же матрицы.

Временный кластер кандидатов строится по матрице в момент ``t``, победитель берётся из той же
матрицы. Будущие строки в расчёт не попадают, поэтому hit-rate и отрыв лидера
читаются вперёд, а не подгоняются задним числом.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import libdatas as ld

HOMO_TOP_K = 11
PACK_MATRIX_SIZE = 240
HOMO_MAXIMA = 11


def matrix_metrics(
    chances: list[float] | np.ndarray,
    winner_track: int | None,
    top_k: int = HOMO_TOP_K,
) -> dict:
    """Hit in the positive comochek and the leader's gap over the runner-up.

    ``winner_track`` is 1-based.  Only positive chances enter the comochek:
    a zero-chance track is never counted as a hit, even if ``top_k`` has free
    slots.  Ties are resolved by track number ascending.
    """
    values = np.asarray(chances, dtype=float)
    order = np.argsort(-values, kind="stable")
    positive = [int(index) for index in order if values[index] > 0]
    comochek_size = len(positive)
    if comochek_size == 0:
        return {
            "hit_top_k": 0,
            "leader_track": -1,
            "leader_gap": 0.0,
            "comochek_size": 0,
            "tie_flag": 0,
        }

    top = {index + 1 for index in positive[: max(0, int(top_k))]}
    leader = positive[0]
    leader_value = float(values[leader])
    lower = next(
        (float(values[index]) for index in positive if values[index] < leader_value),
        None,
    )
    tie_flag = int(
        sum(1 for index in positive if float(values[index]) == leader_value) > 1
    )
    valid_winner = (
        winner_track is not None
        and 1 <= int(winner_track) <= values.size
    )
    hit = int(valid_winner and int(winner_track) in top)
    return {
        "hit_top_k": hit,
        "leader_track": leader + 1,
        "leader_gap": round(leader_value - lower, 6) if lower is not None else 0.0,
        "comochek_size": comochek_size,
        "tie_flag": tie_flag,
    }


def _homo_chances(
    sum_tracks: np.ndarray,
    count: int = HOMO_MAXIMA,
) -> list[float]:
    """Chances of the last local maxima of both depth parities, normalised to one."""
    rows, tracks = sum_tracks.shape
    cells: list[tuple[int, int]] = []
    for x in range(rows - 1, -1, -1):
        deeps, counts = np.unique(sum_tracks[x], return_counts=True)
        for index in range(deeps.size):
            left = counts[index - 1] if index > 0 else -1
            right = counts[index + 1] if index + 1 < deeps.size else -1
            if counts[index] > left and counts[index] > right:
                cells.append((x, int(deeps[index])))

    weights = np.zeros(tracks, dtype=float)
    total = 0
    for x, deep in cells[: max(0, int(count))]:
        passing = sum_tracks[x] == deep
        hits = int(passing.sum())
        if hits == 0:
            continue
        weights += passing
        total += hits
    if total == 0:
        return [0.0] * tracks
    return (weights / total).tolist()


def forward_table(
    matrices: pd.DataFrame,
    data: np.ndarray,
    matrix_size: int = PACK_MATRIX_SIZE,
    max_nums: int | None = None,
    top_k: int = HOMO_TOP_K,
) -> pd.DataFrame:
    """Read every stored matrix forward and score the homo chances.

    ``matrices`` needs ``matrix_id``, ``order_index``, ``hist_back`` and
    ``win_track``.  Chances are rebuilt from the archive slice of the same
    matrix, so the winner is never used to build them.
    """
    columns = [
        "matrix_id",
        "order_index",
        "hist_back",
        "winner_track",
        "hit_top_k",
        "leader_track",
        "leader_gap",
        "comochek_size",
        "tie_flag",
    ]
    if matrices is None or matrices.empty:
        return pd.DataFrame(columns=columns)

    limit = int(max_nums) if max_nums is not None else int(np.max(data))
    rows: list[dict] = []
    for row in matrices.itertuples(index=False):
        hist_back = int(row.hist_back)
        order_index = int(row.order_index)
        order_data = data[hist_back : hist_back + int(matrix_size), order_index]
        _, sum_tracks = ld.calcAllTracks(order_data, int(matrix_size), limit)
        chances = _homo_chances(sum_tracks, count=HOMO_MAXIMA)
        winner = None if pd.isna(row.win_track) else int(row.win_track)
        metrics = matrix_metrics(chances, winner, top_k)
        rows.append(
            {
                "matrix_id": int(row.matrix_id),
                "order_index": order_index,
                "hist_back": hist_back,
                "winner_track": winner,
                "hit_top_k": metrics["hit_top_k"],
                "leader_track": metrics["leader_track"],
                "leader_gap": metrics["leader_gap"],
                "comochek_size": metrics["comochek_size"],
                "tie_flag": metrics["tie_flag"],
            }
        )
    return pd.DataFrame.from_records(rows, columns=columns)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Hit-rate, leader gap and comochek size per order."""
    columns = [
        "order_num",
        "matrices",
        "hit_rate",
        "mean_gap",
        "mean_comochek_size",
        "tie_share",
    ]
    if table is None or table.empty:
        return pd.DataFrame(columns=columns)
    frame = table.copy()
    if "comochek_size" not in frame.columns:
        frame["comochek_size"] = 0
    if "tie_flag" not in frame.columns:
        frame["tie_flag"] = 0
    grouped = frame.groupby("order_index", as_index=False).agg(
        matrices=("matrix_id", "nunique"),
        hits=("hit_top_k", "sum"),
        mean_gap=("leader_gap", "mean"),
        mean_comochek_size=("comochek_size", "mean"),
        ties=("tie_flag", "sum"),
    )
    grouped["hit_rate"] = (100.0 * grouped["hits"] / grouped["matrices"]).round(2)
    grouped["mean_gap"] = grouped["mean_gap"].round(4)
    grouped["mean_comochek_size"] = grouped["mean_comochek_size"].round(2)
    grouped["tie_share"] = (
        100.0 * grouped["ties"] / grouped["matrices"]
    ).round(2)
    grouped["order_num"] = grouped["order_index"] + 1
    return grouped[columns].reset_index(drop=True)
