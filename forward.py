"""Чтение вперёд: комочек по матрице против победителя этой же матрицы.

Комочек строится по матрице в момент ``t``, победитель берётся из той же
матрицы. Будущие строки в расчёт не попадают, поэтому hit-rate и отрыв лидера
читаются вперёд, а не подгоняются задним числом.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
import libdatas as ld


def matrix_metrics(
    chances: list[float] | np.ndarray,
    winner_track: int | None,
    top_k: int = config.HOMO_TOP_K,
) -> dict:
    """Hit of the winner in the top-k and the leader's gap over the runner-up."""
    values = np.asarray(chances, dtype=float)
    if values.size == 0:
        return {"hit_top_k": 0, "leader_track": -1, "leader_gap": 0.0}
    order = np.argsort(values)[::-1]
    top = set(order[: max(1, int(top_k))].tolist())
    leader = int(order[0])
    second = float(values[order[1]]) if order.size > 1 else 0.0
    hit = int(winner_track is not None and int(winner_track) in top)
    return {
        "hit_top_k": hit,
        "leader_track": leader,
        "leader_gap": round(float(values[leader] - second), 6),
    }


def forward_table(
    matrices: pd.DataFrame,
    data: np.ndarray,
    matrix_size: int = config.PACK_MATRIX_SIZE,
    max_nums: int | None = None,
    top_k: int = config.HOMO_TOP_K,
    deep_mode: int = 0,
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
        chances = ld.homo_chances(sum_tracks, int(deep_mode) % 2, config.HOMO_MAXIMA)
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
            }
        )
    return pd.DataFrame.from_records(rows, columns=columns)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Hit-rate and mean leader gap per order."""
    columns = ["order_num", "matrices", "hit_rate", "mean_gap"]
    if table is None or table.empty:
        return pd.DataFrame(columns=columns)
    grouped = table.groupby("order_index", as_index=False).agg(
        matrices=("matrix_id", "nunique"),
        hits=("hit_top_k", "sum"),
        mean_gap=("leader_gap", "mean"),
    )
    grouped["hit_rate"] = (100.0 * grouped["hits"] / grouped["matrices"]).round(2)
    grouped["mean_gap"] = grouped["mean_gap"].round(4)
    grouped["order_num"] = grouped["order_index"] + 1
    return grouped[columns].reset_index(drop=True)
