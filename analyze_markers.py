from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
from markers_store import MarkerStore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Анализ маркеров треков-победителей по базе словаря"
    )
    parser.add_argument("--db", default=str(config.MARKERS_DB))
    parser.add_argument("--min-matrices", type=int, default=30)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--order", type=int, default=None, help="фильтр по ордеру, 1-based")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="шаг по hist_back; stride=matrix_size убирает перекрытие окон",
    )
    return parser.parse_args()


def load_occurrences(store: MarkerStore) -> pd.DataFrame:
    """Load every marker occurrence with matrix parameters and winner flag."""
    query = """
        SELECT mm.matrix_id,
               mm.marker_id,
               m.name AS marker,
               mm.track,
               mm.zone_pos,
               mm.deep,
               mx.order_index,
               mx.hist_back,
               mx.matrix_size,
               mx.max_nums,
               COALESCE(mt.is_winner, 0) AS is_winner
        FROM matrix_markers AS mm
        JOIN markers AS m ON m.id = mm.marker_id
        JOIN matrices AS mx ON mx.id = mm.matrix_id
        LEFT JOIN matrix_tracks AS mt
            ON mt.matrix_id = mm.matrix_id AND mt.track = mm.track
    """
    with store._lock:
        rows = store._conn.execute(query).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


def _bh_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate."""
    n = pvals.size
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def _per_matrix_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per (matrix, marker) rows with track count, random-winner probability and hit."""
    per_matrix = (
        df.groupby(["matrix_id", "marker_id"], as_index=False)
        .agg(tracks=("track", "nunique"), max_nums=("max_nums", "max"))
    )
    per_matrix["p"] = per_matrix["tracks"] / per_matrix["max_nums"]

    winners = df[df["is_winner"] == 1][["matrix_id", "marker_id"]].drop_duplicates()
    winners["won"] = 1
    per_matrix = per_matrix.merge(
        winners, on=["matrix_id", "marker_id"], how="left"
    )
    per_matrix["won"] = per_matrix["won"].fillna(0).astype(int)
    return per_matrix


def marker_table(df: pd.DataFrame, min_matrices: int) -> pd.DataFrame:
    """Per-marker winner share against the random-winner baseline.

    The baseline for a marker in one matrix is ``k / max_nums``, where ``k`` is
    the number of tracks the marker occupies in that matrix: if the winner were
    drawn uniformly, the marker would land on it with exactly that probability.
    """
    per_matrix = _per_matrix_stats(df)

    grouped = per_matrix.groupby("marker_id", as_index=False).agg(
        matrices=("matrix_id", "nunique"),
        winner_hits=("won", "sum"),
        expected_hits=("p", "sum"),
        var=("p", lambda s: float((s * (1.0 - s)).sum())),
        mean_tracks=("tracks", "mean"),
    )
    grouped["winner_share"] = 100.0 * grouped["winner_hits"] / grouped["matrices"]
    grouped["expected_share"] = 100.0 * grouped["expected_hits"] / grouped["matrices"]
    grouped["excess"] = grouped["winner_share"] - grouped["expected_share"]
    grouped["z"] = (grouped["winner_hits"] - grouped["expected_hits"]) / np.sqrt(
        grouped["var"].clip(lower=1e-12)
    )
    grouped["p_value"] = norm.sf(grouped["z"])
    grouped["q_value"] = _bh_qvalues(grouped["p_value"].to_numpy())

    names = df.drop_duplicates("marker_id").set_index("marker_id")["marker"]
    grouped["marker"] = grouped["marker_id"].map(names)
    grouped["mean_tracks"] = grouped["mean_tracks"].round(2)
    for column in ("winner_share", "expected_share", "excess", "z"):
        grouped[column] = grouped[column].round(2)
    grouped["p_value"] = grouped["p_value"].round(4)
    grouped["q_value"] = grouped["q_value"].round(4)

    grouped = grouped[grouped["matrices"] >= min_matrices]
    return grouped.sort_values(["q_value", "excess"], ascending=[True, False]).reset_index(
        drop=True
    )[
        [
            "marker_id",
            "marker",
            "matrices",
            "winner_hits",
            "winner_share",
            "expected_share",
            "excess",
            "z",
            "p_value",
            "q_value",
            "mean_tracks",
        ]
    ]


def pair_table(df: pd.DataFrame, min_matrices: int) -> pd.DataFrame:
    """Marker pairs on the winner track against the same random-winner baseline."""
    tracks_by_marker = (
        df.groupby(["matrix_id", "marker_id"])["track"].apply(set).to_dict()
    )
    by_matrix: dict[int, dict[int, set]] = {}
    for (matrix_id, marker_id), tracks in tracks_by_marker.items():
        by_matrix.setdefault(matrix_id, {})[marker_id] = tracks
    max_nums = df.groupby("matrix_id")["max_nums"].max().to_dict()
    winners = (
        df[df["is_winner"] == 1].groupby("matrix_id")["track"].first().to_dict()
    )

    per_matrix: dict[tuple[int, int], list[float]] = {}
    for matrix_id, marker_tracks in by_matrix.items():
        markers = sorted(marker_tracks)
        winner = winners.get(matrix_id)
        for a, b in combinations(markers, 2):
            both = marker_tracks[a] & marker_tracks[b]
            if not both:
                continue
            entry = per_matrix.setdefault((a, b), [0, 0.0, 0.0])
            entry[0] += 1
            entry[1] += len(both) / max_nums[matrix_id]
            entry[2] += 1.0 if winner in both else 0.0

    names = df.drop_duplicates("marker_id").set_index("marker_id")["marker"].to_dict()
    rows = [
        {
            "marker_a": names.get(a, str(a)),
            "marker_b": names.get(b, str(b)),
            "matrices": int(count),
            "winner_hits": int(hits),
            "winner_share": round(100.0 * hits / count, 2),
            "expected_share": round(100.0 * expected / count, 2),
            "excess": round(100.0 * (hits - expected) / count, 2),
        }
        for (a, b), (count, expected, hits) in per_matrix.items()
        if count >= min_matrices
    ]
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(["excess", "winner_hits"], ascending=[False, False])
        .reset_index(drop=True)
    )


def depth_table(
    df: pd.DataFrame,
    marker_id: int,
    bucket: int = 100,
    min_matrices: int = 3,
) -> pd.DataFrame:
    """Winner share of one marker across ``hist_back`` buckets."""
    sub = df[df["marker_id"] == marker_id]
    if sub.empty:
        return pd.DataFrame()

    per_matrix = _per_matrix_stats(sub)
    hist = sub[["matrix_id", "hist_back"]].drop_duplicates("matrix_id")
    per_matrix = per_matrix.merge(hist, on="matrix_id", how="left")
    per_matrix["bucket"] = (per_matrix["hist_back"] // max(1, bucket)) * max(1, bucket)

    grouped = per_matrix.groupby("bucket", as_index=False).agg(
        matrices=("matrix_id", "nunique"),
        winner_hits=("won", "sum"),
        expected_hits=("p", "sum"),
    )
    grouped["winner_share"] = 100.0 * grouped["winner_hits"] / grouped["matrices"]
    grouped["expected_share"] = 100.0 * grouped["expected_hits"] / grouped["matrices"]
    grouped["excess"] = grouped["winner_share"] - grouped["expected_share"]
    grouped = grouped[grouped["matrices"] >= min_matrices]
    return grouped.round(2).reset_index(drop=True)


def order_table(df: pd.DataFrame, min_matrices: int) -> pd.DataFrame:
    """Best markers per order by excess over the random-winner baseline."""
    frames = []
    for order_index, chunk in df.groupby("order_index"):
        table = marker_table(chunk, min_matrices)
        if table.empty:
            continue
        table["order"] = int(order_index) + 1
        frames.append(table.head(3))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)[
        [
            "order",
            "marker",
            "matrices",
            "winner_hits",
            "winner_share",
            "expected_share",
            "excess",
            "q_value",
        ]
    ]


def main() -> None:
    args = _parse_args()
    with MarkerStore(args.db) as store:
        df = load_occurrences(store)
        matrices = store.count_matrices()
        markers = store.count_markers()

    if df.empty:
        print("В базе нет вхождений маркеров")
        return

    if args.order is not None:
        df = df[df["order_index"] == args.order - 1]
        if df.empty:
            print(f"Нет данных по ордеру {args.order}")
            return

    if args.stride > 1:
        df = df[df["hist_back"] % args.stride == 0]

    print(f"Матриц в базе: {matrices}, маркеров в словаре: {markers}")
    print(f"Матриц в выборке: {df['matrix_id'].nunique()}, вхождений: {len(df)}")
    print(f"Шаг по hist_back: {args.stride}")

    print("\n== Маркеры: доля на треке-победителе против случайного выбора ==")
    table = marker_table(df, args.min_matrices)
    if table.empty:
        print("Нет маркеров, проходящих порог")
    else:
        print(table.head(args.top).to_string(index=False))

    print("\n== Пары маркеров на треке-победителе ==")
    pairs = pair_table(df, args.min_matrices)
    if pairs.empty:
        print("Пар, проходящих порог, нет")
    else:
        print(pairs.head(args.pairs).to_string(index=False))

    print("\n== Лучшие маркеры по ордерам ==")
    per_order = order_table(df, args.min_matrices)
    if per_order.empty:
        print("Нет данных по ордерам")
    else:
        print(per_order.to_string(index=False))


if __name__ == "__main__":
    main()
