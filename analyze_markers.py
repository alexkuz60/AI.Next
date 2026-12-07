from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
import libcore as lc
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
    parser.add_argument(
        "--split-hist",
        type=int,
        default=500,
        help="граница train/hold-out по hist_back",
    )
    parser.add_argument("--holdout-top", type=int, default=15)
    parser.add_argument("--cross-order-top", type=int, default=5)
    parser.add_argument(
        "--variant",
        choices=("all", "sorted", "unsorted"),
        default="all",
        help="фильтр по ортогональному блоку",
    )
    parser.add_argument(
        "--deep-mode",
        type=int,
        default=None,
        choices=(0, 1, 2),
        help="фильтр по режиму глубины",
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=None,
        help="фильтр по размеру окна матрицы",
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
               mx.orders,
               mx.sorted,
               mx.deep_mode,
               mx.archive,
               COALESCE(mt.is_winner, 0) AS is_winner,
               COALESCE(mt.freq_class, '') AS freq_class,
               COALESCE(mt.repeated, 0) AS repeated,
               COALESCE(mt.max_deep, 0) AS track_len
        FROM matrix_markers AS mm
        JOIN markers AS m ON m.id = mm.marker_id
        JOIN matrices AS mx ON mx.id = mm.matrix_id
        LEFT JOIN matrix_tracks AS mt
            ON mt.matrix_id = mm.matrix_id AND mt.track = mm.track
    """
    with store._lock:
        cursor = store._conn.execute(query)
        columns = [item[0] for item in cursor.description]
        rows = cursor.fetchall()
    return pd.DataFrame.from_records([tuple(row) for row in rows], columns=columns)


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


def _add_range(df: pd.DataFrame) -> pd.DataFrame:
    """Add the allowed winner range and the exact per-track winner probability.

    Tracks are stored 0-based, so the 1-based ``range_lo``/``range_hi`` columns
    are shifted down by one for the membership test and the probability index.
    """
    df = df.copy()
    sorted_flag = df["sorted"].astype(bool) & (df["orders"] > 0)
    lo = np.where(sorted_flag, df["order_index"] + 1, 1)
    hi = np.where(
        sorted_flag,
        df["max_nums"] - df["orders"] + df["order_index"] + 1,
        df["max_nums"],
    )
    df["range_lo"] = lo.astype(int)
    df["range_hi"] = hi.astype(int)
    df["range_size"] = (hi - lo + 1).astype(int)
    df["in_range"] = (df["track"] >= lo - 1) & (df["track"] <= hi - 1)

    win_prob = np.zeros(len(df))
    if len(df):
        keys = ["order_index", "max_nums", "orders", "sorted"]
        tracks = df["track"].to_numpy(dtype=np.int64)
        for key, positions in df.groupby(keys, sort=False).indices.items():
            order_index, max_nums, orders, sorted_value = key
            probs = np.asarray(
                lc.winner_probabilities(
                    int(order_index), int(max_nums), int(orders), bool(sorted_value)
                ),
                dtype=float,
            )
            index = tracks[positions]
            valid = (index >= 0) & (index < probs.size)
            values = np.zeros(positions.size)
            values[valid] = probs[index[valid]]
            win_prob[positions] = values
    df["win_prob"] = win_prob
    return df


def _per_matrix_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per (matrix, marker) rows with in-range tracks, exact probability and hit."""
    df = _add_range(df)
    in_range = df[df["in_range"]].drop_duplicates(
        ["matrix_id", "marker_id", "track"]
    )
    per_matrix = (
        df.groupby(["matrix_id", "marker_id"], as_index=False)
        .agg(
            tracks=("track", "nunique"),
            max_nums=("max_nums", "max"),
            range_size=("range_size", "max"),
        )
        .merge(
            in_range.groupby(["matrix_id", "marker_id"], as_index=False).agg(
                tracks_in_range=("track", "nunique"),
                p=("win_prob", "sum"),
            ),
            on=["matrix_id", "marker_id"],
            how="left",
        )
    )
    per_matrix["tracks_in_range"] = (
        per_matrix["tracks_in_range"].fillna(0).astype(int)
    )
    per_matrix["p"] = per_matrix["p"].fillna(0.0)

    winners = df[df["is_winner"] == 1][["matrix_id", "marker_id"]].drop_duplicates()
    winners["won"] = 1
    per_matrix = per_matrix.merge(
        winners, on=["matrix_id", "marker_id"], how="left"
    )
    per_matrix["won"] = per_matrix["won"].fillna(0).astype(int)
    return per_matrix


def marker_table(df: pd.DataFrame, min_matrices: int) -> pd.DataFrame:
    """Per-marker winner share against the random-winner baseline.

    The baseline for a marker in one matrix is ``k / range_size``, where ``k``
    is the number of in-range tracks the marker occupies in that matrix.  For
    the sorted block ``range_size`` is narrower than ``max_nums`` because the
    order value is bounded by its rank in the sorted row.
    """
    per_matrix = _per_matrix_stats(df)

    grouped = per_matrix.groupby("marker_id", as_index=False).agg(
        matrices=("matrix_id", "nunique"),
        winner_hits=("won", "sum"),
        expected_hits=("p", "sum"),
        var=("p", lambda s: float((s * (1.0 - s)).sum())),
        mean_tracks=("tracks", "mean"),
        mean_tracks_in_range=("tracks_in_range", "mean"),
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
    grouped["mean_tracks_in_range"] = grouped["mean_tracks_in_range"].round(2)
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
            "mean_tracks_in_range",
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
    meta = _add_range(df).drop_duplicates(["matrix_id", "track"])
    prob = {
        (int(row["matrix_id"]), int(row["track"])): float(row["win_prob"])
        for _, row in meta.iterrows()
    }
    ranges = {
        int(matrix_id): (int(row["range_lo"]) - 1, int(row["range_hi"]) - 1)
        for matrix_id, row in meta.drop_duplicates("matrix_id").set_index("matrix_id").iterrows()
    }
    winners = (
        df[df["is_winner"] == 1].groupby("matrix_id")["track"].first().to_dict()
    )

    per_matrix: dict[tuple[int, int], list[float]] = {}
    for matrix_id, marker_tracks in by_matrix.items():
        markers = sorted(marker_tracks)
        winner = winners.get(matrix_id)
        lo, hi = ranges[matrix_id]
        for a, b in combinations(markers, 2):
            both = {
                track
                for track in marker_tracks[a] & marker_tracks[b]
                if lo <= track <= hi
            }
            if not both:
                continue
            entry = per_matrix.setdefault((a, b), [0, 0.0, 0.0])
            entry[0] += 1
            entry[1] += sum(prob.get((matrix_id, track), 0.0) for track in both)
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


def deep_table(
    df: pd.DataFrame,
    marker_id: int,
    min_matrices: int = 3,
) -> pd.DataFrame:
    """Winner share of one marker across event depths ``deep``."""
    sub = df[df["marker_id"] == marker_id]
    if sub.empty:
        return pd.DataFrame()

    sub = _add_range(sub)
    in_range = sub[sub["in_range"]].drop_duplicates(
        ["matrix_id", "deep", "track"]
    )
    tracks_by = in_range.groupby(["matrix_id", "deep"])["track"].apply(set)
    prob_by = {
        (int(row["matrix_id"]), int(row["track"])): float(row["win_prob"])
        for _, row in in_range.iterrows()
    }
    winners = (
        sub[sub["is_winner"] == 1].groupby("matrix_id")["track"].first().to_dict()
    )

    agg: dict[int, list[float]] = {}
    for (matrix_id, deep), tracks in tracks_by.items():
        entry = agg.setdefault(int(deep), [0, 0.0, 0.0])
        entry[0] += 1
        entry[1] += sum(prob_by.get((matrix_id, track), 0.0) for track in tracks)
        entry[2] += 1.0 if winners.get(matrix_id) in tracks else 0.0

    rows = [
        {
            "deep": deep,
            "matrices": int(count),
            "winner_hits": int(hits),
            "winner_share": round(100.0 * hits / count, 2),
            "expected_share": round(100.0 * expected / count, 2),
            "excess": round(100.0 * (hits - expected) / count, 2),
        }
        for deep, (count, expected, hits) in agg.items()
        if count >= min_matrices
    ]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("deep").reset_index(drop=True)


def winner_classes(df: pd.DataFrame) -> pd.DataFrame:
    """One row per matrix with the winner's display frequency class."""
    winners = df[df["is_winner"] == 1].drop_duplicates("matrix_id").copy()
    if winners.empty:
        return winners
    classes = winners["freq_class"].replace("", "unknown")
    winners["display_class"] = np.where(
        winners["repeated"] == 1, "repeated", classes
    )
    return winners


def freq_table(df: pd.DataFrame, min_matrices: int = 1) -> pd.DataFrame:
    """Winner frequency classes per order."""
    winners = winner_classes(df)
    if winners.empty:
        return pd.DataFrame()

    grouped = winners.groupby(["order_index", "display_class"], as_index=False).agg(
        matrices=("matrix_id", "nunique")
    )
    totals = winners.groupby("order_index")["matrix_id"].nunique()
    grouped["share"] = (
        100.0 * grouped["matrices"] / grouped["order_index"].map(totals)
    )
    grouped["order"] = grouped["order_index"] + 1
    grouped = grouped[grouped["matrices"] >= min_matrices]
    return (
        grouped[["order", "display_class", "matrices", "share"]]
        .sort_values(["order", "matrices"], ascending=[True, False])
        .round(2)
        .reset_index(drop=True)
    )


def freq_combo_table(df: pd.DataFrame) -> pd.DataFrame:
    """Combinations of winner frequency classes across orders per hist_back."""
    winners = winner_classes(df)
    if winners.empty:
        return pd.DataFrame()

    key = ["archive", "sorted", "deep_mode", "hist_back"]
    pivot = winners.pivot_table(
        index=key, columns="order_index", values="display_class", aggfunc="first"
    )
    if pivot.empty:
        return pd.DataFrame()

    def _combo(row: pd.Series) -> str:
        parts = [
            str(row[column])
            for column in sorted(pivot.columns)
            if pd.notna(row[column])
        ]
        return ", ".join(parts)

    combos = (
        pivot.apply(_combo, axis=1)
        .value_counts()
        .rename_axis("combo")
        .reset_index(name="hist_backs")
    )
    combos["share"] = 100.0 * combos["hist_backs"] / combos["hist_backs"].sum()
    return combos.head(20).round(2).reset_index(drop=True)


def holdout_table(
    df: pd.DataFrame,
    split_hist: int,
    min_matrices: int,
    top: int,
) -> pd.DataFrame:
    """Select markers on the train depths and confirm them on the hold-out."""
    train = df[df["hist_back"] <= split_hist]
    test = df[df["hist_back"] > split_hist]
    if train.empty or test.empty:
        return pd.DataFrame()

    train_table = marker_table(train, min_matrices).head(top)
    if train_table.empty:
        return pd.DataFrame()
    test_table = marker_table(test, min_matrices)
    merged = train_table.merge(
        test_table, on=["marker_id", "marker"], how="left", suffixes=("_train", "_test")
    )
    merged["replicated"] = (merged["p_value_test"] < 0.05) & (
        merged["excess_test"] > 0
    )
    columns = [
        "marker",
        "matrices_train",
        "winner_share_train",
        "expected_share_train",
        "excess_train",
        "p_value_train",
        "matrices_test",
        "winner_share_test",
        "expected_share_test",
        "excess_test",
        "p_value_test",
        "replicated",
    ]
    return merged[columns].reset_index(drop=True)


def cross_order_table(
    df: pd.DataFrame,
    min_matrices: int,
    top: int,
) -> pd.DataFrame:
    """Select markers on one order and confirm them on the other orders."""
    frames = []
    for order_index, chunk in df.groupby("order_index"):
        train_table = marker_table(chunk, min_matrices).head(top)
        if train_table.empty:
            continue
        other = df[df["order_index"] != order_index]
        if other.empty:
            continue
        other_table = marker_table(other, min_matrices)
        merged = train_table.merge(
            other_table,
            on=["marker_id", "marker"],
            how="left",
            suffixes=("_order", "_other"),
        )
        merged["order"] = int(order_index) + 1
        merged["replicated"] = (merged["p_value_other"] < 0.05) & (
            merged["excess_other"] > 0
        )
        frames.append(
            merged[
                [
                    "order",
                    "marker",
                    "matrices_order",
                    "winner_share_order",
                    "excess_order",
                    "p_value_order",
                    "matrices_other",
                    "winner_share_other",
                    "excess_other",
                    "p_value_other",
                    "replicated",
                ]
            ]
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def robustness_table(
    df: pd.DataFrame,
    min_matrices: int,
    top: int,
) -> pd.DataFrame:
    """Top marker per sorted/deep-mode variant."""
    rows = []
    for (sorted_flag, deep_mode), chunk in df.groupby(["sorted", "deep_mode"]):
        table = marker_table(chunk, min_matrices).head(top)
        if table.empty:
            continue
        best = table.iloc[0]
        rows.append(
            {
                "sorted": int(sorted_flag),
                "deep_mode": int(deep_mode),
                "matrices": int(chunk["matrix_id"].nunique()),
                "top_marker": best["marker"],
                "winner_share": best["winner_share"],
                "excess": best["excess"],
                "p_value": best["p_value"],
            }
        )
    return pd.DataFrame(rows)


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
        runs = store.run_stats()

    if df.empty:
        print("В базе нет вхождений маркеров")
        return

    if args.order is not None:
        df = df[df["order_index"] == args.order - 1]
        if df.empty:
            print(f"Нет данных по ордеру {args.order}")
            return

    if args.variant == "sorted":
        df = df[df["sorted"] == 1]
    elif args.variant == "unsorted":
        df = df[df["sorted"] == 0]
    if args.deep_mode is not None:
        df = df[df["deep_mode"] == args.deep_mode]
    if args.matrix_size is not None:
        df = df[df["matrix_size"] == args.matrix_size]
    if df.empty:
        print("Нет данных под выбранные фильтры")
        return

    if args.stride > 1:
        df = df[df["hist_back"] % args.stride == 0]

    print(f"Матриц в базе: {matrices}, маркеров в словаре: {markers}")
    print(
        f"Прогонов: {runs['runs']}, общее время: {runs['total_sec']:.2f} сек"
    )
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

    print("\n== Победители по признаку частотности ==")
    freq = freq_table(df, 1)
    if freq.empty:
        print("Нет данных по частотности")
    else:
        print(freq.to_string(index=False))

    print("\n== Комбинации частотностей победителей по ордерам ==")
    combos = freq_combo_table(df)
    if combos.empty:
        print("Нет комбинаций")
    else:
        print(combos.to_string(index=False))

    if not table.empty:
        best_id = int(table.iloc[0]["marker_id"])
        best_name = str(table.iloc[0]["marker"])
        print(f"\n== Глубины события для {best_name} ==")
        deep = deep_table(df, best_id, min_matrices=3)
        if deep.empty:
            print("Нет данных по глубинам")
        else:
            print(deep.to_string(index=False))

    print(f"\n== Hold-out: train hist_back <= {args.split_hist} ==")
    holdout = holdout_table(df, args.split_hist, args.min_matrices, args.holdout_top)
    if holdout.empty:
        print("Нет данных для hold-out")
    else:
        print(holdout.to_string(index=False))

    print("\n== Кросс-ордерная проверка ==")
    cross = cross_order_table(df, args.min_matrices, args.cross_order_top)
    if cross.empty:
        print("Нет данных для кросс-ордерной проверки")
    else:
        print(cross.to_string(index=False))

    print("\n== Устойчивость к sorted / deep_mode ==")
    robust = robustness_table(df, args.min_matrices, args.top)
    if robust.empty:
        print("Нет данных по вариантам")
    else:
        print(robust.to_string(index=False))


if __name__ == "__main__":
    main()
