"""Кластеры благоприятности: семьи маркеров, живущие выше своей локальной базы.

Семья — кортеж классов амплитуды маркера плюс чётность глубины. Кластер
считается по одной семье внутри одного ордера: матрицы идут в хронологическом
порядке (``hist_back`` по убыванию), база — доля матриц семьи, где победитель
попал в трек, по предыдущим ``base_window`` матрицам. Текущая матрица в базу не
входит, поэтому onset читается вперёд.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
import libcore as lc


@dataclass(frozen=True, slots=True)
class ClusterParams:
    """Пороги детектора, зафиксированные до просмотра результата."""

    base_window: int = config.CLUSTER_BASE_WINDOW
    excess_pp: float = config.CLUSTER_EXCESS_PP
    min_duration: int = config.CLUSTER_MIN_DURATION


def family_key(classes: tuple[str, ...], deep_parity: int) -> str:
    """Readable family name: amplitude classes plus depth parity."""
    return "|".join(classes) + f"|p{int(deep_parity) % 2}"


def marker_families(store) -> pd.DataFrame:
    """Map every stored marker to its family key."""
    with store._lock:
        rows = store._conn.execute(
            "SELECT id, l_prev, l_cur, l_next, w_prev, w_cur, w_next, deep_parity "
            "FROM markers"
        ).fetchall()
    records = []
    for row in rows:
        classes = tuple(
            lc.AMPLITUDE_CLASSES[abs(int(value))]
            for value in (
                row["l_prev"],
                row["l_cur"],
                row["l_next"],
                row["w_prev"],
                row["w_cur"],
                row["w_next"],
            )
        )
        records.append(
            {
                "marker_id": int(row["id"]),
                "family_key": family_key(classes, row["deep_parity"]),
            }
        )
    return pd.DataFrame.from_records(records, columns=["marker_id", "family_key"])


def marker_classes(store) -> pd.DataFrame:
    """Map every stored marker to its six amplitude classes."""
    with store._lock:
        rows = store._conn.execute(
            "SELECT id, l_prev, l_cur, l_next, w_prev, w_cur, w_next FROM markers"
        ).fetchall()
    records = []
    for row in rows:
        classes = tuple(
            lc.AMPLITUDE_CLASSES[abs(int(value))]
            for value in (
                row["l_prev"],
                row["l_cur"],
                row["l_next"],
                row["w_prev"],
                row["w_cur"],
                row["w_next"],
            )
        )
        records.append({"marker_id": int(row["id"]), "classes": classes})
    return pd.DataFrame.from_records(records, columns=["marker_id", "classes"])


def _per_matrix(occurrences: pd.DataFrame) -> pd.DataFrame:
    """Collapse occurrences to one row per matrix and family."""
    return (
        occurrences.groupby(
            ["order_index", "matrix_id", "hist_back", "family_key"], as_index=False
        )
        .agg(tracks=("track", "nunique"), winner=("is_winner", "max"))
        .sort_values(["order_index", "family_key", "hist_back"], ascending=[True, True, False])
        .reset_index(drop=True)
    )


def _excess(hits: list[int], window: int) -> list[float]:
    """Excess of each matrix over the mean of the previous ``window`` matrices."""
    out: list[float] = []
    for index, hit in enumerate(hits):
        start = max(0, index - window)
        previous = hits[start:index]
        if not previous:
            out.append(float("nan"))
            continue
        base = sum(previous) / len(previous)
        out.append((hit - base) * 100.0)
    return out


def _clusters_for_series(
    frame: pd.DataFrame, params: ClusterParams
) -> list[dict]:
    """Detect clusters inside one (order, family) series."""
    hits = [int(value) for value in frame["winner"].tolist()]
    excess = _excess(hits, params.base_window)
    rows: list[dict] = []
    index = 0
    total = len(frame)
    while index < total:
        current = excess[index]
        following = excess[index + 1] if index + 1 < total else float("nan")
        if (
            current == current
            and following == following
            and current > params.excess_pp
            and following > params.excess_pp
        ):
            end = index
            while end + 1 < total and excess[end + 1] > 0:
                end += 1
            duration = end - index + 1
            if duration >= params.min_duration:
                amplitude = max(value for value in excess[index : end + 1] if value == value)
                rows.append(
                    {
                        "family_key": frame["family_key"].iloc[index],
                        "order_index": int(frame["order_index"].iloc[index]),
                        "onset_hist_back": int(frame["hist_back"].iloc[index]),
                        "end_hist_back": int(frame["hist_back"].iloc[end]),
                        "duration": int(duration),
                        "amplitude_pp": round(float(amplitude), 2),
                        "decay": "return" if end + 1 < total else "break",
                        "matrix_id": int(frame["matrix_id"].iloc[index]),
                    }
                )
            index = end + 1
            continue
        index += 1
    return rows


def detect_clusters(
    occurrences: pd.DataFrame,
    families: pd.DataFrame,
    params: ClusterParams | None = None,
) -> pd.DataFrame:
    """Detect clusters over every (order, family) series."""
    params = params or ClusterParams()
    columns = [
        "family_key",
        "order_index",
        "onset_hist_back",
        "end_hist_back",
        "duration",
        "amplitude_pp",
        "decay",
        "matrix_id",
    ]
    if occurrences.empty or families.empty:
        return pd.DataFrame(columns=columns)

    merged = occurrences.merge(families, on="marker_id", how="left")
    merged = merged[merged["family_key"].notna()]
    if merged.empty:
        return pd.DataFrame(columns=columns)

    per_matrix = _per_matrix(merged)
    rows: list[dict] = []
    for _, frame in per_matrix.groupby(["order_index", "family_key"], sort=False):
        rows.extend(_clusters_for_series(frame.reset_index(drop=True), params))
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame.from_records(rows, columns=columns)


def family_summary(clusters: pd.DataFrame) -> pd.DataFrame:
    """Aggregate clusters per family."""
    columns = ["family_key", "clusters", "matrices", "mean_duration", "max_amplitude_pp"]
    if clusters.empty:
        return pd.DataFrame(columns=columns)
    grouped = clusters.groupby("family_key", as_index=False).agg(
        clusters=("family_key", "size"),
        matrices=("duration", "sum"),
        mean_duration=("duration", "mean"),
        max_amplitude_pp=("amplitude_pp", "max"),
    )
    grouped["mean_duration"] = grouped["mean_duration"].round(2)
    return grouped.sort_values(
        ["clusters", "max_amplitude_pp"], ascending=[False, False]
    ).reset_index(drop=True)[columns]
