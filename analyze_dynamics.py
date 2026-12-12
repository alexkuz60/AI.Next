"""Report for dense dynamics runs (DB v4).

The default mode compares multi-horizon coverage, orderliness and zone splits
with block and stationary null envelopes.  ``--recurrence`` switches to
conditional recurrence: similar older states predict the next h outcomes.
``--null-runs 0`` keeps the older descriptive-only table.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import pandas as pd

import config
import dynamics
import libcore as lc
import surrogates as sg
from markers_store import MarkerStore


def _chances(raw) -> np.ndarray:
    if isinstance(raw, (bytes, bytearray)):
        return np.frombuffer(raw, dtype=np.float32).astype(float)
    return np.asarray(raw, dtype=float)


def _rank_of(chances: np.ndarray, winner_track: int) -> int:
    if not 1 <= int(winner_track) <= chances.size:
        return chances.size + 1
    order = np.argsort(-chances, kind="stable")
    positions = np.flatnonzero(order == int(winner_track) - 1)
    return int(positions[0]) + 1 if positions.size else chances.size + 1


def _zone_active(zones: pd.DataFrame, hist_back: int) -> bool:
    if zones.empty:
        return False
    return bool(
        ((zones["exit_hist_back"] <= hist_back)
         & (zones["entry_hist_back"] >= hist_back)).any()
    )


def _zone_flags(zones: pd.DataFrame, hists: Sequence[int]) -> np.ndarray:
    """Vectorized zone membership for all state origins."""
    values = np.asarray(hists, dtype=int)
    flags = np.zeros(values.size, dtype=bool)
    if zones.empty:
        return flags
    for row in zones.itertuples(index=False):
        flags |= (values >= int(row.exit_hist_back)) & (
            values <= int(row.entry_hist_back)
        )
    return flags


def report_run(store: MarkerStore, run: dict, top_k: int = 5) -> dict | None:
    run_id = int(run["id"])
    states = store.load_matrix_states(run_id=run_id)
    targets = store.load_targets(run_id=run_id)
    zones = store.load_zones(run_id=run_id)
    if states.empty or targets.empty:
        return None
    order_index = int(states.iloc[0]["order_index"])
    max_nums = int(run["max_nums"])
    top_by_hist: dict[int, set[int]] = {}
    chances_by_hist: dict[int, np.ndarray] = {}
    entropy_by_hist: dict[int, float] = {}
    for row in states.itertuples(index=False):
        values = _chances(row.chances)
        top, _ = lc.positive_top_tracks(values, top_k)
        hist = int(row.hist_back)
        top_by_hist[hist] = top
        chances_by_hist[hist] = values
        entropy_by_hist[hist] = float(row.entropy or 0.0)
    target_by_key = {
        (int(row.hist_back), int(row.horizon)): int(row.winner_track)
        for row in targets.itertuples(index=False)
        if int(row.order_index) == order_index
    }
    zone_flags = _zone_flags(zones, list(top_by_hist))
    zone_by_hist = dict(zip(top_by_hist, zone_flags, strict=True))

    coverage: dict[int, list[float]] = {1: [], 2: [], 3: []}
    baseline: dict[int, list[float]] = {1: [], 2: [], 3: []}
    ranks: dict[int, list[int]] = {1: [], 2: [], 3: []}
    persistence: dict[int, list[float]] = {1: [], 2: [], 3: []}
    zone_cov: dict[int, list[float]] = {1: [], 2: [], 3: []}
    outside_cov: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for hist, top in top_by_hist.items():
        values = chances_by_hist[hist]
        for horizon in (1, 2, 3):
            winner = target_by_key.get((hist, horizon))
            if winner is None:
                continue
            hit = float(winner in top)
            coverage[horizon].append(hit)
            baseline[horizon].append(len(top) / max_nums)
            ranks[horizon].append(_rank_of(values, winner))
            old = top_by_hist.get(hist + 1)
            if old is not None:
                persistence[horizon].append(float(winner in old))
            if zone_by_hist.get(hist, False):
                zone_cov[horizon].append(hit)
            else:
                outside_cov[horizon].append(hit)

    def mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    predicted: list[float] = []
    realized: list[float] = []
    for hist, values in chances_by_hist.items():
        winner = target_by_key.get((hist, 2))
        if winner is None:
            continue
        predicted.append(1.0 - entropy_by_hist[hist])
        realized.append(1.0 - _rank_of(values, winner) / max_nums)
    if len(predicted) >= 3:
        spearman = pd.Series(predicted).corr(
            pd.Series(realized), method="spearman"
        )
        spearman2 = None if pd.isna(spearman) else float(spearman)
    else:
        spearman2 = None

    return {
        "run": run_id,
        "order": order_index + 1,
        "W": int(run["matrix_size"]),
        "states": len(states),
        "targets": len(target_by_key),
        "cov1": mean(coverage[1]),
        "cov2": mean(coverage[2]),
        "cov3": mean(coverage[3]),
        "base": mean(baseline[2]),
        "pers2": mean(persistence[2]),
        "rank2": mean([float(value) for value in ranks[2]]),
        "zone_share": (
            float(np.mean(zone_flags)) if zone_flags.size else None
        ),
        "zone_cov2": mean(zone_cov[2]),
        "out_cov2": mean(outside_cov[2]),
        "spearman2": spearman2,
    }


def _context(
    store: MarkerStore,
    run: dict,
    top_k: int,
    mutation_window: int | None = None,
) -> dict | None:
    run_id = int(run["id"])
    states = store.load_matrix_states(run_id=run_id)
    targets = store.load_targets(run_id=run_id)
    zones = store.load_zones(run_id=run_id)
    if states.empty or targets.empty:
        return None
    if mutation_window is not None:
        mutations = store.load_mutations(run_id=run_id)
        if not mutations.empty:
            records = states.to_dict("records")
            by_hist = {
                int(record["hist_back"]): index
                for index, record in enumerate(records)
            }
            events = []
            for row in mutations.itertuples(index=False):
                index = by_hist.get(int(row.hist_back))
                if index is None:
                    continue
                events.append(
                    {
                        "index": index,
                        "order_index": int(row.order_index),
                        "hist_back": int(row.hist_back),
                        "delta": float(row.delta),
                        "feature": str(row.feature),
                        "method": str(row.method),
                        "version": str(row.version),
                    }
                )
            dynamics.enrich_states(
                records,
                events,
                mutation_window=int(mutation_window),
                zone_threshold=0.7,
                zone_min_duration=3,
            )
            states = states.copy()
            for name in ("mutation_age", "mutation_rate_m", "relative_order_m"):
                states[name] = [record.get(name) for record in records]
    states = states.copy()
    states["coarse_hash"] = [
        dynamics.coarse_state_key(record, int(run["max_nums"]))
        for record in states.to_dict("records")
    ]
    order_index = int(states.iloc[0]["order_index"])
    max_nums = int(run["max_nums"])
    top_by_hist: dict[int, set[int]] = {}
    chances_by_hist: dict[int, np.ndarray] = {}
    entropy_by_hist: dict[int, float] = {}
    hists: list[int] = []
    for row in states.itertuples(index=False):
        values = _chances(row.chances)
        top, _ = lc.positive_top_tracks(values, top_k)
        hist = int(row.hist_back)
        hists.append(hist)
        top_by_hist[hist] = top
        chances_by_hist[hist] = values
        entropy_by_hist[hist] = float(row.entropy or 0.0)
    target_by_key = {
        (int(row.hist_back), int(row.horizon)): int(row.winner_track)
        for row in targets.itertuples(index=False)
        if int(row.order_index) == order_index
    }
    zone_flags = _zone_flags(zones, hists)
    zone_by_hist = dict(zip(hists, zone_flags, strict=True))
    row_winner: dict[int, int] = {}
    for (hist, horizon), winner in target_by_key.items():
        row = hist - horizon
        if row >= 0:
            row_winner[row] = int(winner)
    rows = np.asarray(sorted(row_winner), dtype=int)
    row_values = np.asarray([row_winner[int(row)] for row in rows], dtype=int)
    return {
        "run": run_id,
        "order": order_index + 1,
        "order_index": order_index,
        "W": int(run["matrix_size"]),
        "max_nums": max_nums,
        "hists": hists,
        "top_by_hist": top_by_hist,
        "chances_by_hist": chances_by_hist,
        "entropy_by_hist": entropy_by_hist,
        "target_by_key": target_by_key,
        "zone_by_hist": zone_by_hist,
        "rows": rows,
        "row_values": row_values,
        "states": states,
        "mutation_window": mutation_window,
    }


RECURRENCE_FEATURES = (
    "entropy",
    "herfindahl",
    "comochek_size",
    "top1_share",
    "leader_gap",
    "family_entropy",
    "top_family_share",
    "wave_ac1",
    "wave_smoothness",
    "mutation_age",
    "mutation_rate_m",
    "relative_order_m",
    "jaccard_1",
    "jaccard_3",
)


def _feature_matrix(states: pd.DataFrame) -> np.ndarray:
    """Standardized feature matrix with missing values imputed by columns."""
    matrix = np.empty((len(states), len(RECURRENCE_FEATURES)), dtype=float)
    for index, name in enumerate(RECURRENCE_FEATURES):
        column = pd.to_numeric(states[name], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        finite = np.isfinite(column)
        fill = float(np.median(column[finite])) if finite.any() else 0.0
        column = np.where(finite, column, fill)
        std = float(column.std())
        matrix[:, index] = (column - float(column.mean())) / std if std else 0.0
    return matrix


def _recurrence_neighbors(
    ctx: dict,
    k: int,
    min_gap: int,
    similarity: str = "euclidean",
) -> list[np.ndarray]:
    """Nearest older states with a guard against overlapping windows."""
    hists = np.asarray(ctx["hists"], dtype=int)
    total = len(hists)
    result: list[np.ndarray] = []
    negative = -hists
    matrix: np.ndarray | None = None
    hashes: list[str] | None = None
    if similarity in {"euclidean", "cosine"}:
        matrix = _feature_matrix(ctx["states"])
        if similarity == "cosine":
            norms = np.linalg.norm(matrix, axis=1)
            matrix = matrix / np.where(norms > 0, norms, 1.0)[:, None]
    elif similarity in {"hash", "coarse"}:
        column = "state_hash" if similarity == "hash" else "coarse_hash"
        hashes = ctx["states"][column].astype(str).tolist()
    else:
        raise ValueError(f"Неизвестная метрика близости: {similarity}")

    for index in range(total):
        cutoff = int(
            np.searchsorted(
                negative,
                -(int(hists[index]) + int(min_gap)),
                side="right",
            )
        )
        cutoff = min(cutoff, index)
        if cutoff <= 0:
            result.append(np.asarray([], dtype=int))
            continue
        if hashes is not None:
            candidates = np.asarray(
                [
                    other
                    for other in range(cutoff)
                    if hashes[other] == hashes[index]
                ],
                dtype=int,
            )
            if candidates.size == 0:
                result.append(np.asarray([], dtype=int))
                continue
            nearest = candidates[-max(1, int(k)) :]
            result.append(np.sort(nearest))
            continue
        assert matrix is not None
        if similarity == "cosine":
            distances = 1.0 - matrix[:cutoff] @ matrix[index]
        else:
            distances = np.linalg.norm(matrix[:cutoff] - matrix[index], axis=1)
        take = min(max(1, int(k)), cutoff)
        nearest = np.argpartition(distances, take - 1)[:take]
        result.append(np.sort(nearest))
    return result


def _top_from_winners(
    winners: list[int],
    max_nums: int,
    top_k: int,
) -> tuple[set[int], int]:
    """Positive top tracks of a neighbor outcome distribution."""
    if not winners:
        return set(), 0
    counts = np.bincount(
        np.asarray(winners, dtype=int) - 1,
        minlength=max_nums,
    )
    positive = np.flatnonzero(counts > 0)
    order = positive[np.argsort(-counts[positive], kind="stable")]
    return {int(index) + 1 for index in order[: max(0, int(top_k))]}, len(winners)


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _metrics(ctx: dict, winners: dict[tuple[int, int], int]) -> dict:
    coverage: dict[int, list[float]] = {1: [], 2: [], 3: []}
    baseline: dict[int, list[float]] = {1: [], 2: [], 3: []}
    ranks: dict[int, list[int]] = {1: [], 2: [], 3: []}
    zone_cov: dict[int, list[float]] = {1: [], 2: [], 3: []}
    outside_cov: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for hist in ctx["hists"]:
        top = ctx["top_by_hist"][hist]
        values = ctx["chances_by_hist"][hist]
        for horizon in (1, 2, 3):
            winner = winners.get((hist, horizon))
            if winner is None:
                continue
            hit = float(int(winner) in top)
            coverage[horizon].append(hit)
            baseline[horizon].append(len(top) / ctx["max_nums"])
            ranks[horizon].append(_rank_of(values, int(winner)))
            if ctx["zone_by_hist"].get(hist, False):
                zone_cov[horizon].append(hit)
            else:
                outside_cov[horizon].append(hit)

    spearman: dict[int, float | None] = {}
    for horizon in (1, 2, 3):
        predicted: list[float] = []
        realized: list[float] = []
        for hist in ctx["hists"]:
            winner = winners.get((hist, horizon))
            if winner is None:
                continue
            predicted.append(1.0 - ctx["entropy_by_hist"][hist])
            realized.append(
                1.0 - _rank_of(ctx["chances_by_hist"][hist], int(winner))
                / ctx["max_nums"]
            )
        if len(predicted) >= 3:
            value = pd.Series(predicted).corr(
                pd.Series(realized), method="spearman"
            )
            spearman[horizon] = None if pd.isna(value) else float(value)
        else:
            spearman[horizon] = None
    return {
        "coverage": {h: _mean(values) for h, values in coverage.items()},
        "baseline": {h: _mean(values) for h, values in baseline.items()},
        "zone": {h: _mean(values) for h, values in zone_cov.items()},
        "outside": {h: _mean(values) for h, values in outside_cov.items()},
        "counts": {h: len(values) for h, values in coverage.items()},
        "spearman": spearman,
    }


def _winners_from_rows(ctx: dict, values: np.ndarray) -> dict[tuple[int, int], int]:
    mapping = {
        int(row): int(winner)
        for row, winner in zip(ctx["rows"], values, strict=True)
    }
    result: dict[tuple[int, int], int] = {}
    for hist in ctx["hists"]:
        for horizon in (1, 2, 3):
            row = hist - horizon
            if row in mapping:
                result[(hist, horizon)] = mapping[row]
    return result


def null_report(
    store: MarkerStore,
    run: dict,
    top_k: int = 5,
    null_runs: int = 200,
    block: int | None = None,
    methods: tuple[str, ...] = ("block", "stationary"),
    seed: int = 0,
) -> list[dict]:
    """Compare observed multi-horizon metrics with block/stationary nulls."""
    ctx = _context(store, run, top_k)
    if ctx is None:
        return []
    observed = _metrics(ctx, ctx["target_by_key"])
    block = int(block) if block is not None else 2 * int(ctx["W"])
    rows: list[dict] = []
    for method in methods:
        rng = np.random.default_rng(seed)
        samples: dict[int, dict[str, list[float]]] = {
            1: {"coverage": [], "zone": [], "spearman": []},
            2: {"coverage": [], "zone": [], "spearman": []},
            3: {"coverage": [], "zone": [], "spearman": []},
        }
        for _ in range(max(0, int(null_runs))):
            if method == "block":
                values = sg.block_permute(ctx["row_values"], block, rng)
            elif method == "stationary":
                values = sg.stationary_bootstrap(
                    ctx["row_values"], block, rng
                )
            else:
                raise ValueError(f"Неизвестный null: {method}")
            metrics = _metrics(ctx, _winners_from_rows(ctx, values))
            for horizon in (1, 2, 3):
                if metrics["coverage"][horizon] is not None:
                    samples[horizon]["coverage"].append(
                        float(metrics["coverage"][horizon])
                    )
                if metrics["zone"][horizon] is not None:
                    samples[horizon]["zone"].append(
                        float(metrics["zone"][horizon])
                    )
                if metrics["spearman"][horizon] is not None:
                    samples[horizon]["spearman"].append(
                        float(metrics["spearman"][horizon])
                    )
        for horizon in (1, 2, 3):
            cov = samples[horizon]["coverage"]
            zone = samples[horizon]["zone"]
            spear = samples[horizon]["spearman"]
            rows.append(
                {
                    "run": ctx["run"],
                    "order": ctx["order"],
                    "W": ctx["W"],
                    "h": horizon,
                    "top_k": int(top_k),
                    "method": method,
                    "states": int(observed["counts"][horizon] or 0),
                    "coverage": observed["coverage"][horizon],
                    "baseline": observed["baseline"][horizon],
                    "null_mean": _mean(cov),
                    "null_p05": float(np.quantile(cov, 0.05)) if cov else None,
                    "null_p95": float(np.quantile(cov, 0.95)) if cov else None,
                    "zone_cov": observed["zone"][horizon],
                    "zone_null_mean": _mean(zone),
                    "zone_null_p95": (
                        float(np.quantile(zone, 0.95)) if zone else None
                    ),
                    "spearman": observed["spearman"][horizon],
                    "spearman_null_mean": _mean(spear),
                    "spearman_null_p95": (
                        float(np.quantile(spear, 0.95)) if spear else None
                    ),
                }
            )
    return rows


def dynamics_curve(
    store: MarkerStore,
    run: dict,
    top_k: int = 5,
    horizon: int = 2,
) -> pd.DataFrame:
    """Per-origin curves for the History forecast-favourability chart."""
    ctx = _context(store, run, top_k)
    if ctx is None:
        return pd.DataFrame()
    state_by_hist = {
        int(row.hist_back): row
        for row in ctx["states"].itertuples(index=False)
    }
    rows = []
    for hist in ctx["hists"]:
        state = state_by_hist.get(hist)
        if state is None:
            continue
        top = ctx["top_by_hist"][hist]
        winner = ctx["target_by_key"].get((hist, int(horizon)))
        coverage = None if winner is None else float(int(winner) in top)
        rank_score = (
            None
            if winner is None
            else 1.0 - _rank_of(ctx["chances_by_hist"][hist], int(winner))
            / ctx["max_nums"]
        )
        rows.append(
            {
                "hist_back": int(hist),
                "orderliness": 1.0 - float(state.entropy or 0.0),
                "coverage": coverage,
                "comochek_share": float(state.comochek_size or 0)
                / max(1, ctx["max_nums"]),
                "relative_order": state.relative_order_m,
                "zone": float(ctx["zone_by_hist"].get(hist, False)),
                "rank_score": rank_score,
                "family_entropy": state.family_entropy,
                "leader_gap": state.leader_gap,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("hist_back", ascending=False).reset_index(drop=True)


def orderliness_report(
    store: MarkerStore,
    run: dict,
    top_k: int = 5,
    null_runs: int = 200,
    block: int | None = None,
    methods: tuple[str, ...] = ("block", "stationary"),
    seed: int = 0,
    mutation_window: int = 100,
) -> list[dict]:
    """Use realized orderliness (rank score) as the target instead of hit."""
    ctx = _context(store, run, top_k, mutation_window=mutation_window)
    if ctx is None:
        return []
    observed = _metrics(ctx, ctx["target_by_key"])
    block = int(block) if block is not None else 2 * int(ctx["W"])
    rows: list[dict] = []
    for method in methods:
        rng = np.random.default_rng(seed)
        samples: dict[int, list[float]] = {1: [], 2: [], 3: []}
        for _ in range(max(0, int(null_runs))):
            if method == "block":
                values = sg.block_permute(ctx["row_values"], block, rng)
            elif method == "stationary":
                values = sg.stationary_bootstrap(ctx["row_values"], block, rng)
            else:
                raise ValueError(f"Неизвестный null: {method}")
            metrics = _metrics(ctx, _winners_from_rows(ctx, values))
            for horizon in (1, 2, 3):
                if metrics["spearman"][horizon] is not None:
                    samples[horizon].append(
                        float(metrics["spearman"][horizon])
                    )
        for horizon in (1, 2, 3):
            values = samples[horizon]
            rows.append(
                {
                    "run": ctx["run"],
                    "order": ctx["order"],
                    "W": ctx["W"],
                    "h": horizon,
                    "top_k": int(top_k),
                    "M": int(mutation_window),
                    "method": method,
                    "spearman": observed["spearman"][horizon],
                    "null_mean": _mean(values),
                    "null_p05": float(np.quantile(values, 0.05)) if values else None,
                    "null_p95": float(np.quantile(values, 0.95)) if values else None,
                }
            )
    return rows


def _recurrence_metrics(
    ctx: dict,
    neighbors: list[np.ndarray],
    winners: dict[tuple[int, int], int],
    top_k: int,
) -> dict:
    coverage: dict[int, list[float]] = {1: [], 2: [], 3: []}
    baseline: dict[int, list[float]] = {1: [], 2: [], 3: []}
    k_eff: dict[int, list[float]] = {1: [], 2: [], 3: []}
    hists = ctx["hists"]
    max_nums = ctx["max_nums"]
    for index, hist in enumerate(hists):
        near = neighbors[index]
        if near.size == 0:
            continue
        for horizon in (1, 2, 3):
            current = winners.get((hist, horizon))
            if current is None:
                continue
            values = [
                winners.get((hists[int(other)], horizon))
                for other in near
            ]
            candidates = [int(value) for value in values if value is not None]
            top, used = _top_from_winners(candidates, max_nums, top_k)
            if not top or used == 0:
                continue
            coverage[horizon].append(float(int(current) in top))
            baseline[horizon].append(len(top) / max_nums)
            k_eff[horizon].append(float(used))
    return {
        "coverage": {h: _mean(values) for h, values in coverage.items()},
        "baseline": {h: _mean(values) for h, values in baseline.items()},
        "k_eff": {h: _mean(values) for h, values in k_eff.items()},
        "counts": {h: len(values) for h, values in coverage.items()},
    }


def recurrence_report(
    store: MarkerStore,
    run: dict,
    top_k: int = 5,
    k_neighbors: int = 20,
    null_runs: int = 200,
    block: int | None = None,
    methods: tuple[str, ...] = ("block", "stationary"),
    seed: int = 0,
    mutation_window: int = 100,
    similarity: str = "coarse",
) -> list[dict]:
    """Conditional recurrence: similar older states predict next h outcomes."""
    ctx = _context(store, run, top_k, mutation_window=mutation_window)
    if ctx is None:
        return []
    min_gap = int(ctx["W"]) + 3
    neighbors = _recurrence_neighbors(
        ctx, k_neighbors, min_gap, similarity=similarity
    )
    observed = _recurrence_metrics(ctx, neighbors, ctx["target_by_key"], top_k)
    block = int(block) if block is not None else 2 * int(ctx["W"])
    rows: list[dict] = []
    for method in methods:
        rng = np.random.default_rng(seed)
        samples: dict[int, list[float]] = {1: [], 2: [], 3: []}
        for _ in range(max(0, int(null_runs))):
            if method == "block":
                values = sg.block_permute(ctx["row_values"], block, rng)
            elif method == "stationary":
                values = sg.stationary_bootstrap(ctx["row_values"], block, rng)
            else:
                raise ValueError(f"Неизвестный null: {method}")
            metrics = _recurrence_metrics(
                ctx,
                neighbors,
                _winners_from_rows(ctx, values),
                top_k,
            )
            for horizon in (1, 2, 3):
                if metrics["coverage"][horizon] is not None:
                    samples[horizon].append(
                        float(metrics["coverage"][horizon])
                    )
        for horizon in (1, 2, 3):
            values = samples[horizon]
            rows.append(
                {
                    "run": ctx["run"],
                    "order": ctx["order"],
                    "W": ctx["W"],
                    "h": horizon,
                    "top_k": int(top_k),
                    "k": int(k_neighbors),
                    "M": int(mutation_window),
                    "similarity": similarity,
                    "method": method,
                    "predicted": int(observed["counts"][horizon] or 0),
                    "coverage": observed["coverage"][horizon],
                    "baseline": observed["baseline"][horizon],
                    "k_eff": observed["k_eff"][horizon],
                    "null_mean": _mean(values),
                    "null_p05": float(np.quantile(values, 0.05)) if values else None,
                    "null_p95": float(np.quantile(values, 0.95)) if values else None,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Описательный отчёт по DB v4")
    parser.add_argument("--db", default=str(config.MARKERS_DB))
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--null-runs",
        type=int,
        default=200,
        help="0 — только описательный отчёт без нуля",
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=None,
        help="фильтр по W (60/120/240)",
    )
    parser.add_argument(
        "--mutation-window",
        type=int,
        default=100,
        help="M для relative_order_m/recurrence",
    )
    parser.add_argument(
        "--similarity",
        choices=("coarse", "euclidean", "cosine", "hash"),
        default="coarse",
        help="метрика близости для recurrence (coarse — укрупнённые корзины)",
    )
    parser.add_argument(
        "--block",
        type=int,
        default=None,
        help="средняя длина блока; по умолчанию 2*W",
    )
    parser.add_argument(
        "--null-method",
        choices=("both", "block", "stationary"),
        default="both",
    )
    parser.add_argument(
        "--target",
        choices=("coverage", "orderliness"),
        default="coverage",
        help="target-переменная: hit top-k или realized orderliness",
    )
    parser.add_argument(
        "--recurrence",
        action="store_true",
        help="conditional recurrence вместо статического top-k",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=20,
        help="число прошлых похожих состояний",
    )
    args = parser.parse_args()
    store = MarkerStore(args.db)
    try:
        runs = store.runs_table(1000)
        if args.run_id is not None:
            runs = runs[runs["id"] == int(args.run_id)]
        else:
            runs = runs[
                (runs["window_policy"] == "dense")
                & (runs["matrices_saved"] >= 100)
            ]
            if args.matrix_size is not None:
                runs = runs[runs["matrix_size"] == int(args.matrix_size)]
        rows = []
        methods = (
            ("block", "stationary")
            if args.null_method == "both"
            else (args.null_method,)
        )
        for run in runs.to_dict("records"):
            if args.recurrence:
                rows.extend(
                    recurrence_report(
                        store,
                        run,
                        top_k=args.top_k,
                        k_neighbors=args.k,
                        null_runs=args.null_runs,
                        block=args.block,
                        methods=methods,
                        mutation_window=args.mutation_window,
                        similarity=args.similarity,
                    )
                )
            elif args.target == "orderliness":
                rows.extend(
                    orderliness_report(
                        store,
                        run,
                        top_k=args.top_k,
                        null_runs=args.null_runs,
                        block=args.block,
                        methods=methods,
                        mutation_window=args.mutation_window,
                    )
                )
            elif args.null_runs > 0:
                rows.extend(
                    null_report(
                        store,
                        run,
                        top_k=args.top_k,
                        null_runs=args.null_runs,
                        block=args.block,
                        methods=methods,
                    )
                )
            else:
                result = report_run(store, run, top_k=args.top_k)
                if result is not None:
                    rows.append(result)
    finally:
        store.close()
    if not rows:
        print("Нет данных")
        return 0
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
