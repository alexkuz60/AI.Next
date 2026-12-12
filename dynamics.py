"""Compact dynamics features for the dense x=1 matrix series.

The module deliberately does not store a marker dictionary per origin.  One
call produces the numeric state of one matrix window; the collector writes it
to ``matrix_state`` and keeps exact markers for anchors/clusters only.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

import config
import libcore as lc
import libdatas as ld


@dataclass(slots=True)
class MatrixFeatures:
    """Features and side data of one matrix window."""

    state: dict
    family_keys: set[str]
    top_tracks: set[int]


def _chance_stats(chances: Sequence[float]) -> dict:
    """Distribution statistics of one chance vector."""
    values = np.asarray(chances, dtype=float)
    tracks = values.size
    order = np.argsort(-values, kind="stable")
    positive = [int(index) for index in order if values[index] > 0]
    top, comochek_size = lc.positive_top_tracks(values, config.HOMO_TOP_K)

    if not positive:
        return {
            "entropy": 0.0,
            "herfindahl": 0.0,
            "top1_share": 0.0,
            "top3_share": 0.0,
            "top5_share": 0.0,
            "comochek_size": 0,
            "leader_gap": 0.0,
            "tie_flag": 0,
            "top_tracks": top,
        }

    raw = np.asarray([values[index] for index in positive], dtype=float)
    shares = raw / raw.sum()
    entropy = (
        float(-(shares * np.log(shares)).sum() / np.log(tracks))
        if tracks > 1
        else 0.0
    )
    herfindahl = float((shares * shares).sum())

    leader_value = float(values[positive[0]])
    lower = next(
        (float(values[index]) for index in positive if values[index] < leader_value),
        None,
    )
    tie_flag = int(
        sum(1 for index in positive if float(values[index]) == leader_value) > 1
    )
    return {
        "entropy": entropy,
        "herfindahl": herfindahl,
        "top1_share": float(shares[0]) if shares.size else 0.0,
        "top3_share": float(shares[:3].sum()),
        "top5_share": float(shares[:5].sum()),
        "comochek_size": comochek_size,
        "leader_gap": float(leader_value - lower) if lower is not None else 0.0,
        "tie_flag": tie_flag,
        "top_tracks": top,
    }


def _family_features(occurrences: Sequence[lc.MarkerOccurrence]) -> tuple[float, float, set[str], Counter]:
    """Entropy, top share and keys of the marker-family composition."""
    counts: Counter[str] = Counter()
    for occ in occurrences:
        if occ.key is None:
            continue
        classes = "|".join(occ.key.classes())
        counts[f"{classes}|p{int(occ.deep_parity) % 2}"] += 1
    total = sum(counts.values())
    if total == 0:
        return 0.0, 0.0, set(), counts
    shares = np.asarray(list(counts.values()), dtype=float) / total
    if len(shares) > 1:
        entropy = float(-(shares * np.log(shares)).sum() / np.log(len(shares)))
    else:
        entropy = 0.0
    return entropy, float(shares.max()), set(counts), counts


def _wave_features(levels: np.ndarray) -> tuple[float, float]:
    """Mean lag-one autocorrelation and smoothness of level waves."""
    if levels.shape[0] < 3 or levels.shape[1] == 0:
        return 0.0, 0.0
    ac: list[float] = []
    smooth: list[float] = []
    for depth in range(levels.shape[1]):
        column = np.asarray(levels[:, depth], dtype=float)
        if (
            column.std() > 0
            and column[:-1].std() > 0
            and column[1:].std() > 0
        ):
            ac.append(float(np.corrcoef(column[:-1], column[1:])[0, 1]))
        smooth.append(float(np.mean(np.abs(np.diff(column, n=2)))))
    ac1 = float(np.mean(ac)) if ac else 0.0
    return ac1, float(np.mean(smooth)) if smooth else 0.0


def _zscore(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    std = float(arr.std())
    if std == 0:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


def detect_mutations(
    states: Sequence[dict],
    window: int = 20,
    persistence: int = 3,
    threshold: float = 1.0,
) -> list[dict]:
    """Detect composite mean-shift mutations in the feature series.

    ``states`` must be ordered oldest to newest.  A mutation is a run of at
    least ``persistence`` adjacent boundaries whose standardized feature shift
    exceeds ``threshold``; one event per run is returned.
    """
    window = max(2, int(window))
    persistence = max(1, int(persistence))
    total = len(states)
    if total < 2 * window + persistence:
        return []

    names = ("entropy", "comochek_size", "top1_share", "family_entropy")
    matrix = np.column_stack(
        [_zscore([float(state.get(name) or 0.0) for state in states]) for name in names]
    )
    candidates: list[tuple[int, float]] = []
    for index in range(window, total - window):
        before = matrix[index - window : index].mean(axis=0)
        after = matrix[index : index + window].mean(axis=0)
        distance = float(np.linalg.norm(after - before))
        if distance > threshold:
            candidates.append((index, distance))

    events: list[dict] = []
    run: list[tuple[int, float]] = []
    for item in candidates:
        if run and item[0] - run[-1][0] <= 1:
            run.append(item)
        else:
            if len(run) >= persistence:
                index, delta = max(run, key=lambda value: value[1])
                events.append(
                    {
                        "index": index,
                        "order_index": int(states[index].get("order_index", 0)),
                        "hist_back": int(states[index]["hist_back"]),
                        "delta": float(delta),
                        "feature": "composite",
                        "method": "mean_shift",
                        "version": "1.0",
                    }
                )
            run = [item]
    if len(run) >= persistence:
        index, delta = max(run, key=lambda value: value[1])
        events.append(
            {
                "index": index,
                "order_index": int(states[index].get("order_index", 0)),
                "hist_back": int(states[index]["hist_back"]),
                "delta": float(delta),
                "feature": "composite",
                "method": "mean_shift",
                "version": "1.0",
            }
        )
    return events


def enrich_states(
    states: list[dict],
    mutations: Sequence[dict] | None = None,
    mutation_window: int = 100,
    zone_threshold: float = 0.7,
    zone_min_duration: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Fill mutation/zone fields in place and return mutations and zones."""
    events = list(mutations) if mutations is not None else detect_mutations(states)
    event_indices = [int(event["index"]) for event in events]
    event_indices.sort()
    orderliness = np.asarray(
        [1.0 - float(state.get("entropy") or 0.0) for state in states],
        dtype=float,
    )
    window = max(1, int(mutation_window))

    for index, state in enumerate(states):
        past = [value for value in event_indices if value <= index]
        state["mutation_age"] = (
            index - past[-1] if past else None
        )
        last = past[-window:]
        if not last:
            state["mutation_rate_m"] = None
            state["relative_order_m"] = None
            continue
        span = index - last[0] + 1
        state["mutation_rate_m"] = (
            100.0 * (len(last) - 1) / span if span > 0 else 0.0
        )
        base = orderliness[last]
        current = orderliness[index]
        state["relative_order_m"] = float((base <= current).mean())

    zones: list[dict] = []
    start: int | None = None
    for index, state in enumerate(states):
        relative = state.get("relative_order_m")
        active = relative is not None and float(relative) >= zone_threshold
        if active and start is None:
            start = index
        elif not active and start is not None:
            duration = index - start
            if duration >= int(zone_min_duration):
                segment = states[start:index]
                amplitude = max(
                    float(item["relative_order_m"])
                    for item in segment
                    if item.get("relative_order_m") is not None
                )
                zones.append(
                    {
                        "order_index": int(segment[0]["order_index"]),
                        "entry_hist_back": int(segment[0]["hist_back"]),
                        "exit_hist_back": int(segment[-1]["hist_back"]),
                        "duration": int(duration),
                        "amplitude": float(amplitude),
                        "threshold": float(zone_threshold),
                        "min_duration": int(zone_min_duration),
                    }
                )
            start = None
    if start is not None:
        duration = len(states) - start
        if duration >= int(zone_min_duration):
            segment = states[start:]
            amplitude = max(
                float(item["relative_order_m"])
                for item in segment
                if item.get("relative_order_m") is not None
            )
            zones.append(
                {
                    "order_index": int(segment[0]["order_index"]),
                    "entry_hist_back": int(segment[0]["hist_back"]),
                    "exit_hist_back": int(segment[-1]["hist_back"]),
                    "duration": int(duration),
                    "amplitude": float(amplitude),
                    "threshold": float(zone_threshold),
                    "min_duration": int(zone_min_duration),
                }
            )
    return events, zones


def _coarse_bucket(value: float, bins: int) -> int:
    """Clip a 0..1 value into ``bins`` equal buckets."""
    return max(0, min(int(bins) - 1, int(float(value) * int(bins))))


def coarse_state_key(state: dict, max_nums: int = 20) -> str:
    """Coarse state key from existing features, without adding new ones.

    Exact ``state_hash`` is almost unique on the dense series (zero eligible
    recurrences with the W+3 guard).  This key deliberately coarsens existing
    fields: entropy, comochek share, top-share, family entropy and leader gap.
    It is a lens for recurrence, not a new feature and not a replacement for
    ``state_hash`` provenance.
    """
    entropy = _coarse_bucket(float(state.get("entropy") or 0.0), 10)
    comochek = _coarse_bucket(
        float(state.get("comochek_size") or 0.0) / max(1, int(max_nums)),
        10,
    )
    top1 = _coarse_bucket(float(state.get("top1_share") or 0.0), 5)
    family = _coarse_bucket(float(state.get("family_entropy") or 0.0), 10)
    leader = min(2, int(float(state.get("leader_gap") or 0.0) * 100))
    return f"e{entropy}|c{comochek}|t{top1}|f{family}|g{leader}"


def _state_hash(chances: Sequence[float], counts: Counter) -> str:
    """Stable hash of the chance vector and family composition."""
    values = np.asarray(chances, dtype="<f4").tobytes()
    families = "|".join(
        f"{name}:{counts[name]}" for name in sorted(counts)
    ).encode("utf-8")
    return hashlib.sha256(values + b"::" + families).hexdigest()


def matrix_features(
    order_data: np.ndarray,
    matrix_size: int,
    max_nums: int,
) -> MatrixFeatures:
    """Compute one compact state from a matrix window.

    No marker table and no history-window dictionary are built.  Exact marker
    occurrences are used only to aggregate family shares.
    """
    order_data = np.asarray(order_data)
    mark_tracks, sum_tracks = ld.calcAllTracks(order_data, matrix_size, max_nums)
    max_deep = int(np.max(sum_tracks)) + 1
    active = ld.active_tracks(max_nums)
    passport = ld.calcPassport(sum_tracks[:, active], max_deep)
    _, leap_points = ld.extract_all_tracks(mark_tracks, sum_tracks)
    _, leaps_zones = ld.calcLeapPoints(passport, leap_points)
    levels, diff_waves = ld.calcWavesForDeepLevels(passport, max_deep)
    prognosis = ld.matchPrognosis(
        diff_waves,
        levels,
        leaps_zones,
        max_nums,
        with_table=False,
    )
    chances = np.asarray(
        ld.homo_chances(sum_tracks, count=config.HOMO_MAXIMA),
        dtype=float,
    )
    stats = _chance_stats(chances)
    family_entropy, top_family_share, family_keys, family_counts = (
        _family_features(prognosis.occurrences)
    )
    wave_ac1, wave_smoothness = _wave_features(levels)
    state = {
        "entropy": stats["entropy"],
        "herfindahl": stats["herfindahl"],
        "top1_share": stats["top1_share"],
        "top3_share": stats["top3_share"],
        "top5_share": stats["top5_share"],
        "comochek_size": stats["comochek_size"],
        "leader_gap": stats["leader_gap"],
        "tie_flag": stats["tie_flag"],
        "jaccard_1": None,
        "jaccard_3": None,
        "family_entropy": family_entropy,
        "top_family_share": top_family_share,
        "new_family_rate": 0.0,
        "wave_ac1": wave_ac1,
        "wave_smoothness": wave_smoothness,
        "mutation_age": None,
        "mutation_rate_m": None,
        "relative_order_m": None,
        "state_hash": _state_hash(chances, family_counts),
        "chances": chances.astype(np.float32, copy=False),
    }
    return MatrixFeatures(
        state=state,
        family_keys=family_keys,
        top_tracks=stats["top_tracks"],
    )


def target_rows(
    data: np.ndarray,
    order_index: int,
    hist_back: int,
    horizons: Sequence[int] = (1, 2, 3),
) -> list[dict]:
    """Return outcome rows for the next ``h`` draws of one origin."""
    rows = data.shape[0]
    result: list[dict] = []
    for horizon in sorted({int(value) for value in horizons}):
        row = int(hist_back) - horizon
        if not 0 <= row < rows:
            continue
        result.append(
            {
                "order_index": int(order_index),
                "hist_back": int(hist_back),
                "horizon": horizon,
                "winner_track": int(data[row, order_index]),
            }
        )
    return result


def build_dense_states(
    data: np.ndarray,
    order_index: int,
    matrix_size: int = config.PACK_MATRIX_SIZE,
    max_nums: int | None = None,
    horizons: Sequence[int] = (1, 2, 3),
    limit: int | None = None,
    anchor_every: int = 50,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Build compact states, targets and anchors for one order.

    Origins run from oldest to newest, so ``jaccard_*`` and
    ``new_family_rate`` only look at already processed older windows.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data должен быть двумерным")
    rows = data.shape[0]
    limit_num = int(max_nums) if max_nums is not None else int(data.max())
    max_horizon = max(int(value) for value in horizons)
    min_x = max_horizon + 1
    max_x = rows - int(matrix_size)
    if max_x < min_x:
        return [], [], []
    origins = list(range(max_x, min_x - 1, -1))
    if limit is not None:
        origins = origins[-max(1, int(limit)) :]

    states: list[dict] = []
    targets: list[dict] = []
    previous_families: deque[set[str]] = deque(maxlen=10)
    previous_tops: dict[int, set[int]] = {}

    for hist_back in origins:
        order_data = data[hist_back : hist_back + int(matrix_size), order_index]
        features = matrix_features(order_data, int(matrix_size), limit_num)
        state = {
            "order_index": int(order_index),
            "hist_back": int(hist_back),
            "matrix_size": int(matrix_size),
            **features.state,
        }
        if previous_families:
            known = set().union(*previous_families)
            state["new_family_rate"] = (
                len(features.family_keys - known) / len(features.family_keys)
                if features.family_keys
                else 0.0
            )
        for lag in (1, 3):
            old = previous_tops.get(hist_back + lag)
            if old is None:
                continue
            union = features.top_tracks | old
            state[f"jaccard_{lag}"] = (
                len(features.top_tracks & old) / len(union) if union else 0.0
            )
        previous_tops[hist_back] = features.top_tracks
        previous_families.append(features.family_keys)
        states.append(state)
        targets.extend(
            target_rows(data, order_index, hist_back, horizons)
        )

    anchor_gap = max(int(anchor_every), int(matrix_size) + max_horizon)
    anchors = [
        {
            "order_index": int(order_index),
            "hist_back": int(state["hist_back"]),
            "reason": "grid",
        }
        for state in states
        if int(state["hist_back"]) % anchor_gap == 0
    ]
    return states, targets, anchors


def collect_order(
    data: np.ndarray,
    order_index: int,
    store,
    *,
    archive: str,
    archive_hash: str,
    matrix_size: int = config.PACK_MATRIX_SIZE,
    max_nums: int | None = None,
    horizons: Sequence[int] = (1, 2, 3),
    limit: int | None = None,
    anchor_every: int = 50,
    feature_version: str = "1.0",
    mutation_window: int = 100,
    zone_threshold: float = 0.7,
    zone_min_duration: int = 3,
) -> int:
    """Collect one order into DB v4 and return the run id."""
    started = time.perf_counter()
    states, targets, anchors = build_dense_states(
        data,
        order_index,
        matrix_size=matrix_size,
        max_nums=max_nums,
        horizons=horizons,
        limit=limit,
        anchor_every=anchor_every,
    )
    if not states:
        raise ValueError("Нет допустимых окон для плотного сбора")
    mutations, zones = enrich_states(
        states,
        mutation_window=mutation_window,
        zone_threshold=zone_threshold,
        zone_min_duration=zone_min_duration,
    )
    limit_num = int(max_nums) if max_nums is not None else int(data.max())
    params = {
        "matrix_size": int(matrix_size),
        "horizons": [int(value) for value in horizons],
        "feature_version": feature_version,
        "anchor_every": int(anchor_every),
        "mutation_window": int(mutation_window),
        "zone_threshold": float(zone_threshold),
        "zone_min_duration": int(zone_min_duration),
    }
    run_id = store.start_run(
        archive=archive,
        archive_hash=archive_hash,
        order_index=int(order_index),
        hist_from=int(states[-1]["hist_back"]),
        hist_to=int(states[0]["hist_back"]),
        matrix_size=int(matrix_size),
        max_nums=limit_num,
        orders=int(data.shape[1]),
        stride=1,
        window_policy="dense",
        feature_version=feature_version,
        params_json=json.dumps(params, ensure_ascii=False, sort_keys=True),
    )
    saved = store.save_matrix_states(run_id, states)
    store.save_targets(run_id, targets)
    store.save_mutations(run_id, mutations)
    store.save_zones(run_id, zones)
    if anchors:
        store.save_anchors(run_id, anchors)
    store.finish_run(run_id, saved, time.perf_counter() - started)
    return run_id


def enrich_run(
    store,
    run_id: int,
    *,
    mutation_window: int = 100,
    zone_threshold: float = 0.7,
    zone_min_duration: int = 3,
) -> tuple[int, int, int]:
    """Recompute mutation/zone fields for an already saved dense run."""
    frame = store.load_matrix_states(run_id=int(run_id))
    if frame.empty:
        return 0, 0, 0
    states = frame.to_dict("records")
    mutations, zones = enrich_states(
        states,
        mutation_window=mutation_window,
        zone_threshold=zone_threshold,
        zone_min_duration=zone_min_duration,
    )
    saved = store.save_matrix_states(int(run_id), states)
    store.save_mutations(int(run_id), mutations, replace=True)
    store.save_zones(int(run_id), zones, replace=True)
    return saved, len(mutations), len(zones)


def collect_dense(
    data: np.ndarray,
    store,
    *,
    archive: str,
    archive_hash: str,
    order_indices: Iterable[int] = (0,),
    matrix_size: int = config.PACK_MATRIX_SIZE,
    max_nums: int | None = None,
    horizons: Sequence[int] = (1, 2, 3),
    limit: int | None = None,
    anchor_every: int = 50,
    feature_version: str = "1.0",
    mutation_window: int = 100,
    zone_threshold: float = 0.7,
    zone_min_duration: int = 3,
) -> list[int]:
    """Collect the dense x=1 series for several orders."""
    run_ids: list[int] = []
    for order_index in order_indices:
        run_ids.append(
            collect_order(
                data,
                int(order_index),
                store,
                archive=archive,
                archive_hash=archive_hash,
                matrix_size=matrix_size,
                max_nums=max_nums,
                horizons=horizons,
                limit=limit,
                anchor_every=anchor_every,
                feature_version=feature_version,
                mutation_window=mutation_window,
                zone_threshold=zone_threshold,
                zone_min_duration=zone_min_duration,
            )
        )
    return run_ids
