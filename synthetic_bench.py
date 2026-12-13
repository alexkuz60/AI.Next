from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import trajectory as tj

N_BALLS = 20
K_DRAW = 4
SEED = 20261213


@dataclass
class SynthSeries:
    name: str
    archive: tj.Archive
    active_groups: list[frozenset[int]]
    sorted_draws: bool


def _weighted_draw_4(rng: np.random.Generator, weights: np.ndarray, sort_draw: bool) -> tuple[int, ...]:
    probs = weights / weights.sum()
    chosen = rng.choice(N_BALLS, size=K_DRAW, replace=False, p=probs) + 1
    if sort_draw:
        chosen.sort()
    return tuple(int(x) for x in chosen)


def generate_series(
    name: str,
    n: int,
    rng: np.random.Generator,
    *,
    boost: float = 1.0,
    regime_len: int = 0,
    group_size: int = 4,
    sort_draws: bool = False,
    two_state_flip: bool = False,
) -> SynthSeries:
    rows: list[tuple[int, ...]] = []
    active_groups: list[frozenset[int]] = []

    if two_state_flip:
        group_a = frozenset({1, 2, 3, 4})
        group_b = frozenset({17, 18, 19, 20})
        current_group = group_a
    elif boost > 1.0:
        current_group = frozenset(int(x) for x in (rng.choice(N_BALLS, size=group_size, replace=False) + 1))
    else:
        current_group = frozenset()

    for t in range(n):
        if boost > 1.0 and regime_len > 0 and t > 0 and (t % regime_len == 0):
            if two_state_flip:
                current_group = group_b if current_group == group_a else group_a
            else:
                # Switch to a disjoint group so mutation is crisp
                others = [b for b in range(1, N_BALLS + 1) if b not in current_group]
                current_group = frozenset(
                    int(x) for x in rng.choice(others, size=group_size, replace=False)
                )

        weights = np.ones(N_BALLS, dtype=np.float64)
        for b in current_group:
            weights[b - 1] = boost
        rows.append(_weighted_draw_4(rng, weights, sort_draw=sort_draws))
        active_groups.append(current_group)

    archive = tj.Archive(path=f"synth:{name}", checksum="synth", rows=tuple(rows))
    return SynthSeries(
        name=name,
        archive=archive,
        active_groups=active_groups,
        sorted_draws=sort_draws,
    )


def evaluate_series(series: SynthSeries, window: int, order: int = 1) -> dict[str, Any]:
    traj = tj.analyze(series.archive, order=order, window=window)
    values = series.archive.order_values(order)
    n = series.archive.size

    # 1. Trajectory Decision (selective prediction)
    dec_total = len(traj.decisions)
    dec_active = 0
    dec_h1 = 0
    dec_any3 = 0
    dec_in_grp = 0

    # 2. Trajectory Wave Leader (every step, no refusal)
    lead_n = 0
    lead_h1 = 0
    lead_any3 = 0
    lead_in_grp = 0

    # 3. Direct Freq-Top1 (argmax of depths in the same window)
    freq_h1 = 0
    freq_any3 = 0
    freq_in_grp = 0

    # 4. Direct Freq-Bottom1 (argmin of depths — check if wave favors peaks near average or tails)
    # Also track mean depth of wave leader vs overall mean depth
    leader_depths: list[int] = []
    freq_depths: list[int] = []

    # 5. EWMA-Top1 (causal exponential moving average with alpha = 2/(W+1))
    alpha = 2.0 / (window + 1.0)
    ewma = np.full(N_BALLS, 1.0 / N_BALLS, dtype=np.float64)
    for idx in range(window):
        ewma *= (1.0 - alpha)
        ewma[values[idx] - 1] += alpha
    ewma_h1 = 0
    ewma_any3 = 0
    ewma_in_grp = 0

    # Evaluate only steps where t+3 <= n so horizons 1..3 are all valid
    for frame, lead, dec in zip(traj.frames, traj.leadership, traj.decisions, strict=True):
        t = frame.t  # 1-based; values[t-1] is current draw, future draws are values[t], values[t+1], values[t+2]
        if t > window:
            ewma *= (1.0 - alpha)
            ewma[values[t - 1] - 1] += alpha
        if t + 3 > n:
            continue

        next1 = values[t]
        next3 = (values[t], values[t + 1], values[t + 2])
        # True active group on the NEXT draw (t is 0-based index of draw t+1)
        grp_next = series.active_groups[t] if series.active_groups else frozenset()

        # Trajectory Decision
        if dec.track is not None:
            dec_active += 1
            if dec.track == next1:
                dec_h1 += 1
            if dec.track in next3:
                dec_any3 += 1
            if dec.track in grp_next:
                dec_in_grp += 1

        # Trajectory Wave Leader
        lead_track = lead.leaders[0]
        lead_n += 1
        leader_depths.append(frame.depths[lead_track - 1])
        if lead_track == next1:
            lead_h1 += 1
        if lead_track in next3:
            lead_any3 += 1
        if lead_track in grp_next:
            lead_in_grp += 1

        # Freq-Top1
        best_depth = max(frame.depths)
        freq_track = frame.depths.index(best_depth) + 1
        freq_depths.append(best_depth)
        if freq_track == next1:
            freq_h1 += 1
        if freq_track in next3:
            freq_any3 += 1
        if freq_track in grp_next:
            freq_in_grp += 1

        # EWMA-Top1
        ewma_track = int(np.argmax(ewma)) + 1
        if ewma_track == next1:
            ewma_h1 += 1
        if ewma_track in next3:
            ewma_any3 += 1
        if ewma_track in grp_next:
            ewma_in_grp += 1

    has_grp = any(bool(g) for g in series.active_groups)
    return {
        "n_eval": lead_n,
        "dec_cov": dec_active / max(1, lead_n),
        "dec_n": dec_active,
        "dec_h1": dec_h1 / dec_active if dec_active else float("nan"),
        "dec_any3": dec_any3 / dec_active if dec_active else float("nan"),
        "dec_grp": (dec_in_grp / dec_active if dec_active else float("nan")) if has_grp else float("nan"),
        "lead_h1": lead_h1 / max(1, lead_n),
        "lead_any3": lead_any3 / max(1, lead_n),
        "lead_grp": (lead_in_grp / max(1, lead_n)) if has_grp else float("nan"),
        "lead_mean_depth": float(np.mean(leader_depths)) if leader_depths else float("nan"),
        "freq_h1": freq_h1 / max(1, lead_n),
        "freq_any3": freq_any3 / max(1, lead_n),
        "freq_grp": (freq_in_grp / max(1, lead_n)) if has_grp else float("nan"),
        "freq_mean_depth": float(np.mean(freq_depths)) if freq_depths else float("nan"),
        "ewma_h1": ewma_h1 / max(1, lead_n),
        "ewma_any3": ewma_any3 / max(1, lead_n),
        "ewma_grp": (ewma_in_grp / max(1, lead_n)) if has_grp else float("nan"),
        "episodes_confirmed": sum(1 for ep in traj.episodes if ep.detected is not None),
        "episodes_false_starts": len(tj.false_starts(traj.episodes)),
    }


def fmt(v: float, pct: bool = True) -> str:
    if np.isnan(v):
        return "   —  "
    return f"{v*100:5.2f}%" if pct else f"{v:5.2f}"


def main() -> None:
    rng = np.random.default_rng(SEED)
    n_synth = 3000

    # Real archive 4x20.csv for direct side-by-side baseline
    real_arch = tj.load_archive(Path("/home/alexkuz60/AI.Next/csv_data/4x20.csv"))
    real_series = SynthSeries("REAL_4x20", real_arch, [], sorted_draws=False)

    # 1. Null & Sorting control + Stationary boost + Mutating regimes
    scenarios: list[tuple[SynthSeries, list[int]]] = [
        (real_series, [60, 120, 240]),
        (generate_series("S0_null_unsorted", n_synth, rng, boost=1.0, sort_draws=False), [60, 120, 240]),
        (generate_series("S1_null_SORTED", n_synth, rng, boost=1.0, sort_draws=True), [60, 120, 240]),
        (generate_series("S2_stat_b1.5", n_synth, rng, boost=1.5, regime_len=0), [60, 120, 240]),
        (generate_series("S2_stat_b2.0", n_synth, rng, boost=2.0, regime_len=0), [60, 120, 240]),
        (generate_series("S2_stat_b3.0", n_synth, rng, boost=3.0, regime_len=0), [60, 120, 240]),
        (generate_series("S3_mut_L40_b2.0", n_synth, rng, boost=2.0, regime_len=40), [30, 60, 120, 240]),
        (generate_series("S3_mut_L80_b2.0", n_synth, rng, boost=2.0, regime_len=80), [30, 60, 120, 240]),
        (generate_series("S3_mut_L160_b2.0", n_synth, rng, boost=2.0, regime_len=160), [30, 60, 120, 240]),
        (generate_series("S3_mut_L80_b3.0", n_synth, rng, boost=3.0, regime_len=80), [30, 60, 120, 240]),
        (generate_series("S3_mut_L80_b5.0", n_synth, rng, boost=5.0, regime_len=80), [30, 60, 120, 240]),
        (generate_series("S3_mut_L80_b3.0_SORTED", n_synth, rng, boost=3.0, regime_len=80, sort_draws=True), [60, 120, 240]),
        (generate_series("S4_flip_L60_b2.5", n_synth, rng, boost=2.5, regime_len=60, two_state_flip=True), [30, 60, 120, 240]),
        (generate_series("S4_flip_L120_b2.5", n_synth, rng, boost=2.5, regime_len=120, two_state_flip=True), [30, 60, 120, 240]),
    ]

    header = (
        f"{'Scenario':22s} {'W':>3s} | {'Cov':>6s} | "
        f"{'Dec_h1':>6s} {'Dec_3':>6s} {'DecGrp':>6s} | "
        f"{'Ld_h1':>6s} {'Ld_3':>6s} {'LdGrp':>6s} {'LdDpt':>5s} | "
        f"{'Fr_h1':>6s} {'Fr_3':>6s} {'FrGrp':>6s} {'FrDpt':>5s} | "
        f"{'Ew_h1':>6s} {'EwGrp':>6s}"
    )
    print(header)
    print("-" * len(header))
    for series, windows in scenarios:
        for w in windows:
            r = evaluate_series(series, window=w, order=1)
            print(
                f"{series.name:22s} {w:3d} | {fmt(r['dec_cov'])} | "
                f"{fmt(r['dec_h1'])} {fmt(r['dec_any3'])} {fmt(r['dec_grp'])} | "
                f"{fmt(r['lead_h1'])} {fmt(r['lead_any3'])} {fmt(r['lead_grp'])} {fmt(r['lead_mean_depth'], False)} | "
                f"{fmt(r['freq_h1'])} {fmt(r['freq_any3'])} {fmt(r['freq_grp'])} {fmt(r['freq_mean_depth'], False)} | "
                f"{fmt(r['ewma_h1'])} {fmt(r['ewma_grp'])}"
            )


if __name__ == "__main__":
    main()
