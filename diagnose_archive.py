from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ARCHIVE_PATH = Path("/home/alexkuz60/AI.Next/csv_data/Arhiv-4x20.csv")
N_BALLS = 20
K_DRAW = 4
N_SURR = 500
SEED = 20261213


@dataclass
class ArchiveData:
    draw_ids: np.ndarray
    timestamps: list[datetime]
    delta_hours: np.ndarray
    times_of_day: list[str]
    field1: np.ndarray
    field2: np.ndarray


def load_archive(path: Path = ARCHIVE_PATH) -> ArchiveData:
    with path.open("r", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    rows.reverse()

    n = len(rows)
    draw_ids = np.empty(n, dtype=np.int32)
    timestamps: list[datetime] = []
    times_of_day: list[str] = []
    field1 = np.empty((n, K_DRAW), dtype=np.int16)
    field2 = np.empty((n, K_DRAW), dtype=np.int16)

    for idx, row in enumerate(rows):
        draw_ids[idx] = int(row[0])
        t_str = row[2].strip()
        times_of_day.append(t_str)
        timestamps.append(datetime.strptime(f"{row[1].strip()} {t_str}", "%d.%m.%y %H:%M"))
        field1[idx] = [int(x) for x in row[3:7]]
        field2[idx] = [int(x) for x in row[7:11]]

    delta_hours = np.array(
        [(timestamps[i] - timestamps[i - 1]).total_seconds() / 3600.0 for i in range(1, n)],
        dtype=np.float64,
    )
    return ArchiveData(
        draw_ids=draw_ids,
        timestamps=timestamps,
        delta_hours=delta_hours,
        times_of_day=times_of_day,
        field1=field1,
        field2=field2,
    )


def to_binary_matrix(field: np.ndarray) -> np.ndarray:
    n = field.shape[0]
    mat = np.zeros((n, N_BALLS), dtype=np.uint8)
    rows = np.arange(n)[:, None]
    mat[rows, field - 1] = 1
    return mat


def envelope_summary(observed: float, surrogates: np.ndarray) -> dict[str, float]:
    lo, med, hi = np.quantile(surrogates, [0.025, 0.5, 0.975])
    rank = float(np.mean(surrogates <= observed))
    outside = observed < lo or observed > hi
    return {
        "obs": float(observed),
        "surr_med": float(med),
        "surr_lo": float(lo),
        "surr_hi": float(hi),
        "rank": rank,
        "outside": float(outside),
    }


def generate_uniform_draws(rng: np.random.Generator, n: int) -> np.ndarray:
    # Fast vectorized 4-of-20 without replacement via argpartition on random floats
    scores = rng.random((n, N_BALLS))
    idx = np.argpartition(scores, K_DRAW, axis=1)[:, :K_DRAW]
    # Shuffle order inside each row to preserve random draw order
    return (idx + 1).astype(np.int16)


def block_A_marginals_and_orders(field: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    n = field.shape[0]
    bin_mat = to_binary_matrix(field)
    counts = bin_mat.sum(axis=0).astype(np.float64)
    expected = n * K_DRAW / N_BALLS
    freqs = counts / n

    obs_max_dev = float(np.max(np.abs(counts - expected)))
    obs_l2 = float(np.sum((counts - expected) ** 2))

    # Position x ball table (20 x 4)
    pos_table = np.zeros((N_BALLS, K_DRAW), dtype=np.float64)
    for pos in range(K_DRAW):
        bc = np.bincount(field[:, pos] - 1, minlength=N_BALLS)
        pos_table[:, pos] = bc
    pos_expected = counts[:, None] / K_DRAW
    obs_pos_max_dev = float(np.max(np.abs(pos_table - pos_expected)))
    obs_pos_l2 = float(np.sum((pos_table - pos_expected) ** 2))

    # Surrogates for marginal counts (uniform 4-of-20)
    surr_max_dev = np.empty(N_SURR, dtype=np.float64)
    surr_l2 = np.empty(N_SURR, dtype=np.float64)
    for s in range(N_SURR):
        sim = generate_uniform_draws(rng, n)
        c = np.bincount(sim.ravel() - 1, minlength=N_BALLS).astype(np.float64)
        surr_max_dev[s] = np.max(np.abs(c - expected))
        surr_l2[s] = np.sum((c - expected) ** 2)

    # Surrogates for position bias (permute order within each draw)
    surr_pos_max_dev = np.empty(N_SURR, dtype=np.float64)
    surr_pos_l2 = np.empty(N_SURR, dtype=np.float64)
    for s in range(N_SURR):
        perm = rng.random((n, K_DRAW)).argsort(axis=1)
        shuf = np.take_along_axis(field, perm, axis=1)
        pt = np.zeros((N_BALLS, K_DRAW), dtype=np.float64)
        for pos in range(K_DRAW):
            pt[:, pos] = np.bincount(shuf[:, pos] - 1, minlength=N_BALLS)
        surr_pos_max_dev[s] = np.max(np.abs(pt - pos_expected))
        surr_pos_l2[s] = np.sum((pt - pos_expected) ** 2)

    min_ball = int(np.argmin(counts)) + 1
    max_ball = int(np.argmax(counts)) + 1
    return {
        "counts": counts,
        "freqs": freqs,
        "min_ball": (min_ball, int(counts[min_ball - 1]), float(freqs[min_ball - 1])),
        "max_ball": (max_ball, int(counts[max_ball - 1]), float(freqs[max_ball - 1])),
        "expected": expected,
        "max_dev": envelope_summary(obs_max_dev, surr_max_dev),
        "l2": envelope_summary(obs_l2, surr_l2),
        "pos_table": pos_table,
        "pos_max_dev": envelope_summary(obs_pos_max_dev, surr_pos_max_dev),
        "pos_l2": envelope_summary(obs_pos_l2, surr_pos_l2),
    }


def block_B_transitions(
    field: np.ndarray,
    delta_hours: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = field.shape[0]
    bin_mat = to_binary_matrix(field)

    # Lag-1 overlap |S(t-1) ∩ S(t)|
    overlaps = np.sum(bin_mat[:-1] & bin_mat[1:], axis=1)
    obs_mean_overlap = float(np.mean(overlaps))
    overlap_dist = np.bincount(overlaps, minlength=K_DRAW + 1) / len(overlaps)

    # Slices by delta_hours
    masks = {
        "all": np.ones(n - 1, dtype=bool),
        "dt_1h": delta_hours <= 1.05,
        "dt_2h": (delta_hours > 1.05) & (delta_hours <= 2.05),
        "dt_le_2h": delta_hours <= 2.05,
        "dt_3_6h": (delta_hours > 2.05) & (delta_hours <= 6.5),
        "dt_night_ge_10h": delta_hours >= 10.0,
    }

    # Circular shift surrogates (preserve exact marginal & internal structure of draws)
    shifts = rng.integers(50, n - 50, size=N_SURR)

    slice_stats: dict[str, Any] = {}
    for name, mask in masks.items():
        cnt = int(np.sum(mask))
        obs = float(np.mean(overlaps[mask])) if cnt > 0 else float("nan")
        surr_vals = np.empty(N_SURR, dtype=np.float64)
        for s, sh in enumerate(shifts):
            shifted = np.roll(bin_mat, int(sh), axis=0)
            ov = np.sum(bin_mat[:-1][mask] & shifted[1:][mask], axis=1)
            surr_vals[s] = float(np.mean(ov))
        slice_stats[name] = {"n": cnt, **envelope_summary(obs, surr_vals)}

    # 4x4 order-to-order transition matrix
    def order_matrix(arr_prev: np.ndarray, arr_next: np.ndarray) -> np.ndarray:
        mat = np.zeros((K_DRAW, K_DRAW), dtype=np.float64)
        for i in range(K_DRAW):
            for j in range(K_DRAW):
                mat[i, j] = float(np.mean(arr_prev[:, i] == arr_next[:, j]))
        return mat

    obs_m4 = order_matrix(field[:-1], field[1:])
    obs_diag = float(np.mean(np.diag(obs_m4)))
    obs_anti = float(np.mean([obs_m4[i, K_DRAW - 1 - i] for i in range(K_DRAW)]))
    obs_m4_max_dev = float(np.max(np.abs(obs_m4 - 0.05)))

    surr_diag = np.empty(N_SURR, dtype=np.float64)
    surr_anti = np.empty(N_SURR, dtype=np.float64)
    surr_m4_max_dev = np.empty(N_SURR, dtype=np.float64)
    for s, sh in enumerate(shifts):
        sh_f = np.roll(field, int(sh), axis=0)
        m4 = order_matrix(field[:-1], sh_f[1:])
        surr_diag[s] = np.mean(np.diag(m4))
        surr_anti[s] = np.mean([m4[i, K_DRAW - 1 - i] for i in range(K_DRAW)])
        surr_m4_max_dev[s] = np.max(np.abs(m4 - 0.05))

    # 4x4 separately for short (<=2h) vs night (>=10h)
    short_mask = masks["dt_le_2h"]
    night_mask = masks["dt_night_ge_10h"]
    obs_m4_short = order_matrix(field[:-1][short_mask], field[1:][short_mask])
    obs_m4_night = order_matrix(field[:-1][night_mask], field[1:][night_mask])

    surr_short_max = np.empty(N_SURR, dtype=np.float64)
    surr_night_max = np.empty(N_SURR, dtype=np.float64)
    for s, sh in enumerate(shifts):
        sh_f = np.roll(field, int(sh), axis=0)
        m_s = order_matrix(field[:-1][short_mask], sh_f[1:][short_mask])
        m_n = order_matrix(field[:-1][night_mask], sh_f[1:][night_mask])
        surr_short_max[s] = np.max(np.abs(m_s - 0.05))
        surr_night_max[s] = np.max(np.abs(m_n - 0.05))

    # Lags k = 1..10 overlap
    lag_stats: dict[int, dict[str, float]] = {}
    for lag in range(1, 11):
        obs_lag = float(np.mean(np.sum(bin_mat[:-lag] & bin_mat[lag:], axis=1)))
        surr_lag = np.empty(N_SURR, dtype=np.float64)
        for s, sh in enumerate(shifts):
            shifted = np.roll(bin_mat, int(sh), axis=0)
            surr_lag[s] = float(np.mean(np.sum(bin_mat[:-lag] & shifted[lag:], axis=1)))
        lag_stats[lag] = envelope_summary(obs_lag, surr_lag)

    return {
        "mean_overlap": obs_mean_overlap,
        "overlap_dist": overlap_dist,
        "slices": slice_stats,
        "m4": obs_m4,
        "m4_diag": envelope_summary(obs_diag, surr_diag),
        "m4_anti": envelope_summary(obs_anti, surr_anti),
        "m4_max_dev": envelope_summary(obs_m4_max_dev, surr_m4_max_dev),
        "m4_short": obs_m4_short,
        "m4_short_max_dev": envelope_summary(float(np.max(np.abs(obs_m4_short - 0.05))), surr_short_max),
        "m4_night": obs_m4_night,
        "m4_night_max_dev": envelope_summary(float(np.max(np.abs(obs_m4_night - 0.05))), surr_night_max),
        "lags": lag_stats,
    }


def block_B_cross_drum(field1: np.ndarray, field2: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    n = field1.shape[0]
    b1 = to_binary_matrix(field1)
    b2 = to_binary_matrix(field2)
    shifts = rng.integers(50, n - 50, size=N_SURR)

    same_t = float(np.mean(np.sum(b1 & b2, axis=1)))
    f1_to_f2 = float(np.mean(np.sum(b1[:-1] & b2[1:], axis=1)))
    f2_to_f1 = float(np.mean(np.sum(b2[:-1] & b1[1:], axis=1)))

    surr_same = np.empty(N_SURR, dtype=np.float64)
    surr_12 = np.empty(N_SURR, dtype=np.float64)
    surr_21 = np.empty(N_SURR, dtype=np.float64)
    for s, sh in enumerate(shifts):
        b2s = np.roll(b2, int(sh), axis=0)
        surr_same[s] = float(np.mean(np.sum(b1 & b2s, axis=1)))
        surr_12[s] = float(np.mean(np.sum(b1[:-1] & b2s[1:], axis=1)))
        surr_21[s] = float(np.mean(np.sum(b2s[:-1] & b1[1:], axis=1)))

    # Correlation of marginal ball counts between drum 1 and drum 2
    c1 = b1.sum(axis=0).astype(np.float64)
    c2 = b2.sum(axis=0).astype(np.float64)
    corr_counts = float(np.corrcoef(c1, c2)[0, 1])

    return {
        "same_t": envelope_summary(same_t, surr_same),
        "f1_to_f2": envelope_summary(f1_to_f2, surr_12),
        "f2_to_f1": envelope_summary(f2_to_f1, surr_21),
        "marginal_corr": corr_counts,
    }


def block_C_pairs_and_aggregates(field: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    n = field.shape[0]
    bin_mat = to_binary_matrix(field).astype(np.int32)
    cooc = bin_mat.T @ bin_mat
    tri_idx = np.triu_indices(N_BALLS, k=1)
    pair_counts = cooc[tri_idx].astype(np.float64)
    expected_pair = n * (K_DRAW * (K_DRAW - 1)) / (N_BALLS * (N_BALLS - 1))

    obs_pair_max = float(np.max(pair_counts))
    obs_pair_min = float(np.min(pair_counts))
    obs_pair_l2 = float(np.sum((pair_counts - expected_pair) ** 2))

    surr_pair_max = np.empty(N_SURR, dtype=np.float64)
    surr_pair_min = np.empty(N_SURR, dtype=np.float64)
    surr_pair_l2 = np.empty(N_SURR, dtype=np.float64)
    for s in range(N_SURR):
        sim = generate_uniform_draws(rng, n)
        sb = to_binary_matrix(sim).astype(np.int32)
        sc = (sb.T @ sb)[tri_idx].astype(np.float64)
        surr_pair_max[s] = np.max(sc)
        surr_pair_min[s] = np.min(sc)
        surr_pair_l2[s] = np.sum((sc - expected_pair) ** 2)

    # Consecutive pair repeats: C(|S(t-1) ∩ S(t)|, 2)
    ov = np.sum(bin_mat[:-1] & bin_mat[1:], axis=1)
    obs_pair_rep = float(np.mean(ov * (ov - 1) / 2.0))
    shifts = rng.integers(50, n - 50, size=N_SURR)
    surr_pair_rep = np.empty(N_SURR, dtype=np.float64)
    for s, sh in enumerate(shifts):
        sh_b = np.roll(bin_mat, int(sh), axis=0)
        sov = np.sum(bin_mat[:-1] & sh_b[1:], axis=1)
        surr_pair_rep[s] = float(np.mean(sov * (sov - 1) / 2.0))

    # Draw sum and even count lag-1 autocorrelation
    sums = field.sum(axis=1).astype(np.float64)
    evens = np.sum((field % 2) == 0, axis=1).astype(np.float64)
    obs_sum_ac1 = float(np.corrcoef(sums[:-1], sums[1:])[0, 1])
    obs_even_ac1 = float(np.corrcoef(evens[:-1], evens[1:])[0, 1])

    surr_sum_ac1 = np.empty(N_SURR, dtype=np.float64)
    surr_even_ac1 = np.empty(N_SURR, dtype=np.float64)
    for s, sh in enumerate(shifts):
        sh_s = np.roll(sums, int(sh))
        sh_e = np.roll(evens, int(sh))
        surr_sum_ac1[s] = float(np.corrcoef(sums[:-1], sh_s[1:])[0, 1])
        surr_even_ac1[s] = float(np.corrcoef(evens[:-1], sh_e[1:])[0, 1])

    max_idx = int(np.argmax(pair_counts))
    min_idx = int(np.argmin(pair_counts))
    top_pair = (int(tri_idx[0][max_idx]) + 1, int(tri_idx[1][max_idx]) + 1, int(pair_counts[max_idx]))
    bot_pair = (int(tri_idx[0][min_idx]) + 1, int(tri_idx[1][min_idx]) + 1, int(pair_counts[min_idx]))

    return {
        "expected_pair": expected_pair,
        "top_pair": top_pair,
        "bot_pair": bot_pair,
        "pair_max": envelope_summary(obs_pair_max, surr_pair_max),
        "pair_min": envelope_summary(obs_pair_min, surr_pair_min),
        "pair_l2": envelope_summary(obs_pair_l2, surr_pair_l2),
        "pair_repeat": envelope_summary(obs_pair_rep, surr_pair_rep),
        "sum_ac1": envelope_summary(obs_sum_ac1, surr_sum_ac1),
        "even_ac1": envelope_summary(obs_even_ac1, surr_even_ac1),
    }


def block_D_nonstationarity_and_forward(
    field: np.ndarray,
    timestamps: list[datetime],
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = field.shape[0]
    bin_mat = to_binary_matrix(field).astype(np.float64)
    csum = np.vstack([np.zeros((1, N_BALLS), dtype=np.float64), np.cumsum(bin_mat, axis=0)])

    results: dict[int, Any] = {}
    for w in (50, 100, 240, 500):
        # Rolling frequencies at index t using [t-w : t] (strictly causal for predicting t)
        roll_counts = csum[w:] - csum[:-w]  # shape (n - w + 1, 20), row k corresponds to window ending at k+w-1
        roll_freq = roll_counts / float(w)
        dev = np.abs(roll_freq - 0.20)
        energy = np.sum((roll_freq - 0.20) ** 2, axis=1)

        obs_max_dev = float(np.max(dev))
        obs_q95_energy = float(np.quantile(energy, 0.95))
        obs_mean_energy = float(np.mean(energy))

        # Peak date for max deviation
        peak_flat = int(np.argmax(dev))
        peak_t = peak_flat // N_BALLS + w - 1
        peak_ball = peak_flat % N_BALLS + 1
        peak_val = float(roll_freq[peak_t - w + 1, peak_ball - 1])

        # Strictly causal forward test: top-4 and bottom-4 from [t-w : t] evaluated on draw t
        # roll_counts[:-1] predicts bin_mat[w:]
        past_counts = roll_counts[:-1]
        future_bin = bin_mat[w:]
        # Deterministic tie-break: higher count, smaller ball index
        order_desc = np.argsort(-past_counts, axis=1, kind="stable")
        top4_idx = order_desc[:, :4]
        bot4_idx = order_desc[:, -4:]
        rows = np.arange(future_bin.shape[0])[:, None]
        obs_top4_hits = float(np.mean(np.sum(future_bin[rows, top4_idx], axis=1)))
        obs_bot4_hits = float(np.mean(np.sum(future_bin[rows, bot4_idx], axis=1)))

        # Surrogates: uniform 4-of-20 of same length n (preserves exact Slutsky-Yule overlap!)
        surr_max_dev = np.empty(N_SURR, dtype=np.float64)
        surr_q95_energy = np.empty(N_SURR, dtype=np.float64)
        surr_mean_energy = np.empty(N_SURR, dtype=np.float64)
        surr_top4 = np.empty(N_SURR, dtype=np.float64)
        surr_bot4 = np.empty(N_SURR, dtype=np.float64)
        # Use 200 surrogates here for speed while keeping clean 2.5%-97.5% envelope
        n_s = 200
        for s in range(n_s):
            sim = generate_uniform_draws(rng, n)
            sb = to_binary_matrix(sim).astype(np.float64)
            sc = np.vstack([np.zeros((1, N_BALLS), dtype=np.float64), np.cumsum(sb, axis=0)])
            rc = sc[w:] - sc[:-w]
            rf = rc / float(w)
            en = np.sum((rf - 0.20) ** 2, axis=1)
            surr_max_dev[s] = np.max(np.abs(rf - 0.20))
            surr_q95_energy[s] = np.quantile(en, 0.95)
            surr_mean_energy[s] = np.mean(en)
            ord_d = np.argsort(-rc[:-1], axis=1, kind="stable")
            fb = sb[w:]
            surr_top4[s] = np.mean(np.sum(fb[rows, ord_d[:, :4]], axis=1))
            surr_bot4[s] = np.mean(np.sum(fb[rows, ord_d[:, -4:]], axis=1))

        results[w] = {
            "max_dev": envelope_summary(obs_max_dev, surr_max_dev[:n_s]),
            "q95_energy": envelope_summary(obs_q95_energy, surr_q95_energy[:n_s]),
            "mean_energy": envelope_summary(obs_mean_energy, surr_mean_energy[:n_s]),
            "peak_info": (timestamps[peak_t].strftime("%Y-%m-%d %H:%M"), peak_ball, peak_val),
            "forward_top4": envelope_summary(obs_top4_hits, surr_top4[:n_s]),
            "forward_bot4": envelope_summary(obs_bot4_hits, surr_bot4[:n_s]),
        }

    return results


def block_E_schedule_and_eras(data: ArchiveData) -> dict[str, Any]:
    # Group by year-half to inspect schedule evolution and stability
    eras: dict[str, list[int]] = {}
    for idx, ts in enumerate(data.timestamps):
        half = "H1" if ts.month <= 6 else "H2"
        key = f"{ts.year}-{half}"
        eras.setdefault(key, []).append(idx)

    b1 = to_binary_matrix(data.field1)
    b2 = to_binary_matrix(data.field2)
    era_rows = []
    for key, idxs in eras.items():
        i0, i1 = idxs[0], idxs[-1]
        sub1 = b1[i0 : i1 + 1]
        sub2 = b2[i0 : i1 + 1]
        ov1 = float(np.mean(np.sum(sub1[:-1] & sub1[1:], axis=1)))
        ov2 = float(np.mean(np.sum(sub2[:-1] & sub2[1:], axis=1)))
        times = sorted(set(data.times_of_day[i0 : i1 + 1]))
        days = max(1.0, (data.timestamps[i1] - data.timestamps[i0]).total_seconds() / 86400.0)
        era_rows.append(
            {
                "era": key,
                "n": len(idxs),
                "draws_per_day": len(idxs) / days,
                "times": ",".join(times),
                "ov1": ov1,
                "ov2": ov2,
            }
        )

    # Time-of-day overlap (previous draw -> draw at this time)
    tod_stats = {}
    ov1_all = np.sum(b1[:-1] & b1[1:], axis=1)
    ov2_all = np.sum(b2[:-1] & b2[1:], axis=1)
    for t_str in sorted(set(data.times_of_day)):
        mask = np.array([t == t_str for t in data.times_of_day[1:]], dtype=bool)
        cnt = int(np.sum(mask))
        if cnt < 20:
            continue
        tod_stats[t_str] = {
            "n": cnt,
            "ov1": float(np.mean(ov1_all[mask])),
            "ov2": float(np.mean(ov2_all[mask])),
        }

    # Long maintenance pauses >= 36h
    pause_mask = data.delta_hours >= 36.0
    pause_cnt = int(np.sum(pause_mask))
    pause_ov1 = float(np.mean(ov1_all[pause_mask])) if pause_cnt else float("nan")
    pause_ov2 = float(np.mean(ov2_all[pause_mask])) if pause_cnt else float("nan")

    return {
        "eras": era_rows,
        "tod": tod_stats,
        "pauses": {"n": pause_cnt, "ov1": pause_ov1, "ov2": pause_ov2},
    }


def block_F_fourier_spectrum(field: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    n = field.shape[0]
    bin_mat = to_binary_matrix(field).astype(np.float64)
    centered = bin_mat - bin_mat.mean(axis=0, keepdims=True)
    # Real FFT power normalized by variance * n (periodogram)
    spec = np.abs(np.fft.rfft(centered, axis=0)) ** 2 / (n * 0.16)
    spec = spec[1:]  # drop DC component
    obs_max_power = float(np.max(spec))
    flat_idx = int(np.argmax(spec))
    freq_idx = flat_idx // N_BALLS + 1
    ball_idx = flat_idx % N_BALLS + 1
    period = n / float(freq_idx)

    n_s = 200
    surr_max = np.empty(n_s, dtype=np.float64)
    for s in range(n_s):
        sim = generate_uniform_draws(rng, n)
        sb = to_binary_matrix(sim).astype(np.float64)
        sc = sb - sb.mean(axis=0, keepdims=True)
        sp = np.abs(np.fft.rfft(sc, axis=0)) ** 2 / (n * 0.16)
        surr_max[s] = float(np.max(sp[1:]))

    return {
        "max_power": envelope_summary(obs_max_power, surr_max),
        "peak_ball": ball_idx,
        "peak_period_draws": period,
    }


def check_4x20_alignment(data: ArchiveData) -> str:
    p4 = Path("/home/alexkuz60/AI.Next/csv_data/4x20.csv")
    if not p4.exists():
        return "4x20.csv not found"
    with p4.open("r", encoding="utf-8") as handle:
        rows = [list(map(int, line.strip().split())) for line in handle if line.strip()]
    arr = np.array(rows, dtype=np.int16)
    n4 = arr.shape[0]
    if n4 == data.field1.shape[0]:
        if np.array_equal(arr, data.field1):
            return f"exact match with Field 1 chronological ({n4} rows)"
        if np.array_equal(arr, data.field1[::-1]):
            return f"exact match with Field 1 reversed ({n4} rows)"
        if np.array_equal(arr, data.field2):
            return f"exact match with Field 2 chronological ({n4} rows)"
    # Check if subset
    return f"4x20.csv has {n4} rows (first={arr[0].tolist()}, last={arr[-1].tolist()}); Arhiv has {data.field1.shape[0]} rows"


def fmt_env(e: dict[str, float], digits: int = 4) -> str:
    mark = " [OUT]" if e["outside"] else ""
    return f"{e['obs']:.{digits}f} (сурр: {e['surr_med']:.{digits}f} [{e['surr_lo']:.{digits}f}..{e['surr_hi']:.{digits}f}], rank={e['rank']:.3f}){mark}"


def main() -> None:
    data = load_archive()
    rng = np.random.default_rng(SEED)

    print(f"Loaded {len(data.draw_ids)} draws: #{data.draw_ids[0]} ({data.timestamps[0]}) .. #{data.draw_ids[-1]} ({data.timestamps[-1]})")

    a1 = block_A_marginals_and_orders(data.field1, rng)
    a2 = block_A_marginals_and_orders(data.field2, rng)

    b1 = block_B_transitions(data.field1, data.delta_hours, rng)
    b2 = block_B_transitions(data.field2, data.delta_hours, rng)
    bx = block_B_cross_drum(data.field1, data.field2, rng)

    c1 = block_C_pairs_and_aggregates(data.field1, rng)
    c2 = block_C_pairs_and_aggregates(data.field2, rng)

    d1 = block_D_nonstationarity_and_forward(data.field1, data.timestamps, rng)
    d2 = block_D_nonstationarity_and_forward(data.field2, data.timestamps, rng)

    e_sched = block_E_schedule_and_eras(data)
    f1_fft = block_F_fourier_spectrum(data.field1, rng)
    f2_fft = block_F_fourier_spectrum(data.field2, rng)
    align_info = check_4x20_alignment(data)

    print(f"Alignment with 4x20.csv: {align_info}")

    print("\n=== BLOCK A: MARGINALS & ORDER POSITION ===")
    for label, a in (("Field 1", a1), ("Field 2", a2)):
        print(f"[{label}] min={a['min_ball']}, max={a['max_ball']}, exp={a['expected']:.1f}")
        print(f"  max_dev:     {fmt_env(a['max_dev'], 2)}")
        print(f"  L2_counts:   {fmt_env(a['l2'], 1)}")
        print(f"  pos_max_dev: {fmt_env(a['pos_max_dev'], 2)}")
        print(f"  pos_L2:      {fmt_env(a['pos_l2'], 1)}")

    print("\n=== BLOCK B: TRANSITIONS & DELTA_T ===")
    for label, b in (("Field 1", b1), ("Field 2", b2)):
        print(f"[{label}] overlap_dist (0..4): {[round(x, 4) for x in b['overlap_dist']]}")
        for sl_name, sl in b["slices"].items():
            print(f"  slice {sl_name:16s} (n={sl['n']:4d}): {fmt_env(sl, 4)}")
        print(f"  m4 diag:          {fmt_env(b['m4_diag'], 5)}")
        print(f"  m4 anti-diag:     {fmt_env(b['m4_anti'], 5)}")
        print(f"  m4 max_dev:       {fmt_env(b['m4_max_dev'], 5)}")
        print(f"  m4_short max_dev: {fmt_env(b['m4_short_max_dev'], 5)}")
        print(f"  m4_night max_dev: {fmt_env(b['m4_night_max_dev'], 5)}")
        print("  m4 matrix:")
        print(np.round(b["m4"], 4))
        lag_line = ", ".join(
            f"k={k}:{b['lags'][k]['obs']:.4f}{'*' if b['lags'][k]['outside'] else ''}"
            for k in range(1, 11)
        )
        print(f"  lags 1..10: {lag_line}")

    print("\n=== BLOCK B-CROSS: DRUM 1 vs DRUM 2 ===")
    print(f"  same_t overlap: {fmt_env(bx['same_t'], 4)}")
    print(f"  F1(t-1)->F2(t): {fmt_env(bx['f1_to_f2'], 4)}")
    print(f"  F2(t-1)->F1(t): {fmt_env(bx['f2_to_f1'], 4)}")
    print(f"  marginal_corr:  {bx['marginal_corr']:.4f}")

    print("\n=== BLOCK C: PAIRS & DRAW AGGREGATES ===")
    for label, c in (("Field 1", c1), ("Field 2", c2)):
        print(f"[{label}] exp_pair={c['expected_pair']:.2f}, top={c['top_pair']}, bot={c['bot_pair']}")
        print(f"  pair_max:    {fmt_env(c['pair_max'], 1)}")
        print(f"  pair_min:    {fmt_env(c['pair_min'], 1)}")
        print(f"  pair_L2:     {fmt_env(c['pair_l2'], 1)}")
        print(f"  pair_repeat: {fmt_env(c['pair_repeat'], 4)}")
        print(f"  sum_ac1:     {fmt_env(c['sum_ac1'], 4)}")
        print(f"  even_ac1:    {fmt_env(c['even_ac1'], 4)}")

    print("\n=== BLOCK D: NONSTATIONARITY & CAUSAL FORWARD ===")
    for label, d in (("Field 1", d1), ("Field 2", d2)):
        print(f"[{label}]")
        for w, rw in d.items():
            print(f"  W={w:3d}: peak={rw['peak_info']}")
            print(f"    max_dev:      {fmt_env(rw['max_dev'], 4)}")
            print(f"    q95_energy:   {fmt_env(rw['q95_energy'], 5)}")
            print(f"    mean_energy:  {fmt_env(rw['mean_energy'], 5)}")
            print(f"    forward_top4: {fmt_env(rw['forward_top4'], 4)}")
            print(f"    forward_bot4: {fmt_env(rw['forward_bot4'], 4)}")

    print("\n=== BLOCK E: ERAS & TIME OF DAY ===")
    for er in e_sched["eras"]:
        print(f"  {er['era']}: n={er['n']:4d}, draws/day={er['draws_per_day']:.2f}, ov1={er['ov1']:.4f}, ov2={er['ov2']:.4f} | times={er['times']}")
    for t_str, st in e_sched["tod"].items():
        print(f"  TOD {t_str}: n={st['n']:4d}, ov1={st['ov1']:.4f}, ov2={st['ov2']:.4f}")
    p = e_sched["pauses"]
    print(f"  Long pauses >=36h: n={p['n']}, ov1={p['ov1']:.4f}, ov2={p['ov2']:.4f}")

    print("\n=== BLOCK F: FOURIER SPECTRUM OF RAW BALL INDICATORS ===")
    for label, ff in (("Field 1", f1_fft), ("Field 2", f2_fft)):
        print(
            f"[{label}] max_power={fmt_env(ff['max_power'], 3)} "
            f"(ball={ff['peak_ball']}, period={ff['peak_period_draws']:.1f} draws)"
        )


if __name__ == "__main__":
    main()
