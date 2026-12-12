"""Local, conditional hints for the current matrix window.

A hint is not a probability forecast.  It is a short, inspectable statement:
where to look, which wave/marker/regime condition holds, which candidates are
worth attention, and when the hint expires.  Exact marker names are resolved
only for the current anchor window, not stored for every x.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

import config
import libcore as lc
import libdatas as ld
import pipeline
from markers_store import MarkerStore


@dataclass(slots=True)
class HintCard:
    title: str
    lines: list[str]
    tone: str = "blue"


def _entropy(values: np.ndarray) -> float:
    positive = values[values > 0]
    if positive.size == 0:
        return 0.0
    shares = positive / positive.sum()
    if values.size <= 1:
        return 0.0
    return float(-(shares * np.log(shares)).sum() / np.log(values.size))


def _state_card(order_data: np.ndarray, chances: np.ndarray, max_nums: int) -> HintCard:
    top, comochek_size = lc.positive_top_tracks(chances, config.HOMO_TOP_K)
    order = np.argsort(-chances, kind="stable")
    positive = [int(index) for index in order if chances[index] > 0]
    counts = np.bincount(np.asarray(order_data, dtype=int), minlength=max_nums + 1)[1:]
    leader = positive[0] if positive else None
    leader_share = float(chances[leader]) if leader is not None else 0.0
    lower = next(
        (
            float(chances[index])
            for index in positive
            if leader is not None and chances[index] < chances[leader]
        ),
        0.0,
    )
    leader_label = leader + 1 if leader is not None else None
    gap = max(0.0, leader_share - lower)
    candidates = [track for track in sorted(top) if counts[track - 1] >= 2]
    sparse = [track for track in sorted(top) if counts[track - 1] < 2]
    lines = [
        f"комочек: {comochek_size} из {max_nums}; "
        f"энтропия {_entropy(chances):.2f}; отрыв лидера {gap:.3f}",
    ]
    if leader_label is not None:
        lines.append(
            f"лидер: {leader_label} ({leader_share * 100:.1f} %); "
            f"кандидаты top-{config.HOMO_TOP_K}: "
            + ", ".join(str(track) for track in sorted(top))
        )
    if candidates:
        lines.append(
            "не редкие сейчас: "
            + ", ".join(
                f"{track} ({int(counts[track - 1])} раз)" for track in candidates
            )
        )
    if sparse:
        lines.append(
            "редкие/на паузе: " + ", ".join(str(track) for track in sparse)
        )
    return HintCard("Состояние", lines, tone="blue")


def _wave_card(
    levels: np.ndarray,
    diff_waves: np.ndarray,
    sum_tracks: np.ndarray,
    chances: np.ndarray,
    max_nums: int,
) -> HintCard | None:
    rows, depths = levels.shape
    best: tuple[float, int, int, int, int] | None = None
    for depth in range(1, min(7, depths)):
        w1 = levels[:, depth]
        w2 = diff_waves[:, depth]
        for x in range(2, rows - 1):
            if w1[x] <= w1[x - 1] or w1[x] <= w1[x + 1]:
                continue
            if w2[x] >= w1[x]:
                continue
            start = max(0, x - 30)
            signs = np.sign(w1[start : x + 1] - w2[start : x + 1])
            nonzero = signs[signs != 0]
            crossings = int(np.sum(nonzero[1:] != nonzero[:-1]))
            score = float(w1[x] - w2[x]) + 0.05 * crossings
            candidate = (score, depth, x, crossings, start)
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        return None
    _, depth, x, crossings, start = best
    ute = np.flatnonzero(sum_tracks[x, :] == depth) + 1
    at_depth = [
        int(track)
        for track in ute
        if 0 <= int(track) - 1 < chances.size and chances[int(track) - 1] > 0
    ]
    left, right = max(0, x - 5), min(rows - 1, x + 5)
    lines = [
        f"глубина {depth}; локальный максимум w1 в x={x} "
        f"(окно {left}..{right})",
        f"w2 ниже w1; пересечений за окно {start}..{x}: {crossings}",
    ]
    if at_depth:
        lines.append(
            "треки на этой глубине с положительным шансом: "
            + ", ".join(str(track) for track in at_depth[:8])
        )
    else:
        lines.append("на этой глубине сейчас нет положительных треков")
    return HintCard("Волна", lines, tone="cyan")


def _marker_card(core: pipeline.CoreResult, top_tracks: set[int]) -> HintCard | None:
    names: list[str] = []
    families: list[str] = []
    for track in sorted(top_tracks)[:5]:
        zones = core.leaps_zones[track - 1] if track - 1 < len(core.leaps_zones) else []
        if len(zones) == 0:
            continue
        zone_pos = len(zones) - 1
        for occ in core.marker_occurrences:
            if occ.track == track - 1 and occ.zone_pos == zone_pos:
                if occ.marker_name and occ.marker_name not in names:
                    names.append(occ.marker_name)
                if occ.key is not None:
                    family = "|".join(occ.key.classes()) + f"|p{occ.deep_parity % 2}"
                    if family not in families:
                        families.append(family)
    if not names and not families:
        return None
    lines: list[str] = []
    if names:
        lines.append("маркеры текущих зон: " + ", ".join(names[:8]))
    if families:
        lines.append("семейства: " + ", ".join(families[:4]))
    return HintCard("Маркеры", lines, tone="violet")


def _regime_card(
    marker_store: MarkerStore | None,
    order_index: int,
    hist_back: int,
    matrix_size: int,
) -> HintCard | None:
    if marker_store is None:
        return None
    try:
        runs = marker_store.runs_table(1000)
        runs = runs[
            (runs["window_policy"] == "dense")
            & (runs["order_num"] == order_index + 1)
        ]
        if runs.empty:
            return None
        exact = runs[runs["matrix_size"] == int(matrix_size)]
        run = (exact if not exact.empty else runs).iloc[0].to_dict()
        states = marker_store.load_matrix_states(run_id=int(run["id"]))
        states = states[states["order_index"] == order_index]
        row = states[states["hist_back"] == int(hist_back)]
        if row.empty:
            return None
        state = row.iloc[0]
        zones = marker_store.load_zones(run_id=int(run["id"]))
        zones = zones[zones["order_index"] == order_index]
        active = zones[
            (zones["exit_hist_back"] <= int(hist_back))
            & (zones["entry_hist_back"] >= int(hist_back))
        ]
        durations = (
            zones["duration"].astype(float).tolist() if not zones.empty else []
        )
        median = float(np.median(durations)) if durations else None
        lines = [
            f"мутация: {state['mutation_age'] if state['mutation_age'] is not None else '—'} окон назад; "
            f"relative_order={state['relative_order_m'] if state['relative_order_m'] is not None else '—'}",
        ]
        if not active.empty:
            lines.append(
                f"зона активна: {int(active.iloc[0]['duration'])} шагов; "
                f"медиана зон — {median:.1f}" if median is not None else "зона активна"
            )
        else:
            lines.append("зона благоприятности сейчас не активна")
        if median is not None:
            lines.append(f"историческая медиана зоны: {median:.1f} окон")
        return HintCard("Режим", lines, tone="orange")
    except Exception:
        return None


def build_hints(
    data: np.ndarray,
    order_index: int,
    hist_back: int,
    matrix_size: int,
    max_nums: int,
    marker_store: MarkerStore | None = None,
    core: pipeline.CoreResult | None = None,
) -> list[HintCard]:
    """Build 3–5 local hints for one matrix window."""
    order_data = np.asarray(data)[
        int(hist_back) : int(hist_back) + int(matrix_size), int(order_index)
    ]
    if order_data.size != int(matrix_size):
        return []
    if core is None:
        core = pipeline.compute_core(
            order_data,
            int(matrix_size),
            int(max_nums),
            0,
            0,
            marker_resolver=marker_store.resolve if marker_store else None,
            with_fft=False,
        )
    chances = np.asarray(core.homo_chances, dtype=float)
    cards: list[HintCard] = []
    state = _state_card(order_data, chances, int(max_nums))
    cards.append(state)
    top, _ = lc.positive_top_tracks(chances, config.HOMO_TOP_K)
    wave = _wave_card(
        core.matrix_levels,
        core.diff_waves,
        core.sum_tracks,
        chances,
        int(max_nums),
    )
    if wave is not None:
        cards.append(wave)
    marker = _marker_card(core, top)
    if marker is not None:
        cards.append(marker)
    regime = _regime_card(marker_store, int(order_index), int(hist_back), int(matrix_size))
    if regime is not None:
        cards.append(regime)
    expiry = (
        "горизонт 1–3 тиража; сброс — когда w2 пересечёт w1 снизу, "
        "сменится маркерная семья или закроется зона"
    )
    cards.append(HintCard("Срок", [expiry], tone="gray"))
    return cards


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Локальные подсказки AI.Next")
    parser.add_argument("--csv", default=str(config.DEFAULT_CSV))
    parser.add_argument("--db", default=str(config.MARKERS_DB))
    parser.add_argument("--order", type=int, default=1)
    parser.add_argument("--hist-back", type=int, default=1)
    parser.add_argument("--matrix-size", type=int, default=config.PACK_MATRIX_SIZE)
    parser.add_argument("--no-store", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    data = ld._load_csv_as_array(args.csv)
    store = None if args.no_store else MarkerStore(args.db)
    try:
        cards = build_hints(
            data,
            int(args.order) - 1,
            int(args.hist_back),
            int(args.matrix_size),
            int(data.max()),
            marker_store=store,
        )
    finally:
        if store is not None:
            store.close()
    if not cards:
        print("Подсказок нет")
        return 0
    for card in cards:
        print(f"\n[{card.title}]")
        for line in card.lines:
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
