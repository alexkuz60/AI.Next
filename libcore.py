from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class MarkerRef:
    """Stable dictionary identity of a unique relation matrix."""

    id: int
    name: str


@dataclass(frozen=True, slots=True)
class MarkerOccurrence:
    """One marker hit at a track transition zone.

    ``marker_id`` is the stable dictionary id when a resolver was supplied;
    otherwise it is ``None`` and the marker only has a local name.
    """

    track: int
    zone_pos: int
    deep: int
    marker_id: int | None
    marker_name: str
    matrix: tuple[tuple[int, int, int], tuple[int, int, int]]


@dataclass(frozen=True, slots=True)
class MarkerHit:
    """One marker hit inside a track: the marker name and the depth it was found at."""

    deep: int
    name: str


FREQ_CLASSES = ("repeated", "very_frequent", "normal", "rare", "very_rare")


def track_freq_class(track_len: int, matrix_size: int) -> str:
    """Classify a track by its cycle length inside the matrix window.

    ``track_len`` is the number of occurrences of the number in the window
    (the track length at zero depth).  The average cycle is
    ``matrix_size / track_len`` draws between appearances.
    """
    if matrix_size <= 0 or track_len <= 0:
        return "very_rare"
    cycle = matrix_size / track_len
    if cycle <= 2:
        return "repeated"
    if cycle <= 10:
        return "very_frequent"
    if cycle <= 30:
        return "normal"
    if cycle <= 40:
        return "rare"
    return "very_rare"


GAP_CLASS_BOUNDS = (
    (0, "repeated"),
    (10, "very_frequent"),
    (30, "normal"),
    (40, "rare"),
)


def gap_freq_class(gap: int) -> str:
    """Classify a winner by the number of draws it had not dropped (``gap``).

    ``gap = 0`` is a repeat of the previous draw; the upper bounds are
    inclusive and anything above the last bound is ``very_rare``.
    """
    for bound, name in GAP_CLASS_BOUNDS:
        if gap <= bound:
            return name
    return "very_rare"


def winner_range(
    order_index: int,
    max_nums: int,
    orders: int,
    sorted_flag: bool,
) -> tuple[int, int]:
    """Allowed winner track range for an order (1-based, inclusive).

    In a sorted row of ``orders`` distinct values from ``1..max_nums`` the
    ``order_index``-th value (0-based) lies between ``order_index + 1`` and
    ``max_nums - orders + order_index + 1``.
    """
    if not sorted_flag or orders <= 0:
        return 1, int(max_nums)
    lo = int(order_index) + 1
    hi = int(max_nums) - int(orders) + int(order_index) + 1
    return lo, hi


def _comb(n: int, k: int) -> int:
    """Binomial coefficient that returns 0 outside ``0 <= k <= n``."""
    if k < 0 or n < 0 or k > n:
        return 0
    return comb(int(n), int(k))


def winner_probabilities(
    order_index: int,
    max_nums: int,
    orders: int,
    sorted_flag: bool,
) -> np.ndarray:
    """Exact probability of every track (index 0..max_nums-1) being the winner.

    Without sorting the winner is uniform.  With sorting the winner is the
    ``order_index``-th order statistic of ``orders`` distinct values drawn from
    ``1..max_nums``, so it is *not* uniform over its range: the first order is
    biased towards small numbers.  The null model must use this distribution,
    otherwise low tracks look artificially favourable.
    """
    max_nums = int(max_nums)
    probs = np.zeros(max_nums, dtype=float)
    if max_nums <= 0:
        return probs
    if not sorted_flag or orders <= 0:
        probs[:] = 1.0 / max_nums
        return probs

    n = int(orders)
    j = int(order_index)
    total = _comb(max_nums, n)
    if total <= 0:
        probs[:] = 1.0 / max_nums
        return probs
    for k in range(1, max_nums + 1):
        probs[k - 1] = _comb(k - 1, j) * _comb(max_nums - k, n - 1 - j) / total
    return probs


def matchDiffDeep(deep: int, deep_mode: int) -> int:
    """Return the diff_deep index based on deep_mode.

    Args:
        deep: Current depth level.
        deep_mode: 0=stazis, 1=deep-Y (shift -1), 2=smart.

    Returns:
        Adjusted depth index for the diff_waves lookup.
    """
    if deep_mode == 1 and deep > 0:
        return deep - 1
    return deep


def calcWavesMinMax(w1: np.ndarray, w2: np.ndarray, deep: int, deep_mode: int) -> tuple[float, float]:
    """Compute the shared y-axis range for wave and diff plots.

    ``w1`` is the diff-wave matrix (plotted at ``diff_deep``) and ``w2`` is the
    matrix-wave matrix (plotted at ``deep``), matching ``drawDeepLevelWaves``.
    """
    diff_deep = matchDiffDeep(deep, deep_mode)
    y_min = float(min(w1[:, diff_deep].min(), w2[:, deep].min()))
    y_max = float(max(w1[:, diff_deep].max(), w2[:, deep].max()))
    return y_min, y_max


def createShapesAndAnnotations(
    track_zones: np.ndarray,
    y_min: float,
    y_max: float,
) -> tuple[list[dict], list[dict]]:
    """Build Plotly shapes and annotations for track transition zones."""
    shapes: list[dict] = []
    annotations: list[dict] = []
    number = 1
    for x in track_zones:
        shapes.append(
            dict(type="rect", x0=x - 1, x1=x + 1, y0=y_min, y1=y_max,
                 fillcolor="rgba(255,165,0,0.1)", line=dict(width=0.1))
        )
        shapes.append(
            dict(type="line", x0=x, x1=x, y0=y_min, y1=y_max,
                 line=dict(color="orange", width=1, dash="dot"))
        )
        annotations.append(
            dict(x=x, y=y_max, text=f"#{number}:x{x}", showarrow=True,
                 arrowhead=1, ax=0, ay=-40, bordercolor="orange", borderwidth=1,
                 bgcolor="rgba(30,30,30,0.5)", font=dict(color="white", size=14))
        )
        number += 1
    return shapes, annotations


def chancesToPercentes(chances: list[float]) -> np.ndarray:
    """Convert raw chance scores to percentages that sum to exactly 100."""
    arr_chances = np.array(chances, dtype=float)
    total = float(np.sum(arr_chances))
    if total <= 0:
        return np.zeros_like(arr_chances)

    raw = 100.0 * arr_chances / total
    scaled = raw * 10.0
    floors = np.floor(scaled)
    remainder = int(round(1000 - floors.sum()))
    if remainder > 0:
        order = np.argsort(-(scaled - floors), kind="stable")
        floors[order[:remainder]] += 1
    return floors / 10.0


def matchRelationMatrix(c_data: np.ndarray, r_data: np.ndarray) -> np.ndarray:
    """Build a 2x3 relation matrix describing the local shape of two waves."""
    mr = np.zeros((2, 3), dtype=np.int16)
    mr[0, :] = c_data
    mr[1, :] = r_data
    return mr


def add_matrix_if_not_exists(
    mr_list: list[np.ndarray],
    new_mr: np.ndarray,
    index: dict[bytes, str] | None = None,
) -> str:
    """Add a relation matrix to the list if not already present, return its marker name."""
    key = new_mr.tobytes()
    if index is not None and key in index:
        return index[key]

    for idx, mat in enumerate(mr_list):
        if np.array_equiv(mat, new_mr):
            name = f"M{idx}"
            if index is not None:
                index[key] = name
            return name

    mr_list.append(new_mr)
    name = f"M{len(mr_list) - 1}"
    if index is not None:
        index[key] = name
    return name


def format_markers_map_to_table(markers_map: dict[str, list[dict]], max_track: int) -> pd.DataFrame:
    """Convert the markers map into a pandas DataFrame (tracks x markers)."""
    markers = sorted(markers_map.keys(), key=lambda x: int(x[1:]))
    df = pd.DataFrame(index=range(max_track + 1), columns=markers)
    df.index.name = "track"

    for marker, entries in markers_map.items():
        for entry in entries:
            df.at[entry["track"], marker] = entry["pos"]

    return df.fillna("")


def make_markers_map_with_indices(
    mr_map: list[list[MarkerHit | str]], max_track: int
) -> pd.DataFrame:
    """Build a marker->depth map for all tracks and format as a table.

    Every cell lists the depths at which the marker was found on that track.
    A plain marker name (no depth) falls back to its position in the track
    list, which keeps older callers working.
    """
    result: dict[str, list[dict]] = {}

    for mr_index, mr_list in enumerate(mr_map):
        depths_map: dict[str, list[int]] = {}
        for pos, hit in enumerate(mr_list):
            if isinstance(hit, MarkerHit):
                marker, depth = hit.name, hit.deep
            else:
                marker, depth = hit, pos
            depths_map.setdefault(marker, []).append(int(depth))

        for marker, depths in depths_map.items():
            result.setdefault(marker, []).append({
                "track": mr_index,
                "count": len(depths),
                "pos": depths,
            })

    return format_markers_map_to_table(result, max_track)
