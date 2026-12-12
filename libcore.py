from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class MarkerRef:
    """Stable dictionary identity of a unique relation matrix."""

    id: int
    name: str


AMPLITUDE_CLASSES = ("Z", "N", "S", "M", "L")
AMPLITUDE_ORDER = {"Z": 0, "N": 1, "S": 2, "M": 3, "L": 4}
AMPLITUDE_BOUNDS = ((0, "Z"), (1, "N"), (2, "S"), (5, "M"))


def amplitude_class(value: int) -> str:
    """Classify a wave sample by magnitude, dropping the sign.

    ``0`` is ``Z``, ``±1`` is ``N``, ``±2`` is ``S``, ``±3..±5`` is ``M`` and
    everything above is ``L``.  Large amplitudes carry no extra information
    because the waves have no vertical drops, so they share one class.
    """
    magnitude = abs(int(value))
    for bound, name in AMPLITUDE_BOUNDS:
        if magnitude <= bound:
            return name
    return "L"


def amplitude_order(value: int) -> int:
    """Signed ordinal of a wave sample: ``0``, ``±1``, ``±2``, ``±3``, ``±4``."""
    order = AMPLITUDE_ORDER[amplitude_class(value)]
    return -order if int(value) < 0 else order


def wave_slope(prev: int, cur: int) -> int:
    """Direction from the previous sample to the current one: ``-1``, ``0``, ``1``."""
    return (int(cur) > int(prev)) - (int(cur) < int(prev))


def zero_crossing(prev: int, cur: int) -> bool:
    """True when two neighbouring samples have opposite non-zero signs."""
    return (int(prev) > 0 > int(cur)) or (int(prev) < 0 < int(cur))


@dataclass(frozen=True, slots=True)
class MarkerKey:
    """Similarity key of a marker: amplitude classes of both waves plus parity.

    ``level`` and ``wave`` hold signed ordinals in ``-4..4`` (see
    :func:`amplitude_order`), so ``±8`` and ``±12`` share a class while ``0``,
    ``±1`` and ``±2`` stay distinct.  The slope is derived from the triple and
    is deliberately not part of the key.
    """

    level: tuple[int, int, int]
    wave: tuple[int, int, int]
    deep_parity: int

    @property
    def signature(self) -> bytes:
        """Deterministic byte key of the marker, stable across runs."""
        codes = (*self.level, *self.wave)
        return bytes(code + 4 for code in codes) + bytes([self.deep_parity & 1])

    def classes(self) -> tuple[str, ...]:
        """Readable class letters of both triples, for logs and tests."""
        return tuple(AMPLITUDE_CLASSES[abs(code)] for code in (*self.level, *self.wave))


def marker_key(level: Sequence[int], wave: Sequence[int], deep: int) -> MarkerKey:
    """Build the similarity key of one marker window."""
    if len(level) != 3 or len(wave) != 3:
        raise ValueError("Окно маркера должно содержать по три отсчёта")
    return MarkerKey(
        level=tuple(amplitude_order(v) for v in level),
        wave=tuple(amplitude_order(v) for v in wave),
        deep_parity=int(deep) % 2,
    )


def marker_key_from_matrix(matrix: object, deep_parity: int = 0) -> MarkerKey:
    """Build a key from a legacy 2x3 relation matrix of raw samples."""
    arr = np.asarray(matrix, dtype=int)
    if arr.shape != (2, 3):
        raise ValueError("Матрица отношений должна быть 2x3")
    return MarkerKey(
        level=tuple(amplitude_order(v) for v in arr[0]),
        wave=tuple(amplitude_order(v) for v in arr[1]),
        deep_parity=int(deep_parity) % 2,
    )


@dataclass(frozen=True, slots=True)
class MarkerOccurrence:
    """One marker hit at a track transition zone.

    ``marker_id`` is the stable dictionary id when a resolver was supplied;
    otherwise it is ``None`` and the marker only has a local name.  ``pair_role``
    is ``0`` for the marker of the zone depth and ``1`` for its partner one
    depth deeper; ``step_len`` is the track step at that depth and
    ``freq_class`` its five-class label.
    """

    track: int
    zone_pos: int
    deep: int
    marker_id: int | None
    marker_name: str
    matrix: tuple[tuple[int, int, int], tuple[int, int, int]]
    deep_parity: int = 0
    pair_role: int = 0
    step_len: int = 0
    freq_class: str = ""
    key: MarkerKey | None = None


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


def track_charge(
    chances: Sequence[float],
    track_len: int,
    matrix_size: int,
) -> list[float]:
    """Charge of every track: its chance divided by its own accumulation speed.

    A track that appears ``track_len`` times in a window of ``matrix_size``
    rows accumulates at ``track_len / matrix_size`` per row, so a chance built
    from equal cells is divided by that speed to compare tracks fairly.
    """
    if matrix_size <= 0 or track_len <= 0:
        return [0.0] * len(chances)
    speed = float(track_len) / float(matrix_size)
    if speed <= 0:
        return [0.0] * len(chances)
    return [float(value) / speed for value in chances]


def complex_fft(
    levels: np.ndarray,
    detrend: str = "linear",
) -> dict[str, np.ndarray]:
    """Complex FFT of every depth column with the trend removed.

    ``detrend="linear"`` subtracts a least-squares line, ``"mean"`` subtracts
    the column mean, ``"none"`` keeps the series.  Amplitude and phase are
    returned separately so the phase picture is not mixed with the magnitude
    normalisation used by the wave plot.
    """
    values = np.asarray(levels, dtype=float)
    if values.ndim != 2:
        raise ValueError("Ожидается матрица уровней (x, deep)")
    rows = values.shape[0]
    if detrend == "linear" and rows > 1:
        x = np.arange(rows, dtype=float)
        x_centered = x - x.mean()
        denom = float((x_centered**2).sum())
        slope = (x_centered[:, None] * (values - values.mean(axis=0))).sum(axis=0) / denom
        trend = values.mean(axis=0) + slope * x_centered[:, None]
        values = values - trend
    elif detrend == "mean":
        values = values - values.mean(axis=0, keepdims=True)
    elif detrend not in ("none", "linear"):
        raise ValueError(f"Неизвестный детренд: {detrend}")

    spectrum = np.fft.fft(values, axis=0)
    return {
        "amplitude": np.abs(spectrum),
        "phase": np.angle(spectrum),
        "real": spectrum.real,
        "imag": spectrum.imag,
    }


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
    labels: Sequence[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Build Plotly shapes and annotations for track transition zones.

    ``labels`` holds the marker name of every zone at the plotted depth; a
    missing or empty label falls back to a dash instead of the x coordinate.
    """
    shapes: list[dict] = []
    annotations: list[dict] = []
    number = 1
    for index, x in enumerate(track_zones):
        shapes.append(
            dict(type="rect", x0=x - 1, x1=x + 1, y0=y_min, y1=y_max,
                 fillcolor="rgba(255,165,0,0.1)", line=dict(width=0.1))
        )
        shapes.append(
            dict(type="line", x0=x, x1=x, y0=y_min, y1=y_max,
                 line=dict(color="orange", width=1, dash="dot"))
        )
        if labels is None:
            text = f"#{number}:x{x}"
        else:
            label = labels[index] if index < len(labels) else None
            text = f"#{number}:{label or '—'}"
        annotations.append(
            dict(x=x, y=y_max, text=text, showarrow=True,
                 arrowhead=1, ax=0, ay=-40, bordercolor="orange", borderwidth=1,
                 bgcolor="rgba(30,30,30,0.5)", font=dict(color="white", size=14))
        )
        number += 1
    return shapes, annotations


def zone_marker_labels(
    occurrences: Sequence[MarkerOccurrence],
    track: int,
    zone_count: int,
) -> list[str]:
    """Marker names of every transition zone of one track; ``—`` if unmarked.

    Only ``pair_role == 0`` is shown: the partner marker of the pair lives in
    the database and must not widen the annotation label.
    """
    names: list[list[str]] = [[] for _ in range(max(0, int(zone_count)))]
    for occurrence in sorted(occurrences, key=lambda occ: occ.deep):
        if occurrence.track != track or not 0 <= occurrence.zone_pos < len(names):
            continue
        if occurrence.pair_role != 0:
            continue
        zone_names = names[occurrence.zone_pos]
        if occurrence.marker_name not in zone_names:
            zone_names.append(occurrence.marker_name)
    return [",".join(zone_names) if zone_names else "—" for zone_names in names]


def positive_top_tracks(
    chances: Sequence[float],
    top_k: int,
) -> tuple[set[int], int]:
    """Return 1-based tracks with positive chance and the comochek size.

    ``top_k`` is a budget, not a promise: if fewer than ``top_k`` tracks have
    a positive chance, only those tracks are returned.  Zero-chance tracks are
    never added to fill the budget.  Ties are broken by track number ascending.
    """
    values = np.asarray(chances, dtype=float)
    if values.size == 0:
        return set(), 0
    order = np.argsort(-values, kind="stable")
    positive = order[values[order] > 0]
    top = positive[: max(0, int(top_k))]
    return {int(index) + 1 for index in top}, int(positive.size)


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
