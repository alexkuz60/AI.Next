from __future__ import annotations

import base64
import csv
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
import libcore as lc

# ── CSV loading helpers ──────────────────────────────────────────────────────

def _detect_delimiter(sample: str) -> str:
    """Detect the column delimiter from the first lines of a CSV file."""
    try:
        return csv.Sniffer().sniff(sample, delimiters="\t,;").delimiter
    except csv.Error:
        return "\t"


def _parse_numeric_csv(text: str) -> np.ndarray:
    """Parse text into a 2-D integer array, raising a clear error on bad input."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("CSV пуст")

    delimiter = _detect_delimiter("\n".join(lines[:5]))
    try:
        arr = np.loadtxt(lines, delimiter=delimiter)
    except ValueError as exc:
        raise ValueError(
            "Ожидается числовая матрица: только целые числа, "
            "разделитель tab, comma или semicolon"
        ) from exc

    if arr.ndim == 1:
        arr = arr.reshape(1, -1) if len(lines) == 1 else arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("Ожидается двумерная матрица")
    return arr.astype(int)


def _load_csv_as_array(source: str | list[str], delimiter: str | None = None) -> np.ndarray:
    """Load CSV data from a file path or list-of-lines into a numpy int array."""
    if isinstance(source, list):
        text = "\n".join(source)
    else:
        with open(source, encoding="utf-8-sig") as handle:
            text = handle.read()

    if delimiter is not None:
        lines = [line for line in text.splitlines() if line.strip()]
        try:
            arr = np.loadtxt(lines, delimiter=delimiter)
        except ValueError as exc:
            raise ValueError("Ожидается числовая матрица") from exc
        if arr.ndim == 1:
            arr = arr.reshape(1, -1) if len(lines) == 1 else arr.reshape(-1, 1)
        return arr.astype(int)

    return _parse_numeric_csv(text)


def apply_sort(data: np.ndarray, sorted_flag: bool) -> np.ndarray:
    """Return the archive rows sorted left-to-right when the flag is on.

    This is the only place that decides whether a row is sorted, so upload,
    recalculation, collection and the prognosis series always agree.
    """
    return np.sort(data, axis=1) if sorted_flag else data


def _decode_upload(content: str) -> str:
    """Decode a base64 data-URL upload into the text of the archive."""
    if not content or "," not in content:
        raise ValueError("Пустой файл")

    header, content_string = content.split(",", 1)
    if not header.startswith("data:"):
        raise ValueError("Некорректный формат загрузки")

    try:
        decoded = base64.b64decode(content_string, validate=True)
    except Exception as exc:
        raise ValueError("Некорректный base64") from exc

    if len(decoded) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Файл больше {config.MAX_UPLOAD_MB:g} МБ")
    return decoded.decode("utf-8-sig")


def readFileContent(content: str, sorted: bool) -> tuple[np.ndarray, int, int]:
    """Decode a base64-encoded CSV upload and return the raw data array.

    The ``sorted`` argument is kept for callers written before the single
    sorting point; sorting is applied later through :func:`apply_sort`.
    """
    arr_data, matrix_max, max_order, _checksum = readFileContentWithChecksum(
        content, sorted
    )
    return arr_data, matrix_max, max_order


def readFileContentWithChecksum(
    content: str, sorted: bool
) -> tuple[np.ndarray, int, int, str]:
    """Decode an upload once and return the array, its shape and the checksum.

    The upload path needs both the parsed matrix and the checksum of the same
    text; decoding the base64 payload twice doubled the work on large files.
    """
    text = _decode_upload(content)
    arr_data = _parse_numeric_csv(text)
    matrix_max, max_order = arr_data.shape
    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return arr_data, matrix_max, max_order, checksum


def contentChecksum(content: str) -> str:
    """Checksum of an uploaded archive in the same form the journal stores."""
    return hashlib.sha256(_decode_upload(content).encode("utf-8")).hexdigest()


# ── Track helpers ────────────────────────────────────────────────────────────

WIN_TRACK_ICON = "🏆"


def setTrackList(
    track_num: int,
    max_nums: int,
    hist_back: int,
    win_track: int | None = None,
    off_tracks: Sequence[int] = (),
    *,
    win_tracks: Sequence[int | None] = (),
) -> list[dict]:
    """Build the track selector dropdown data list, marking the winner track.

    ``win_tracks`` marks several winners at once: the group window has one
    winner per order, so its row shows four trophies instead of one.

    Tracks in ``off_tracks`` (1-based) are disabled: the dropdown dims them and
    does not let them be picked, so the selector matches the thinned matrix.
    """
    win = int(win_track) if win_track is not None else None
    winners = {int(track) for track in (win_tracks or ()) if track is not None}
    if win is not None:
        winners.add(win)
    off = {int(track) for track in (off_tracks or ())}
    return [
        {
            "label": f"{WIN_TRACK_ICON} Track {i + 1}" if (i + 1) in winners else f"Track {i + 1}",
            "value": str(i + 1),
            "disabled": (i + 1) in off,
        }
        for i in range(max_nums)
    ]


def autoSelectNextTrack(csv_data: np.ndarray, hist_back: int, order: int) -> int:
    """Determine the next track number based on the last row before the matrix window."""
    if hist_back > 0:
        column = 0 if int(order) < 0 else int(order)
        return int(csv_data[hist_back - 1, column]) - 1
    return 0


def winnerTrack(
    csv_data: np.ndarray,
    hist_back: int,
    order: int,
) -> int | None:
    """Return the winner track: the value in row ``hist_back - 1`` (0-based).

    That row is the last event of the history window, i.e. the track that
    precedes the matrix.  Only defined for ``hist_back > 0``.
    """
    if hist_back <= 0:
        return None
    row = int(hist_back) - 1
    if row >= csv_data.shape[0]:
        return None
    return int(csv_data[row, order])


def winnerTracks(csv_data: np.ndarray, hist_back: int, orders: int) -> list[int | None]:
    """Winner track of every order in the row before the matrix window."""
    return [winnerTrack(csv_data, hist_back, index) for index in range(int(orders))]


def uploadFileByName(
    file_name: str,
    order: int,
    matrix_size: int,
    hist_back: int,
    sorted: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, int, int, int, int]:
    """Load the default CSV file and prepare the initial matrix slice."""
    csv_data = _load_csv_as_array(file_name)

    max_size = csv_data.shape[0] - hist_back
    max_order = csv_data.shape[1]
    max_nums = int(csv_data.max())

    if matrix_size > max_size:
        matrix_size = max_size

    csv_data = apply_sort(csv_data, sorted)

    matrix_data = np.array(csv_data[hist_back: matrix_size + hist_back, :], dtype=int)

    track_num = autoSelectNextTrack(csv_data, hist_back, order)

    return csv_data, matrix_data, matrix_size, max_size, max_order, max_nums, track_num


# ── FFT helpers ──────────────────────────────────────────────────────────────

def get_fft_window(N: int, window_type: str) -> np.ndarray:
    """Return a window function array for FFT processing.

    ``scipy`` is imported inside the gaussian branch: it costs ~0.6 s of start
    time and the default rectangular window never needs it.
    """
    if window_type == "hamming":
        return np.hamming(N)
    if window_type == "hann":
        return np.hanning(N)
    if window_type == "gaussian":
        from scipy.signal.windows import gaussian

        return gaussian(N, std=0.4 * N)
    return np.ones(N)


def prepare_wave_fft_data(
    levels: np.ndarray,
    window_type: str = "rectangular",
) -> dict[int, dict[str, np.ndarray]]:
    """Compute FFT and wave data for all depth levels."""
    max_x, max_deep = levels.shape

    masks = np.sign(levels)
    levels_float = levels.astype("float")

    window = get_fft_window(max_x, window_type)
    fft_full = np.fft.fft(levels * window[:, None], axis=0)
    log_fft = np.log2(np.abs(fft_full) + 1e-12)

    fft_y = log_fft - log_fft.min(axis=0, keepdims=True)
    masked = fft_y * masks

    fmin = masked.min(axis=0, keepdims=True)
    fmax = masked.max(axis=0, keepdims=True)
    denom = np.where((fmax - fmin) == 0, 1.0, fmax - fmin)
    normalized = np.where(masks != 0, (masked - fmin) / denom, 0.0)

    wmin = levels_float.min(axis=0, keepdims=True)
    wmax = levels_float.max(axis=0, keepdims=True)
    scaled = np.where(
        masks != 0, normalized * (wmax - wmin) + wmin, 0.0
    )

    positive = np.where(scaled >= 0, scaled, 0.0)
    negative = np.where(scaled < 0, scaled, 0.0)

    return {
        c: {"fft_y": np.vstack((positive[:, c], negative[:, c]))}
        for c in range(max_deep)
    }


# ── Track & matrix calculations ──────────────────────────────────────────────

def active_tracks(max_nums: int, off_tracks: Sequence[int] = ()) -> np.ndarray:
    """Boolean mask of the tracks that stay in the matrix (``off_tracks`` 1-based)."""
    mask = np.ones(int(max_nums), dtype=bool)
    for track in off_tracks or ():
        index = int(track) - 1
        if 0 <= index < mask.size:
            mask[index] = False
    return mask


def calcAllTracks(
    order_data: np.ndarray,
    matrix_size: int,
    max_nums: int,
    off_tracks: Sequence[int] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Build one-hot and cumulative-sum track matrices.

    ``order_data`` is either a 1-D window of one order or a 2-D window of
    ``matrix_size`` rows by ``orders`` columns for the group mode: every number
    of a row adds one to its track, so one row contributes as many events as it
    has orders.

    ``off_tracks`` (1-based) are zeroed before the cumulative sum, so a disabled
    track contributes nothing to the waves.  Their columns stay in place (the
    track numbering must not shift), so everything that bins the depths — the
    passport — has to skip them with :func:`active_tracks`; otherwise the zeros
    pile up at deep 0.
    """
    order_data = np.asarray(order_data)
    if order_data.ndim not in (1, 2):
        raise ValueError("order_data должен быть одномерным или двумерным")
    if order_data.shape[0] != matrix_size:
        raise ValueError(
            f"Длина окна {order_data.shape[0]} не совпадает с размером матрицы {matrix_size}"
        )
    if max_nums < 1:
        raise ValueError("max_nums должен быть положительным")
    if order_data.size and (order_data.min() < 1 or order_data.max() > max_nums):
        raise ValueError(f"Значения окна должны быть в диапазоне [1, {max_nums}]")

    mark_tracks = np.zeros((matrix_size, max_nums), dtype=np.int32)
    if order_data.ndim == 1:
        np.put_along_axis(mark_tracks, (order_data - 1)[:, None], 1, axis=1)
    else:
        rows = np.repeat(np.arange(matrix_size), order_data.shape[1])
        mark_tracks[rows, (order_data - 1).ravel()] = 1
    off = ~active_tracks(max_nums, off_tracks)
    if off.any():
        mark_tracks[:, off] = 0
    sum_tracks = np.cumsum(mark_tracks, axis=0, dtype=np.int32)
    return mark_tracks, sum_tracks


def calcLeapPoints(passport: np.ndarray, leap_points: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Build a heatmap of transition points and collect zone boundaries for all tracks."""
    heatmap_leaps = np.zeros_like(passport, dtype=float)
    max_track = len(leap_points)
    leaps_zones: list[np.ndarray] = []

    for tr in range(max_track):
        points = leap_points[tr]
        points_x = points[0, :]
        points_y = points[1, :]
        leaps_zones.append(points_x[1:-1])

        size_x = len(points_x) - 1
        for px in range(1, size_x):
            x = int(points_x[px])
            deep = int(points_y[px])
            heatmap_leaps[x, deep] = tr + 1

    heatmap_leaps = np.where(heatmap_leaps == 0, np.nan, heatmap_leaps)
    return heatmap_leaps.T, leaps_zones


def extract_track_xy(separate_data: np.ndarray, cumulative_data: np.ndarray, track_num: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract (x, y) coordinates for a single track's line on the matrix."""
    tn = track_num - 1
    idx = np.flatnonzero(separate_data[:, tn])
    n = idx.size

    x = np.concatenate(([0], idx, [cumulative_data.shape[0] - 1]))
    y = np.zeros(2, dtype=int)
    if n > 0:
        y_vals = cumulative_data[idx, tn]
        y = np.concatenate(([0], y_vals, [y_vals[-1]]))

    leap_points = np.vstack((x, y))

    new_x: list[int] = []
    new_y: list[int] = []

    for i in range(len(x) - 1):
        if i > 0:
            new_x.append(max(0, int(x[i]) - 1))
            new_y.append(int(y[i]) - 1)
            new_x.append(int(x[i]))
            new_y.append(int(y[i]))
        else:
            new_x.append(int(x[i]))
            new_y.append(int(y[i]))

    new_x.append(len(separate_data) - 1)
    new_y.append(int(y[-1]))

    return np.vstack((new_x, new_y)), leap_points


def extract_all_tracks(
    separate_data: np.ndarray,
    cumulative_data: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract coordinates for all tracks."""
    n_tracks = cumulative_data.shape[1]
    all_tracks: list[np.ndarray] = []
    leap_points: list[np.ndarray] = []
    for i in range(n_tracks):
        arr_t, arr_l = extract_track_xy(separate_data, cumulative_data, i + 1)
        all_tracks.append(arr_t)
        leap_points.append(arr_l)
    return all_tracks, leap_points


def calcPassport(matrix_data: np.ndarray, max_deep: int) -> np.ndarray:
    """Compute the event histogram (passport) for the matrix."""
    matrix_data = np.asarray(matrix_data, dtype=np.int64)
    rows, cols = matrix_data.shape
    if rows == 0 or cols == 0:
        return np.zeros((rows, max_deep), dtype=int)
    if matrix_data.max() >= max_deep:
        raise ValueError("Значения матрицы выходят за пределы max_deep")

    flat = (np.arange(rows, dtype=np.int64)[:, None] * max_deep + matrix_data).ravel()
    return np.bincount(flat, minlength=rows * max_deep).reshape(rows, max_deep)


# ── Deep mode & wave helpers ─────────────────────────────────────────────────

def calcWavesForDeepLevels(passport: np.ndarray, max_deep: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute level and difference waves from the passport histogram."""
    next_val = np.zeros_like(passport)
    next_val[:, :-1] = passport[:, 1:]
    levels = passport - next_val
    diff_waves = passport - levels
    return levels, diff_waves


def homoPrognosis(
    sum_tracks: np.ndarray,
    selected_cells: Sequence[Sequence[int]] = (),
    off_tracks: Sequence[int] = (),
) -> list[float]:
    """Chances built from the picked matrix cells.

    A cell ``[x, deep]`` is passed by every track whose cumulative count at row
    ``x`` equals ``deep``.  Each cell hands out equal shares to the tracks that
    pass through it, so a track crossing several picked cells collects a share
    from each of them.  Disabled tracks are skipped: their zeroed column would
    otherwise pass every ``deep=0`` cell.
    """
    rows, tracks = sum_tracks.shape
    active = active_tracks(tracks, off_tracks)
    weights = np.zeros(tracks, dtype=float)
    total = 0
    for cell in selected_cells:
        x, deep = int(cell[0]), int(cell[1])
        if not (0 <= x < rows and deep >= 0):
            continue
        passing = (sum_tracks[x] == deep) & active
        count = int(passing.sum())
        if count == 0:
            continue
        weights += passing
        total += count
    if total == 0:
        return [0.0] * tracks
    return (weights / total).tolist()


def local_maxima(
    sum_tracks: np.ndarray,
    parity: int | None = None,
    count: int = 11,
    off_tracks: Sequence[int] = (),
) -> list[tuple[int, int]]:
    """Last bumps of the depth distribution, optionally of one parity.

    At every row ``x`` all active tracks form a histogram over their
    cumulative count (the depth).  A cell ``(x, deep)`` is a bump when its bin
    is strictly above both neighbouring bins.  ``parity`` filters the **depth**
    of the bump (``deep % 2``), not the track number; ``None`` keeps both
    parities.  The result keeps the last ``count`` bumps by ``x``.  Disabled
    tracks are left out of the histogram, so their zeroed column does not
    create a bump at deep 0.
    """
    rows, tracks = sum_tracks.shape
    active = active_tracks(tracks, off_tracks)
    cells: list[tuple[int, int]] = []
    for x in range(rows):
        values = sum_tracks[x]
        histogram: dict[int, int] = {}
        for track in range(tracks):
            if not active[track]:
                continue
            deep = int(values[track])
            histogram[deep] = histogram.get(deep, 0) + 1
        deeps = sorted(histogram)
        for index, deep in enumerate(deeps):
            if parity is not None and int(deep) % 2 != int(parity) % 2:
                continue
            left = histogram[deeps[index - 1]] if index > 0 else -1
            right = histogram[deeps[index + 1]] if index + 1 < len(deeps) else -1
            if histogram[deep] > left and histogram[deep] > right:
                cells.append((x, deep))
    cells.sort(key=lambda cell: cell[0], reverse=True)
    return cells[: max(0, int(count))]


def homo_chances(
    sum_tracks: np.ndarray,
    parity: int | None = None,
    count: int = 11,
    off_tracks: Sequence[int] = (),
) -> list[float]:
    """Chances of the last local maxima, normalised to one.

    ``parity=None`` is the full candidate cluster: bumps of both depth parities.
    A concrete parity is kept for sensitivity checks only; display modes must
    not choose it.
    """
    return homoPrognosis(
        sum_tracks,
        local_maxima(sum_tracks, parity, count, off_tracks),
        off_tracks,
    )


# ── Prognosis ────────────────────────────────────────────────────────────────

PAIR_SHIFT = 1


@dataclass(frozen=True, slots=True)
class PairWindow:
    """One marker window of a transition zone pair."""

    deep: int
    pair_role: int
    level: tuple[int, int, int]
    wave: tuple[int, int, int]


def pair_windows(
    matrix_levels: np.ndarray,
    diff_waves: np.ndarray,
    x: int,
    deep: int,
    shift: int = PAIR_SHIFT,
) -> tuple[PairWindow, ...]:
    """Read the two marker windows of one transition zone.

    Role ``0`` is the zone depth ``deep`` read at ``[x-1, x, x+1]``; role ``1``
    is ``deep + 1`` read at ``[x, x+1, x+2]``, i.e. the same history shifted one
    sample forward.  Indices are clamped to the matrix bounds, so the edges
    repeat the border sample instead of wrapping around.  The partner window is
    dropped when ``deep + 1`` is outside ``diff_waves``.
    """
    rows = int(diff_waves.shape[0])
    max_deep = int(diff_waves.shape[1])
    windows: list[PairWindow] = []
    for role in (0, 1):
        level_deep = int(deep) + role
        if level_deep >= max_deep:
            break
        start = int(x) - 1 + role * int(shift)
        idx = [min(max(start + offset, 0), rows - 1) for offset in range(3)]
        windows.append(
            PairWindow(
                deep=level_deep,
                pair_role=role,
                level=tuple(int(matrix_levels[i, level_deep]) for i in idx),
                wave=tuple(int(diff_waves[i, level_deep]) for i in idx),
            )
        )
    return tuple(windows)


def step_lengths(zones: np.ndarray) -> list[int]:
    """Distance from each zone to the next one; the last repeats the previous."""
    count = len(zones)
    if count == 0:
        return []
    if count == 1:
        return [0]
    steps = [int(zones[i + 1]) - int(zones[i]) for i in range(count - 1)]
    return steps + [steps[-1]]


@dataclass(slots=True)
class PrognosisResult:
    """Chances, marker table, raw marker hits and zone coverage of one matrix."""

    chances: list[float]
    mr_table: pd.DataFrame
    occurrences: list[lc.MarkerOccurrence]
    zones_total: int = 0
    zones_marked: int = 0
    pairs_skipped: int = 0


def matchPrognosis(
    diff_waves: np.ndarray,
    matrix_levels: np.ndarray,
    leaps_zones: list[np.ndarray],
    max_nums: int,
    marker_resolver: Callable[[lc.MarkerKey], lc.MarkerRef] | None = None,
    with_table: bool = True,
) -> PrognosisResult:
    """Collect a marker pair for every transition zone and score the chances.

    Every zone is marked, not only the zones where both waves change: the pair
    covers a constant wave, a constant level and a plateau against a plateau.
    ``chances`` keeps the old gate on the zone-depth window, so the metric still
    measures how often both waves move together instead of turning into ``1.0``.

    ``with_table=False`` skips the legacy marker-name table and the
    ``add_matrix_if_not_exists`` scan.  The dense dynamics path needs only
    ``chances`` and ``occurrences``; it must not build a per-x dictionary.
    """
    chances: list[float] = []
    mr_list: list[np.ndarray] = []
    mr_index: dict[bytes, str] = {}
    mr_map: list[list[lc.MarkerHit]] = []
    occurrences: list[lc.MarkerOccurrence] = []
    zones_total = 0
    zones_marked = 0
    pairs_skipped = 0

    tracks_num = len(leaps_zones)
    max_deep = diff_waves.shape[1]

    for tr in range(tracks_num):
        track_zones = leaps_zones[tr]
        n_zones = len(track_zones)
        steps = step_lengths(track_zones)
        deep = 1
        signs_weight = 0
        mr_track_map: list[lc.MarkerHit] = []

        for zone_pos, zone in enumerate(track_zones):
            if deep >= max_deep:
                break
            x = int(zone)
            windows = pair_windows(matrix_levels, diff_waves, x, deep)
            zones_total += 1
            if len(windows) < 2:
                pairs_skipped += 1
            step_len = steps[zone_pos]
            freq_class = lc.gap_freq_class(step_len)

            for window in windows:
                key = lc.marker_key(window.level, window.wave, window.deep)
                if marker_resolver is not None:
                    ref = marker_resolver(key)
                    marker_id, mr_name = ref.id, ref.name
                elif with_table:
                    marker_id = None
                    mr_name = lc.add_matrix_if_not_exists(
                        mr_list,
                        np.array([window.level, window.wave]),
                        mr_index,
                    )
                else:
                    marker_id = None
                    mr_name = ""
                if with_table:
                    mr_track_map.append(
                        lc.MarkerHit(deep=window.deep, name=mr_name)
                    )
                occurrences.append(
                    lc.MarkerOccurrence(
                        track=tr,
                        zone_pos=zone_pos,
                        deep=window.deep,
                        marker_id=marker_id,
                        marker_name=mr_name,
                        matrix=(window.level, window.wave),
                        deep_parity=window.deep % 2,
                        pair_role=window.pair_role,
                        step_len=step_len,
                        freq_class=freq_class,
                        key=key,
                    )
                )
                if window.pair_role == 0:
                    zones_marked += 1

            if windows:
                cp, cc, cn = windows[0].level
                rp, rc, rn = windows[0].wave
                if not (cp == cc == cn) and not (rp == rc == rn):
                    signs_weight += 1

            deep += 1

        track_chance = signs_weight / n_zones if n_zones > 0 else 0.0
        chances.append(track_chance)
        if with_table:
            mr_map.append(mr_track_map)

    mr_table = (
        lc.make_markers_map_with_indices(mr_map, max_nums - 1)
        if with_table
        else pd.DataFrame()
    )
    return PrognosisResult(
        chances=chances,
        mr_table=mr_table,
        occurrences=occurrences,
        zones_total=zones_total,
        zones_marked=zones_marked,
        pairs_skipped=pairs_skipped,
    )


# ── Inverse matrix ───────────────────────────────────────────────────────────

def calcInverseMatrix(
    input_arr: np.ndarray,
    matrix_size: int,
    max_nums: int,
    max_deep: int,
    off_tracks: Sequence[int] = (),
) -> np.ndarray:
    """Compute the inverse (future->past) event matrix."""
    _, arr_matrix_f = calcAllTracks(input_arr, matrix_size, max_nums, off_tracks)
    passport_f = calcPassport(
        arr_matrix_f[:, active_tracks(max_nums, off_tracks)], max_deep
    )
    matrix_f = np.where(passport_f == 0, np.nan, passport_f.astype(float))
    return matrix_f.T
