from __future__ import annotations

from collections.abc import Sequence

import numpy as np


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
