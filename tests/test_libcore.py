from __future__ import annotations

import numpy as np
import pytest

import libcore as lc


def test_match_diff_deep() -> None:
    assert lc.matchDiffDeep(0, 0) == 0
    assert lc.matchDiffDeep(3, 0) == 3
    assert lc.matchDiffDeep(3, 1) == 2
    assert lc.matchDiffDeep(0, 1) == 0
    assert lc.matchDiffDeep(3, 2) == 3


def test_create_shapes_and_annotations() -> None:
    shapes, annotations = lc.createShapesAndAnnotations(np.array([2, 5]), -1.0, 3.0)
    assert len(shapes) == 4
    assert len(annotations) == 2
    assert annotations[0]["text"] == "#1:x2"


def test_create_shapes_and_annotations_uses_given_labels() -> None:
    _, annotations = lc.createShapesAndAnnotations(
        np.array([2, 5]), -1.0, 3.0, ["M3", "M7"]
    )
    assert [item["text"] for item in annotations] == ["#1:M3", "#2:M7"]


def test_create_shapes_and_annotations_missing_label_is_a_dash() -> None:
    _, annotations = lc.createShapesAndAnnotations(
        np.array([2, 5]), -1.0, 3.0, ["M3"]
    )
    assert [item["text"] for item in annotations] == ["#1:M3", "#2:—"]


def test_calc_waves_min_max_uses_diff_deep() -> None:
    diff_waves = np.array([[1, 10], [2, 20]])
    matrix_waves = np.array([[3, 30], [4, 40]])
    y_min, y_max = lc.calcWavesMinMax(diff_waves, matrix_waves, 1, 1)
    assert (y_min, y_max) == (1.0, 40.0)


def test_complex_fft_recovers_sine_frequency() -> None:
    x = np.arange(64)
    sine = np.sin(2 * np.pi * 4 * x / 64)
    levels = np.column_stack([sine, sine])
    result = lc.complex_fft(levels, detrend="none")
    peak = int(np.argmax(result["amplitude"][:32, 0]))
    assert peak == 4


def test_complex_fft_detrend_removes_zero_harmonic() -> None:
    x = np.arange(64)
    levels = np.column_stack([3.0 * x + 10.0, 3.0 * x + 10.0])
    result = lc.complex_fft(levels, detrend="linear")
    assert result["amplitude"][0, 0] < 1e-9
    assert result["amplitude"][0, 1] < 1e-9


def test_complex_fft_rejects_unknown_detrend() -> None:
    with pytest.raises(ValueError):
        lc.complex_fft(np.zeros((4, 2)), detrend="cubic")
