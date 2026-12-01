from __future__ import annotations

import numpy as np

import libdatas as ld


def test_winner_track_uses_last_history_row() -> None:
    data = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    assert ld.winnerTrack(data, 1, 0) == 1
    assert ld.winnerTrack(data, 2, 1) == 4
    assert ld.winnerTrack(data, 3, 0) == 5


def test_winner_track_requires_history() -> None:
    data = np.array([[1, 2], [3, 4]])
    assert ld.winnerTrack(data, 0, 0) is None
    assert ld.winnerTrack(data, 5, 0) is None


def test_set_track_list_marks_winner() -> None:
    data = ld.setTrackList(0, 3, 1, win_track=2)
    assert [item["value"] for item in data] == ["1", "2", "3"]
    assert data[0]["label"] == "Track 1"
    assert data[1]["label"] == f"{ld.WIN_TRACK_ICON} Track 2"
    assert data[2]["label"] == "Track 3"


def test_set_track_list_without_winner() -> None:
    data = ld.setTrackList(0, 2, 0)
    assert [item["label"] for item in data] == ["Track 1", "Track 2"]
