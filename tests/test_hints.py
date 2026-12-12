from __future__ import annotations

import numpy as np

import hints
import pipeline


def test_state_card_uses_one_based_leader() -> None:
    order_data = np.array([1, 1, 2, 2])
    card = hints._state_card(
        order_data,
        np.array([0.6, 0.4]),
        2,
    )
    assert card.title == "Состояние"
    assert any("лидер: 1" in line for line in card.lines)


def test_build_hints_for_real_window(csv_4x20: np.ndarray) -> None:
    core = pipeline.compute_core(
        csv_4x20[1:21, 0],
        20,
        20,
        0,
        0,
        with_fft=False,
    )
    cards = hints.build_hints(
        csv_4x20,
        0,
        1,
        20,
        20,
        core=core,
    )
    titles = [card.title for card in cards]
    assert "Состояние" in titles
    assert "Срок" in titles
    assert all(card.lines for card in cards)
    assert any("горизонт 1–3" in line for card in cards for line in card.lines)
