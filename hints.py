"""Локальные подсказки по карточке кадра из journal.read_state.

Подсказка — не вероятность: это короткое проверяемое утверждение о том, что
видно на ``t``, кто удерживает структуру и когда чтение перестанет действовать.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import trajectory as tj

_STEP = re.compile(r"t=(\d+)")


@dataclass(slots=True)
class HintCard:
    title: str
    lines: list[str]
    tone: str = "blue"


def _shift(card: dict, hist_back: int, step: int) -> int:
    """H-back шага ``step``: сдвиг в историю от текущего кадра карточки."""
    return int(hist_back) + int(card["t"]) - int(step)


def _back(card: dict, hist_back: int, text: str) -> str:
    """Переписать внутренние шаги ``t=...`` в сдвиги H-back."""
    return _STEP.sub(lambda m: f"H-back {_shift(card, hist_back, m.group(1))}", text)


def _state_card(card: dict, track: int, hist_back: int) -> HintCard:
    lead = card["лидер"]
    leaders = ", ".join(str(item) for item in lead["треки"]) or "нет"
    gap = "—" if lead["отрыв"] is None else str(lead["отрыв"])
    lines = [
        f"H-back {int(hist_back)}, событие {card['событие']}, "
        f"начало окна H-back {_shift(card, hist_back, card['начало'])}",
        f"лидер: {leaders}; волна {lead['волна']}; отрыв {gap}; "
        f"равенство {'да' if lead['равенство'] else 'нет'}",
        f"трек {track}: глубина {card['глубины'][track - 1]}, "
        f"волна {card['волна'][track - 1]}",
    ]
    return HintCard("Состояние", lines, tone="blue")


def _core_card(card: dict, hist_back: int) -> HintCard:
    core = card["лидер"]["ядро"]
    lines = [
        "ядро: " + (", ".join(str(item) for item in core) if core else "не подтверждено"),
    ]
    confirmed = [item for item in card["эпизоды"] if item["обнаружение"] is not None]
    if confirmed:
        lines.append(
            "эпизоды: "
            + "; ".join(
                f"линия {item['линия']} с H-back "
                f"{_shift(card, hist_back, item['рождение'])}, "
                f"непрерывность {item['непрерывность']}"
                for item in confirmed[:4]
            )
        )
    else:
        lines.append("подтверждённых эпизодов нет")
    return HintCard("Ядро", lines, tone="cyan")


def _peaks_card(card: dict) -> HintCard:
    peaks = card["пики"]
    if not peaks:
        return HintCard("Пики", ["пиков на кадре нет"], tone="violet")
    lines = [
        f"глубина {peak['depth']} ({'чётная' if peak['parity'] == 0 else 'нечётная'}): "
        f"высота {peak['height']}, участники "
        + (", ".join(str(item) for item in peak["members"]) or "нет")
        for peak in peaks[:5]
    ]
    return HintCard("Пики", lines, tone="violet")


def _scenario_card(card: dict, hist_back: int) -> HintCard | None:
    scenarios = card["сценарии"]
    if not scenarios:
        return None
    lines = [
        f"{item['вид']} трек {item['трек']} с H-back "
        f"{_shift(card, hist_back, item['с'])}: отмена — "
        f"{_back(card, hist_back, item['отмена'])}"
        for item in scenarios[:4]
    ]
    return HintCard("Сценарии", lines, tone="orange")


def _decision_card(card: dict) -> HintCard:
    decision = card["решение"]
    if decision is None:
        return HintCard("Срок", ["решение на этом кадре не записано"], tone="gray")
    if decision["трек"] is None:
        lines = [f"отказ: {decision['основание']}"]
    else:
        lines = [
            f"кандидат {decision['трек']}: {decision['основание']}, "
            f"кандидаты {', '.join(str(item) for item in decision['кандидаты'])}"
        ]
    lines.append(
        f"горизонт 1–{decision['горизонт']}; отмена — смена состава ядра "
        "или потеря первого места"
    )
    return HintCard("Срок", lines, tone="gray")


def build_hints(card: dict, track: int = 1, hist_back: int = 0) -> list[HintCard]:
    """Собрать 3–5 локальных подсказок по одной карточке кадра."""
    track = max(1, min(int(track), tj.TRACK_COUNT))
    hist_back = max(0, int(hist_back))
    cards = [_state_card(card, track, hist_back), _core_card(card, hist_back)]
    peaks = _peaks_card(card)
    if peaks.lines:
        cards.append(peaks)
    scenario = _scenario_card(card, hist_back)
    if scenario is not None:
        cards.append(scenario)
    cards.append(_decision_card(card))
    return cards
