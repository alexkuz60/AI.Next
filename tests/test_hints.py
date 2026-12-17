from __future__ import annotations

import hints


def _card() -> dict:
    return {
        "t": 10,
        "начало": 1,
        "событие": 3,
        "глубины": [0] * 20,
        "волна": [0, 4] + [0] * 18,
        "поле": [0] * 5,
        "лидер": {
            "треки": [2],
            "волна": 4,
            "равенство": False,
            "рост": [1],
            "ядро": [2],
            "соперник": 2,
            "отрыв": 2,
        },
        "шаги": [],
        "пики": [
            {
                "depth": 2,
                "parity": 0,
                "height": 3,
                "span_lo": 2,
                "span_hi": 2,
                "members": [2],
            }
        ],
        "эпизоды": [
            {
                "линия": 0,
                "рождение": 8,
                "обнаружение": 10,
                "закрытие": None,
                "глубина": 2,
                "ядро": [2],
                "непрерывность": 3,
            }
        ],
        "сценарии": [
            {
                "вид": "исчерпал",
                "трек": 2,
                "с": 9,
                "статус": "активен",
                "доказательства": ["волна падает"],
                "отмена": "рост волны",
                "другой": None,
            }
        ],
        "решение": {
            "вид": "кандидат",
            "трек": 2,
            "основание": "рост и ядро",
            "горизонт": 3,
            "кандидаты": [2],
            "равенство": False,
            "доступно": 10,
        },
    }


def test_state_card_uses_one_based_track() -> None:
    card = hints._state_card(_card(), 2, 0)
    assert card.title == "Состояние"
    assert any("лидер: 2" in line for line in card.lines)
    assert any("трек 2: глубина 0, волна 4" in line for line in card.lines)


def test_state_card_speaks_in_h_back() -> None:
    card = _card()
    card["t"] = 7001
    card["начало"] = 6942
    lines = hints._state_card(card, 1, 0).lines
    assert lines[0] == "H-back 0, событие 3, начало окна H-back 59"
    shifted = hints._state_card(card, 1, 100).lines
    assert shifted[0] == "H-back 100, событие 3, начало окна H-back 159"


def test_scenario_card_rewrites_steps_to_h_back() -> None:
    card = _card()
    card["t"] = 7001
    card["сценарии"] = [
        {
            "вид": "обогнали",
            "трек": 4,
            "с": 6990,
            "отмена": "t=6990 волна 4 держится: 3→3",
        }
    ]
    lines = hints._scenario_card(card, 0).lines
    assert lines == ["обогнали трек 4 с H-back 11: отмена — H-back 11 волна 4 держится: 3→3"]


def test_build_hints_returns_all_sections() -> None:
    cards = hints.build_hints(_card(), 2)
    titles = [card.title for card in cards]
    assert titles == ["Состояние", "Ядро", "Пики", "Сценарии", "Срок"]
    assert all(card.lines for card in cards)
    assert any("горизонт 1–3" in line for card in cards for line in card.lines)


def test_build_hints_without_scenarios_and_peaks() -> None:
    card = _card()
    card["сценарии"] = []
    card["пики"] = []
    titles = [item.title for item in hints.build_hints(card, 1)]
    assert titles == ["Состояние", "Ядро", "Пики", "Срок"]


def test_build_hints_refusal_card() -> None:
    card = _card()
    card["решение"] = {
        "вид": "отказ",
        "трек": None,
        "основание": "равенство первых мест",
        "горизонт": 3,
        "кандидаты": [1, 2],
        "равенство": True,
        "доступно": 10,
    }
    cards = hints.build_hints(card, 1)
    assert any("отказ: равенство первых мест" in line for line in cards[-1].lines)
