from __future__ import annotations

import app_next


def test_app_created() -> None:
    assert app_next.app is not None
    assert app_next.app.layout is not None
    assert len(app_next.app.callback_map) == 18


def test_server_exists() -> None:
    assert app_next.server is not None


def test_tabs_present() -> None:
    payload = str(app_next.app.layout)
    for tab in ("Траектории", "История", "Волна", "Наблюдатель"):
        assert tab in payload


def test_trajectory_controls_present() -> None:
    payload = str(app_next.app.layout)
    for component in ("id-window-select", "id-hist-back", "id-track-select"):
        assert component in payload
