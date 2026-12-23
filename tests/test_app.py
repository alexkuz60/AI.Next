from __future__ import annotations

import app_next


def test_app_created() -> None:
    assert app_next.app is not None
    assert app_next.app.layout is not None
    assert len(app_next.app.callback_map) == 22


def test_server_exists() -> None:
    assert app_next.server is not None


def test_tabs_present() -> None:
    payload = str(app_next.app.layout)
    for tab in ("Траектории", "История", "Волна", "Наблюдатель", "Слепая разметка"):
        assert tab in payload


def test_trajectory_controls_present() -> None:
    payload = str(app_next.app.layout)
    for component in ("id-window-select", "id-hist-back", "id-track-select"):
        assert component in payload


def test_wiki_link_and_page() -> None:
    payload = str(app_next.app.layout)
    assert "id-but-wiki" in payload
    assert "/assets/wiki.html" in payload
    assert "_blank" in payload
    assert "noopener" in payload

    client = app_next.server.test_client()
    response = client.get("/assets/wiki.html")
    assert response.status_code == 200
    assert response.mimetype == "text/html"
    page = response.get_data(as_text=True)
    for anchor in (
        'id="start"',
        'id="tab-trajectories"',
        'id="tab-history"',
        'id="tab-wave"',
        'id="tab-observer"',
        'id="tab-blind"',
        'id="theory"',
        'id="classifiers"',
        'id="examples"',
        'id="hypotheses"',
        'id="glossary"',
    ):
        assert anchor in page
    assert page.index('id="glossary"') > page.index('id="hypotheses"')
