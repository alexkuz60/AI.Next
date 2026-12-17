"""Слой представления нового движка (docs/audit_astra63.md §7.1 п. 6).

Читает ``data/trajectory.db`` только на чтение, отдаёт одну карточку на ``t``
из :func:`journal.read_state` и строит графики вкладок. Ничего не пишет.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import plotly.graph_objects as go

import config
import journal
import trajectory as tj

CARD_STEP_KEYS = (
    "track",
    "depth",
    "prev_depth",
    "value_from",
    "value_to",
    "delta",
    "direction",
    "field_part",
    "joint_part",
    "lower_available",
    "upper_available",
    "behavior",
    "turned",
    "returned",
)

COLOR_TRACK = "rgba(120,170,255,0.85)"
COLOR_SELECTED = "rgba(255,214,102,1)"
COLOR_JOINT = "rgba(255,99,132,1)"
COLOR_FIELD = "rgba(99,199,255,1)"
COLOR_RIVAL = "rgba(190,140,255,1)"


@dataclass(frozen=True, slots=True)
class RunRef:
    id: int
    order: int
    window: int
    state: str
    path: str
    checksum: str
    rows: int
    off_tracks: str
    algorithm: str


def connect(path: str | Path = config.TRAJECTORY_DB) -> sqlite3.Connection | None:
    """Открыть журнал только на чтение; ``None``, если файла нет."""
    target = Path(path)
    if not target.exists():
        return None
    conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


_RUNS_CACHE: dict[tuple[str, int, int], list[RunRef]] = {}
_RUNS_CACHE_MAX = 4


def _cache_key(conn: sqlite3.Connection) -> tuple[str, int, int] | None:
    """Identity of the journal file: path plus its mtime and size.

    The key changes as soon as the builder writes to the database, so a cached
    run list can never outlive the file it was read from.
    """
    try:
        row = conn.execute("PRAGMA database_list").fetchone()
    except sqlite3.Error:
        return None
    path = str(row[2]) if row is not None and row[2] else ""
    if not path:
        return None
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (path, stat.st_mtime_ns, stat.st_size)


def runs(conn: sqlite3.Connection | None) -> list[RunRef]:
    if conn is None:
        return []
    key = _cache_key(conn)
    if key is not None:
        cached = _RUNS_CACHE.get(key)
        if cached is not None:
            return cached
    try:
        rows = conn.execute(
            """
            SELECT r.id, r.order_no, r.window, r.state, r.off_tracks, r.algorithm,
                   s.path, s.checksum, s.rows
            FROM runs AS r JOIN sources AS s ON s.id = r.source_id
            ORDER BY r.id
            """
        ).fetchall()
    except sqlite3.Error:
        return []
    result = [
        RunRef(
            id=int(row["id"]),
            order=int(row["order_no"]),
            window=int(row["window"]),
            state=str(row["state"]),
            path=str(row["path"]),
            checksum=str(row["checksum"]),
            rows=int(row["rows"]),
            off_tracks=str(row["off_tracks"]),
            algorithm=str(row["algorithm"]),
        )
        for row in rows
    ]
    if key is not None:
        _RUNS_CACHE[key] = result
        while len(_RUNS_CACHE) > _RUNS_CACHE_MAX:
            _RUNS_CACHE.pop(next(iter(_RUNS_CACHE)))
    return result


def pick_run(
    conn: sqlite3.Connection | None,
    order: int,
    window: int,
    checksum: str | None = None,
    sorted_flag: bool = False,
    algorithm: str = tj.ALGORITHM,
) -> RunRef | None:
    """Готовый запуск без отключённых треков для ордера и окна."""
    if sorted_flag:
        return None
    for run in runs(conn):
        if (
            run.order == int(order)
            and run.window == int(window)
            and run.off_tracks == "[]"
            and run.state == journal.STATE_READY
            and run.algorithm == algorithm
            and (checksum is None or run.checksum == checksum)
        ):
            return run
    return None


def build_command(order: int, window: int) -> str:
    return (
        f".venv/bin/python journal.py build --order {int(order)} --window {int(window)}"
    )


def mismatch(
    run: RunRef | None,
    checksum: str | None,
    sorted_flag: bool,
    order: int,
    window: int,
) -> str | None:
    """Причина, по которой карточка запуска не описывает текущий вид."""
    if sorted_flag:
        return "Включена сортировка строк: карточка считается по исходному архиву, выключите Sorted"
    if run is None:
        return (
            f"Нет готового запуска ордер {int(order)} W{int(window)}. "
            f"Сборка: {build_command(order, window)}"
        )
    if run.state != journal.STATE_READY:
        return f"Запуск {run.id} не завершён. Сборка: {build_command(order, window)}"
    if run.off_tracks != "[]":
        return f"Запуск {run.id} собран с отключёнными треками. Сборка: {build_command(order, window)}"
    if checksum is not None and run.checksum != checksum:
        return (
            f"Архив {run.path} изменился с момента сборки запуска {run.id}. "
            f"Сборка: {build_command(order, window)}"
        )
    return None


def _step(row: dict) -> dict:
    return {key: row[key] for key in CARD_STEP_KEYS}


def card(conn: sqlite3.Connection, run_id: int, t: int) -> dict:
    """Одна карточка кадра из журнала, без служебных ключей таблиц."""
    state = journal.read_state(conn, run_id, int(t))
    return {
        "t": state["t"],
        "начало": state["начало"],
        "событие": state["событие"],
        "глубины": state["глубины"],
        "волна": state["волна"],
        "поле": state["поле"],
        "лидер": state["лидер"],
        "шаги": [_step(row) for row in state["шаги"]],
        "пики": [
            {
                "depth": row["depth"],
                "parity": row["parity"],
                "height": row["height"],
                "span_lo": row["span_lo"],
                "span_hi": row["span_hi"],
                "members": json.loads(row["members"]),
            }
            for row in state["пики"]
        ],
        "эпизоды": state["эпизоды"],
        "сценарии": state["сценарии"],
        "решение": state["решение"],
    }


def prefix_card(archive: tj.Archive, order: int, window: int, t: int) -> dict:
    """Карточка текущего префикса архива без чтения журнала."""
    truncated = tj.Archive(
        path=archive.path,
        checksum=archive.checksum,
        rows=archive.rows[: int(t)],
    )
    result = tj.analyze(truncated, int(order), int(window))
    state = tj.state_at(result, int(t))
    steps = [
        {
            "track": item.track,
            "depth": item.depth_to,
            "prev_depth": item.depth_from,
            "value_from": item.value_from,
            "value_to": item.value_to,
            "delta": item.delta,
            "direction": item.direction,
            "field_part": item.field_part,
            "joint_part": item.joint_part,
            "lower_available": item.lower_available,
            "upper_available": item.upper_available,
            "behavior": behavior.kind,
            "turned": behavior.turned,
            "returned": behavior.returned,
        }
        for item in result.transitions
        if item.t == int(t)
        for behavior in result.behaviors
        if behavior.t == item.t and behavior.track == item.track
    ]
    return {
        "t": state["t"],
        "начало": state["начало"],
        "событие": state["событие"],
        "глубины": [state["глубины"][str(track)] for track in range(1, tj.TRACK_COUNT + 1)],
        "волна": [state["волна"][str(track)] for track in range(1, tj.TRACK_COUNT + 1)],
        "поле": [state["поле"][str(depth)] for depth in range(len(state["поле"]))],
        "лидер": state["лидер"],
        "шаги": steps,
        "пики": [
            {
                "depth": peak["глубина"],
                "parity": peak["чётность"],
                "height": peak["высота"],
                "span_lo": peak["плато"][0],
                "span_hi": peak["плато"][1],
                "members": peak["участники"],
            }
            for peak in state["пики"]
        ],
        "эпизоды": state["эпизоды"],
        "сценарии": state["сценарии"],
        "решение": None
        if state["решение"] is None
        else {**state["решение"], "доступно": int(t)},
    }


def series(
    conn: sqlite3.Connection,
    run_id: int,
    t_from: int,
    t_to: int,
) -> dict:
    """Ряды кадров и шагов треков за отрезок ``t_from..t_to``."""
    frames = conn.execute(
        """
        SELECT t, wave, depths, leader FROM frames
        WHERE run_id = ? AND t BETWEEN ? AND ? ORDER BY t
        """,
        (run_id, int(t_from), int(t_to)),
    ).fetchall()
    steps = conn.execute(
        """
        SELECT f.t AS t, s.track, s.depth, s.prev_depth, s.delta,
               s.field_part, s.joint_part, s.behavior
        FROM track_steps AS s JOIN frames AS f ON f.id = s.frame_id
        WHERE f.run_id = ? AND f.t BETWEEN ? AND ? ORDER BY f.t, s.track
        """,
        (run_id, int(t_from), int(t_to)),
    ).fetchall()
    tracks = range(1, tj.TRACK_COUNT + 1)
    result = {
        "t": [int(row["t"]) for row in frames],
        "волна": {track: [] for track in tracks},
        "глубина": {track: [] for track in tracks},
        "лидер_волна": [],
        "соперник": [],
        "отрыв": [],
        "поле": {track: [] for track in tracks},
        "стык": {track: [] for track in tracks},
        "дельта": {track: [] for track in tracks},
        "поведение": {track: [] for track in tracks},
    }
    for row in frames:
        wave = json.loads(row["wave"])
        depths = json.loads(row["depths"])
        leader = json.loads(row["leader"])
        for track in tracks:
            result["волна"][track].append(int(wave[track - 1]))
            result["глубина"][track].append(int(depths[track - 1]))
        result["лидер_волна"].append(int(leader["wave"]))
        result["соперник"].append(leader["rival_wave"])
        result["отрыв"].append(leader["gap"])
    index = {value: position for position, value in enumerate(result["t"])}
    for track in tracks:
        result["поле"][track] = [0] * len(result["t"])
        result["стык"][track] = [0] * len(result["t"])
        result["дельта"][track] = [0] * len(result["t"])
        result["поведение"][track] = [""] * len(result["t"])
    for row in steps:
        position = index.get(int(row["t"]))
        if position is None:
            continue
        track = int(row["track"])
        result["поле"][track][position] = int(row["field_part"])
        result["стык"][track][position] = int(row["joint_part"])
        result["дельта"][track][position] = int(row["delta"])
        result["поведение"][track][position] = str(row["behavior"])
    return result


def trajectory_from_db(conn: sqlite3.Connection, run_id: int, t: int, span: int) -> tj.Trajectory:
    """Ограниченная траектория из журнала: кадры ``t-span+1..t``."""
    lo = max(1, int(t) - int(span) + 1)
    frames = conn.execute(
        """
        SELECT id, t, start_t, value, depths, wave, field, leader FROM frames
        WHERE run_id = ? AND t BETWEEN ? AND ? ORDER BY t
        """,
        (run_id, lo, int(t)),
    ).fetchall()
    peaks: dict[int, list[tj.Peak]] = {}
    for row in conn.execute(
        """
        SELECT p.frame_id, p.depth, p.parity, p.height, p.span_lo, p.span_hi, p.members
        FROM peaks AS p JOIN frames AS f ON f.id = p.frame_id
        WHERE f.run_id = ? AND f.t BETWEEN ? AND ? ORDER BY p.depth
        """,
        (run_id, lo, int(t)),
    ).fetchall():
        peaks.setdefault(int(row["frame_id"]), []).append(
            tj.Peak(
                depth=int(row["depth"]),
                parity=int(row["parity"]),
                height=int(row["height"]),
                span=(int(row["span_lo"]), int(row["span_hi"])),
                members=tuple(json.loads(row["members"])),
            )
        )
    active = tuple(range(1, tj.TRACK_COUNT + 1))
    built: list[tj.Frame] = []
    leadership: list[tj.Leadership] = []
    decisions: list[tj.Decision] = []
    for row in frames:
        leader = json.loads(row["leader"])
        built.append(
            tj.Frame(
                t=int(row["t"]),
                order=0,
                window=0,
                start=int(row["start_t"]),
                value=int(row["value"]),
                depths=tuple(json.loads(row["depths"])),
                wave=tuple(json.loads(row["wave"])),
                histogram=(),
                field=tuple(json.loads(row["field"])),
                peaks=tuple(peaks.get(int(row["id"]), ())),
                active=active,
            )
        )
        leadership.append(
            tj.Leadership(
                t=int(row["t"]),
                leaders=tuple(leader["leaders"]),
                wave=int(leader["wave"]),
                tie=bool(leader["tie"]),
                growth=tuple(leader["growth"]),
                core=tuple(leader["core"]),
                rival_wave=leader["rival_wave"],
                gap=leader["gap"],
            )
        )
    for row in conn.execute(
        """
        SELECT t, track, kind, reason, horizon, candidates, tie, available_at
        FROM decisions WHERE run_id = ? AND t BETWEEN ? AND ? ORDER BY t
        """,
        (run_id, lo, int(t)),
    ).fetchall():
        decisions.append(
            tj.Decision(
                t=int(row["t"]),
                track=row["track"],
                kind=str(row["kind"]),
                reason=str(row["reason"]),
                horizon=int(row["horizon"]),
                candidates=tuple(json.loads(row["candidates"])),
                tie=bool(row["tie"]),
                available_at=int(row["available_at"]),
            )
        )
    return tj.Trajectory(
        order=0,
        window=0,
        off_tracks=(),
        frames=tuple(built),
        transitions=(),
        behaviors=(),
        links=(),
        episodes=(),
        leadership=tuple(leadership),
        scenarios=(),
        decisions=tuple(decisions),
    )


def fig_path(data: dict, track: int) -> go.Figure:
    """Волна всех треков и отмеченные стыки выбранного трека."""
    traces = [
        go.Scatter(
            x=data["t"],
            y=data["волна"][item],
            mode="lines",
            name=f"трек {item}",
            line=dict(color=COLOR_TRACK, width=1),
            opacity=0.35 if item != track else 1.0,
            showlegend=False,
        )
        for item in data["волна"]
    ]
    traces.append(
        go.Scatter(
            x=data["t"],
            y=data["волна"][track],
            mode="lines",
            name=f"трек {track}",
            line=dict(color=COLOR_SELECTED, width=2),
        )
    )
    joints = [
        (t, value)
        for t, value, depth, prev in zip(
            data["t"],
            data["волна"][track],
            data["глубина"][track],
            [data["глубина"][track][0], *data["глубина"][track][:-1]],
            strict=True,
        )
        if depth != prev
    ]
    if joints:
        traces.append(
            go.Scatter(
                x=[item[0] for item in joints],
                y=[item[1] for item in joints],
                mode="markers",
                name="стык глубины",
                marker=dict(color=COLOR_JOINT, size=8, symbol="diamond"),
            )
        )
    return go.Figure(
        data=traces,
        layout=dict(
            template="plotly_dark",
            title=dict(text="Путь волны и стыки глубины", x=0.01, y=0.97),
            height=320,
            margin=dict(t=50, l=10, r=10, b=10),
            xaxis=dict(title="t", showgrid=True),
            yaxis=dict(title="волна", showgrid=True),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
        ),
    )


def fig_joint(data: dict, track: int) -> go.Figure:
    """Изменение поля и эффект смены глубины для выбранного трека."""
    return go.Figure(
        data=[
            go.Scatter(
                x=data["t"],
                y=data["поле"][track],
                mode="lines",
                name="поле",
                line=dict(color=COLOR_FIELD, width=2),
            ),
            go.Scatter(
                x=data["t"],
                y=data["стык"][track],
                mode="lines",
                name="стык",
                line=dict(color=COLOR_JOINT, width=2, dash="dot"),
            ),
            go.Scatter(
                x=data["t"],
                y=data["дельта"][track],
                mode="lines",
                name="Δ волны",
                line=dict(color=COLOR_SELECTED, width=1),
            ),
        ],
        layout=dict(
            template="plotly_dark",
            title=dict(text=f"Поле и стык трека {track}", x=0.01, y=0.97),
            height=260,
            margin=dict(t=50, l=10, r=10, b=10),
            xaxis=dict(title="t", showgrid=True),
            yaxis=dict(title="значение", showgrid=True, zeroline=True),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="top", y=-0.25, x=0),
        ),
    )


def fig_competitors(data: dict) -> go.Figure:
    """Волна лидера, встречная волна и отрыв."""
    return go.Figure(
        data=[
            go.Scatter(
                x=data["t"],
                y=data["лидер_волна"],
                mode="lines",
                name="лидер",
                line=dict(color=COLOR_SELECTED, width=2),
            ),
            go.Scatter(
                x=data["t"],
                y=data["соперник"],
                mode="lines",
                name="соперник",
                line=dict(color=COLOR_RIVAL, width=1, dash="dot"),
            ),
            go.Scatter(
                x=data["t"],
                y=data["отрыв"],
                mode="lines",
                name="отрыв",
                yaxis="y2",
                line=dict(color=COLOR_FIELD, width=1),
            ),
        ],
        layout=dict(
            template="plotly_dark",
            title=dict(text="Конкуренты и отрыв", x=0.01, y=0.97),
            height=260,
            margin=dict(t=50, l=10, r=10, b=10),
            xaxis=dict(title="t", showgrid=True),
            yaxis=dict(title="волна", showgrid=True),
            yaxis2=dict(title="отрыв", overlaying="y", side="right", showgrid=False),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="top", y=-0.25, x=0),
        ),
    )


def fig_peaks(card_data: dict, hist_back: int = 0) -> go.Figure:
    """Высоты пиков по глубинам и состав ядра."""
    peaks = card_data["пики"]
    traces = []
    if peaks:
        traces.append(
            go.Bar(
                x=[peak["depth"] for peak in peaks],
                y=[peak["height"] for peak in peaks],
                marker_color=[
                    COLOR_JOINT if peak["parity"] else COLOR_FIELD for peak in peaks
                ],
                customdata=[
                    ", ".join(str(track) for track in peak["members"]) for peak in peaks
                ],
                hovertemplate=(
                    "глубина %{x}<br>высота %{y}<br>участники %{customdata}<extra></extra>"
                ),
            )
        )
    core = card_data["лидер"]["ядро"]
    return go.Figure(
        data=traces,
        layout=dict(
            template="plotly_dark",
            title=dict(
                text=f"Пики и ядро H-back {int(hist_back)}: "
                + (", ".join(str(track) for track in core) if core else "нет"),
                x=0.01,
                y=0.97,
            ),
            height=260,
            margin=dict(t=50, l=10, r=10, b=10),
            xaxis=dict(title="глубина", showgrid=True),
            yaxis=dict(title="высота", showgrid=True),
            showlegend=False,
        ),
    )


def fig_sums(data: dict) -> go.Figure:
    """Суммы положительных и отрицательных путей."""
    positive: list[int] = []
    negative: list[int] = []
    for position in range(len(data["t"])):
        plus = 0
        minus = 0
        for track in data["волна"]:
            value = data["волна"][track][position]
            if value > 0:
                plus += value
            elif value < 0:
                minus += value
        positive.append(plus)
        negative.append(minus)
    total = [left + right for left, right in zip(positive, negative, strict=True)]
    return go.Figure(
        data=[
            go.Scatter(
                x=data["t"],
                y=positive,
                mode="lines",
                name="плюс",
                line=dict(color=COLOR_FIELD, width=2),
                fill="tozeroy",
                fillcolor="rgba(99,199,255,0.15)",
            ),
            go.Scatter(
                x=data["t"],
                y=negative,
                mode="lines",
                name="минус",
                line=dict(color=COLOR_JOINT, width=2),
                fill="tozeroy",
                fillcolor="rgba(255,99,132,0.15)",
            ),
            go.Scatter(
                x=data["t"],
                y=total,
                mode="lines",
                name="итого",
                line=dict(color=COLOR_SELECTED, width=1, dash="dot"),
            ),
        ],
        layout=dict(
            template="plotly_dark",
            title=dict(text="Сумма путей: плюс и минус раздельно", x=0.01, y=0.97),
            height=300,
            margin=dict(t=50, l=10, r=10, b=10),
            xaxis=dict(title="t", showgrid=True),
            yaxis=dict(title="сумма", showgrid=True, zeroline=True),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="top", y=-0.22, x=0),
        ),
    )


def fig_phase(projections: dict[int, object]) -> go.Figure:
    """Модуль и локальная фаза проекции по трекам."""
    tracks = sorted(projections)
    return go.Figure(
        data=[
            go.Bar(
                x=tracks,
                y=[projections[track].module for track in tracks],
                name="модуль",
                marker_color=[
                    COLOR_SELECTED
                    if projections[track].interpretable
                    else "rgba(120,120,120,0.4)"
                    for track in tracks
                ],
            ),
            go.Scatter(
                x=tracks,
                y=[
                    projections[track].phase
                    if projections[track].phase is not None
                    else None
                    for track in tracks
                ],
                mode="markers",
                name="фаза",
                yaxis="y2",
                marker=dict(color=COLOR_RIVAL, size=9, symbol="diamond"),
            ),
        ],
        layout=dict(
            template="plotly_dark",
            title=dict(text="Локальная фаза по трекам", x=0.01, y=0.97),
            height=300,
            margin=dict(t=50, l=10, r=10, b=10),
            xaxis=dict(title="трек", showgrid=True),
            yaxis=dict(title="модуль", showgrid=True),
            yaxis2=dict(title="фаза, рад", overlaying="y", side="right", showgrid=False),
            showlegend=False,
        ),
    )


def fig_disable(result: dict) -> go.Figure:
    """Разность поля до и после отключения участников."""
    field = result["разность"]["поле"]
    depths = sorted((int(key) for key in field), key=int)
    fig = go.Figure(layout_template="plotly_dark")
    fig.add_bar(
        x=depths,
        y=[field[str(depth)] for depth in depths],
        marker_color=[
            COLOR_JOINT if field[str(depth)] < 0 else COLOR_FIELD for depth in depths
        ],
    )
    fig.update_layout(
        title=dict(
            text="Отключены: "
            + (", ".join(str(track) for track in result["отключены"]) or "нет"),
            x=0.01,
            y=0.97,
        ),
        height=260,
        margin=dict(t=50, l=10, r=10, b=10),
        xaxis=dict(title="глубина", showgrid=True),
        yaxis=dict(title="Δ поля", showgrid=True, zeroline=True),
        showlegend=False,
    )
    return fig


def rows_table(rows: Sequence[dict], columns: Sequence[tuple[str, str]]) -> list[dict]:
    """Строки таблицы: ``columns`` — пары (ключ, заголовок)."""
    return [
        {title: str(row.get(key, "")) for key, title in columns}
        for row in rows
    ]
