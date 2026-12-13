from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import config
import trajectory as tj

DEFAULT_DB = config.DATA_DIR / "trajectory.db"
STATE_BUILDING = "сбор"
STATE_READY = "готов"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    checksum TEXT NOT NULL,
    rows INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (path, checksum)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    order_no INTEGER NOT NULL,
    window INTEGER NOT NULL,
    algorithm TEXT NOT NULL,
    off_tracks TEXT NOT NULL DEFAULT '[]',
    started_at TEXT NOT NULL,
    finished_at TEXT,
    state TEXT NOT NULL,
    UNIQUE (source_id, order_no, window, algorithm, off_tracks)
);

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    t INTEGER NOT NULL,
    start_t INTEGER NOT NULL,
    value INTEGER NOT NULL,
    depths TEXT NOT NULL,
    wave TEXT NOT NULL,
    field TEXT NOT NULL,
    leader TEXT NOT NULL,
    UNIQUE (run_id, t)
);

CREATE TABLE IF NOT EXISTS track_steps (
    id INTEGER PRIMARY KEY,
    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    track INTEGER NOT NULL,
    depth INTEGER NOT NULL,
    prev_depth INTEGER NOT NULL,
    value_from INTEGER NOT NULL,
    value_to INTEGER NOT NULL,
    delta INTEGER NOT NULL,
    direction INTEGER NOT NULL,
    field_part INTEGER NOT NULL,
    joint_part INTEGER NOT NULL,
    lower_available INTEGER NOT NULL,
    upper_available INTEGER NOT NULL,
    behavior TEXT NOT NULL,
    turned INTEGER NOT NULL,
    returned INTEGER NOT NULL,
    UNIQUE (frame_id, track)
);

CREATE TABLE IF NOT EXISTS peaks (
    id INTEGER PRIMARY KEY,
    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    depth INTEGER NOT NULL,
    parity INTEGER NOT NULL,
    height INTEGER NOT NULL,
    span_lo INTEGER NOT NULL,
    span_hi INTEGER NOT NULL,
    members TEXT NOT NULL,
    UNIQUE (frame_id, depth)
);

CREATE TABLE IF NOT EXISTS peak_links (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    t_from INTEGER NOT NULL,
    t_to INTEGER NOT NULL,
    depth_from INTEGER NOT NULL,
    depth_to INTEGER NOT NULL,
    shared TEXT NOT NULL,
    moved INTEGER NOT NULL,
    continues INTEGER NOT NULL,
    ambiguous INTEGER NOT NULL,
    UNIQUE (run_id, t_from, depth_from, depth_to)
);

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    line INTEGER NOT NULL,
    born INTEGER NOT NULL,
    detected INTEGER,
    closed INTEGER,
    depth INTEGER NOT NULL,
    parity INTEGER NOT NULL,
    members TEXT NOT NULL,
    core TEXT NOT NULL,
    continuity INTEGER NOT NULL,
    parents TEXT NOT NULL,
    UNIQUE (run_id, line)
);

CREATE TABLE IF NOT EXISTS episode_events (
    id INTEGER PRIMARY KEY,
    episode_id INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    t INTEGER NOT NULL,
    kind TEXT NOT NULL,
    members TEXT NOT NULL,
    core TEXT NOT NULL,
    available_at INTEGER NOT NULL,
    depth INTEGER NOT NULL,
    UNIQUE (episode_id, t, kind)
);

CREATE TABLE IF NOT EXISTS scenarios (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    track INTEGER NOT NULL,
    since INTEGER NOT NULL,
    status TEXT NOT NULL,
    evidence TEXT NOT NULL,
    cancel TEXT NOT NULL,
    other INTEGER,
    UNIQUE (run_id, kind, track, since)
);

CREATE TABLE IF NOT EXISTS scenario_updates (
    id INTEGER PRIMARY KEY,
    scenario_id INTEGER NOT NULL REFERENCES scenarios(id) ON DELETE CASCADE,
    t INTEGER NOT NULL,
    status TEXT NOT NULL,
    note TEXT NOT NULL,
    available_at INTEGER NOT NULL,
    UNIQUE (scenario_id, t)
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    t INTEGER NOT NULL,
    track INTEGER,
    kind TEXT NOT NULL,
    reason TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    candidates TEXT NOT NULL,
    tie INTEGER NOT NULL,
    available_at INTEGER NOT NULL,
    UNIQUE (run_id, t)
);

CREATE TABLE IF NOT EXISTS outcomes (
    id INTEGER PRIMARY KEY,
    decision_id INTEGER NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
    horizon INTEGER NOT NULL,
    track INTEGER,
    available_at INTEGER NOT NULL,
    process_ok INTEGER,
    event_ok INTEGER,
    UNIQUE (decision_id, horizon)
);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY,
    decision_id INTEGER NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
    horizon INTEGER NOT NULL,
    hit INTEGER NOT NULL,
    note TEXT NOT NULL,
    UNIQUE (decision_id, horizon)
);

CREATE TRIGGER IF NOT EXISTS decisions_immutable
BEFORE UPDATE ON decisions
BEGIN
    SELECT RAISE(ABORT, 'решение неизменяемо');
END;

CREATE INDEX IF NOT EXISTS track_steps_frame ON track_steps (frame_id);
CREATE INDEX IF NOT EXISTS peaks_frame ON peaks (frame_id);
CREATE INDEX IF NOT EXISTS peak_links_target ON peak_links (run_id, t_to);
CREATE INDEX IF NOT EXISTS episode_events_open ON episode_events (episode_id, available_at);
CREATE INDEX IF NOT EXISTS scenario_updates_open ON scenario_updates (scenario_id, available_at);
CREATE INDEX IF NOT EXISTS outcomes_open ON outcomes (available_at);
CREATE INDEX IF NOT EXISTS scenarios_run ON scenarios (run_id, since);
"""


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _source_id(conn: sqlite3.Connection, archive: tj.Archive) -> int:
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO sources (path, checksum, rows, created_at) VALUES (?, ?, ?, ?)",
            (archive.path, archive.checksum, archive.size, _now()),
        )
    row = conn.execute(
        "SELECT id FROM sources WHERE path = ? AND checksum = ?",
        (archive.path, archive.checksum),
    ).fetchone()
    return int(row["id"])


def _run_id(
    conn: sqlite3.Connection,
    source_id: int,
    order: int,
    window: int,
    algorithm: str,
    off_tracks: tuple[int, ...],
) -> int:
    off = json.dumps(list(off_tracks))
    with conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO runs
                (source_id, order_no, window, algorithm, off_tracks, started_at, state)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (source_id, order, window, algorithm, off, _now(), STATE_BUILDING),
        )
    row = conn.execute(
        """
        SELECT id FROM runs
        WHERE source_id = ? AND order_no = ? AND window = ? AND algorithm = ? AND off_tracks = ?
        """,
        (source_id, order, window, algorithm, off),
    ).fetchone()
    return int(row["id"])


def _insert_frames(conn: sqlite3.Connection, run_id: int, result: tj.Trajectory) -> dict[int, int]:
    ids: dict[int, int] = {}
    for frame in result.frames:
        lead = next(item for item in result.leadership if item.t == frame.t)
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO frames
                (run_id, t, start_t, value, depths, wave, field, leader)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                frame.t,
                frame.start,
                frame.value,
                json.dumps(list(frame.depths)),
                json.dumps(list(frame.wave)),
                json.dumps(list(frame.field)),
                json.dumps(
                    {
                        "leaders": list(lead.leaders),
                        "wave": lead.wave,
                        "tie": lead.tie,
                        "growth": list(lead.growth),
                        "core": list(lead.core),
                        "rival_wave": lead.rival_wave,
                        "gap": lead.gap,
                    }
                ),
            ),
        )
        if cursor.rowcount:
            ids[frame.t] = int(cursor.lastrowid)
        else:
            row = conn.execute(
                "SELECT id FROM frames WHERE run_id = ? AND t = ?", (run_id, frame.t)
            ).fetchone()
            ids[frame.t] = int(row["id"])
    return ids


def _insert_steps(
    conn: sqlite3.Connection,
    frame_ids: dict[int, int],
    result: tj.Trajectory,
) -> None:
    behaviors = {(item.t, item.track): item for item in result.behaviors}
    rows = []
    for transition in result.transitions:
        behavior = behaviors[(transition.t, transition.track)]
        rows.append(
            (
                frame_ids[transition.t],
                transition.track,
                transition.depth_to,
                transition.depth_from,
                transition.value_from,
                transition.value_to,
                transition.delta,
                transition.direction,
                transition.field_part,
                transition.joint_part,
                int(transition.lower_available),
                int(transition.upper_available),
                behavior.kind,
                int(behavior.turned),
                int(behavior.returned),
            )
        )
    conn.executemany(
        """
        INSERT OR IGNORE INTO track_steps
            (frame_id, track, depth, prev_depth, value_from, value_to, delta, direction,
             field_part, joint_part, lower_available, upper_available, behavior, turned, returned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def _insert_peaks(conn: sqlite3.Connection, frame_ids: dict[int, int], result: tj.Trajectory) -> None:
    rows = [
        (
            frame_ids[frame.t],
            peak.depth,
            peak.parity,
            peak.height,
            peak.span[0],
            peak.span[1],
            json.dumps(list(peak.members)),
        )
        for frame in result.frames
        for peak in frame.peaks
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO peaks
            (frame_id, depth, parity, height, span_lo, span_hi, members)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def _insert_links(conn: sqlite3.Connection, run_id: int, result: tj.Trajectory) -> None:
    rows = [
        (
            run_id,
            link.t_from,
            link.t_to,
            link.depth_from,
            link.depth_to,
            json.dumps(list(link.shared)),
            int(link.moved),
            int(link.continues),
            int(link.ambiguous),
        )
        for link in result.links
    ]
    conn.executemany(
        """
        INSERT OR IGNORE INTO peak_links
            (run_id, t_from, t_to, depth_from, depth_to, shared, moved, continues, ambiguous)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def _insert_episodes(conn: sqlite3.Connection, run_id: int, result: tj.Trajectory) -> None:
    for episode in result.episodes:
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO episodes
                (run_id, line, born, detected, closed, depth, parity, members, core,
                 continuity, parents)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                episode.line,
                episode.born,
                episode.detected,
                episode.closed,
                episode.depth,
                episode.parity,
                json.dumps(list(episode.members)),
                json.dumps(list(episode.core)),
                episode.continuity,
                json.dumps(list(episode.parents)),
            ),
        )
        if cursor.rowcount:
            episode_id = int(cursor.lastrowid)
        else:
            row = conn.execute(
                "SELECT id FROM episodes WHERE run_id = ? AND line = ?", (run_id, episode.line)
            ).fetchone()
            episode_id = int(row["id"])
        conn.executemany(
            """
            INSERT OR IGNORE INTO episode_events
                (episode_id, t, kind, members, core, available_at, depth)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    episode_id,
                    event.t,
                    event.kind,
                    json.dumps(list(event.members)),
                    json.dumps(list(event.core)),
                    event.available_at,
                    event.depth,
                )
                for event in episode.events
            ],
        )


def _insert_scenarios(conn: sqlite3.Connection, run_id: int, result: tj.Trajectory) -> None:
    for scenario in result.scenarios:
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO scenarios
                (run_id, kind, track, since, status, evidence, cancel, other)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                scenario.kind,
                scenario.track,
                scenario.since,
                scenario.status,
                json.dumps(list(scenario.evidence)),
                scenario.cancel,
                scenario.other,
            ),
        )
        if cursor.rowcount:
            scenario_id = int(cursor.lastrowid)
        else:
            row = conn.execute(
                """
                SELECT id FROM scenarios
                WHERE run_id = ? AND kind = ? AND track = ? AND since = ?
                """,
                (run_id, scenario.kind, scenario.track, scenario.since),
            ).fetchone()
            scenario_id = int(row["id"])
        conn.executemany(
            """
            INSERT OR IGNORE INTO scenario_updates
                (scenario_id, t, status, note, available_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (scenario_id, update.t, update.status, update.note, update.available_at)
                for update in scenario.updates
            ],
        )


def _insert_decisions(
    conn: sqlite3.Connection,
    run_id: int,
    result: tj.Trajectory,
) -> dict[int, int]:
    ids: dict[int, int] = {}
    for decision in result.decisions:
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO decisions
                (run_id, t, track, kind, reason, horizon, candidates, tie, available_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                decision.t,
                decision.track,
                decision.kind,
                decision.reason,
                decision.horizon,
                json.dumps(list(decision.candidates)),
                int(decision.tie),
                decision.available_at,
            ),
        )
        if cursor.rowcount:
            ids[decision.t] = int(cursor.lastrowid)
        else:
            row = conn.execute(
                "SELECT id FROM decisions WHERE run_id = ? AND t = ?", (run_id, decision.t)
            ).fetchone()
            ids[decision.t] = int(row["id"])
    return ids


def _insert_outcomes(
    conn: sqlite3.Connection,
    decision_ids: dict[int, int],
    result: tj.Trajectory,
) -> None:
    for outcome in tj.observe(result):
        decision_id = decision_ids[outcome.t - outcome.horizon]
        conn.execute(
            """
            INSERT OR IGNORE INTO outcomes
                (decision_id, horizon, track, available_at, process_ok, event_ok)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                outcome.horizon,
                outcome.track,
                outcome.available_at,
                None if outcome.process_ok is None else int(outcome.process_ok),
                None if outcome.event_ok is None else int(outcome.event_ok),
            ),
        )
        note = "процесс удержан" if outcome.process_ok else "процесс потерян"
        conn.execute(
            """
            INSERT OR IGNORE INTO evaluations (decision_id, horizon, hit, note)
            VALUES (?, ?, ?, ?)
            """,
            (decision_id, outcome.horizon, int(bool(outcome.event_ok)), note),
        )


def build_run(
    conn: sqlite3.Connection,
    archive: tj.Archive,
    order: int,
    window: int,
    off_tracks: Sequence[int] = (),
    algorithm: str = tj.ALGORITHM,
) -> int:
    off = tuple(sorted({int(track) for track in off_tracks}))
    source_id = _source_id(conn, archive)
    run_id = _run_id(conn, source_id, order, window, algorithm, off)
    state = conn.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone()["state"]
    if state == STATE_READY:
        return run_id
    result = tj.analyze(archive, order, window, off)
    with conn:
        frame_ids = _insert_frames(conn, run_id, result)
        _insert_steps(conn, frame_ids, result)
        _insert_peaks(conn, frame_ids, result)
        _insert_links(conn, run_id, result)
        _insert_episodes(conn, run_id, result)
        _insert_scenarios(conn, run_id, result)
        decision_ids = _insert_decisions(conn, run_id, result)
        _insert_outcomes(conn, decision_ids, result)
        conn.execute(
            "UPDATE runs SET state = ?, finished_at = ? WHERE id = ?",
            (STATE_READY, _now(), run_id),
        )
    return run_id


def read_runs(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT r.id, r.order_no, r.window, r.algorithm, r.off_tracks, r.state,
               r.started_at, r.finished_at, s.path, s.checksum, s.rows
        FROM runs AS r JOIN sources AS s ON s.id = r.source_id
        ORDER BY r.id
        """
    ).fetchall()
    return [dict(row) for row in rows]


def read_state(conn: sqlite3.Connection, run_id: int, t: int) -> dict:
    frame = conn.execute(
        "SELECT * FROM frames WHERE run_id = ? AND t = ?", (run_id, t)
    ).fetchone()
    if frame is None:
        raise KeyError(f"Нет кадра t={t} в запуске {run_id}")
    steps = conn.execute(
        "SELECT * FROM track_steps WHERE frame_id = ? ORDER BY track", (frame["id"],)
    ).fetchall()
    peaks = conn.execute(
        "SELECT * FROM peaks WHERE frame_id = ? ORDER BY depth", (frame["id"],)
    ).fetchall()
    decision = conn.execute(
        "SELECT * FROM decisions WHERE run_id = ? AND t = ?", (run_id, t)
    ).fetchone()
    leader = json.loads(frame["leader"])
    episodes = conn.execute(
        """
        SELECT e.id, e.line, e.born, e.detected, e.closed, e.depth, e.parity, e.members,
               e.core, e.continuity, e.parents,
               (
                   SELECT ev.core FROM episode_events AS ev
                   WHERE ev.episode_id = e.id AND ev.available_at <= ?
                   ORDER BY ev.available_at DESC, ev.id DESC LIMIT 1
               ) AS core_now,
               (
                   SELECT ev.depth FROM episode_events AS ev
                   WHERE ev.episode_id = e.id AND ev.available_at <= ?
                   ORDER BY ev.available_at DESC, ev.id DESC LIMIT 1
               ) AS depth_now
        FROM episodes AS e
        WHERE e.run_id = ? AND e.born <= ? AND (e.closed IS NULL OR e.closed >= ?)
        ORDER BY e.line
        """,
        (t, t, run_id, t, t),
    ).fetchall()
    scenarios = conn.execute(
        """
        SELECT s.id, s.kind, s.track, s.since, s.other, s.evidence, s.cancel
        FROM scenarios AS s
        WHERE s.run_id = ? AND s.since <= ?
          AND NOT EXISTS (
              SELECT 1 FROM scenario_updates AS u
              WHERE u.scenario_id = s.id AND u.status = ? AND u.available_at <= ?
          )
        ORDER BY s.since, s.kind, s.track
        """,
        (run_id, t, tj.STATUS_CANCELLED, t),
    ).fetchall()
    return {
        "t": t,
        "начало": frame["start_t"],
        "событие": frame["value"],
        "глубины": json.loads(frame["depths"]),
        "волна": json.loads(frame["wave"]),
        "поле": json.loads(frame["field"]),
        "лидер": {
            "треки": leader["leaders"],
            "волна": leader["wave"],
            "равенство": bool(leader["tie"]),
            "рост": leader["growth"],
            "ядро": leader["core"],
            "соперник": leader["rival_wave"],
            "отрыв": leader["gap"],
        },
        "шаги": [dict(row) for row in steps],
        "пики": [dict(row) for row in peaks],
        "эпизоды": [
            {
                "линия": row["line"],
                "рождение": row["born"],
                "обнаружение": row["detected"] if row["detected"] is not None
                and row["detected"] <= t else None,
                "закрытие": row["closed"] if row["closed"] is not None
                and row["closed"] <= t else None,
                "глубина": row["depth_now"] if row["depth_now"] is not None else row["depth"],
                "ядро": json.loads(
                    row["core_now"] if row["core_now"] is not None else row["core"]
                ),
                "непрерывность": min(row["continuity"], t - row["born"] + 1),
            }
            for row in episodes
        ],
        "сценарии": [
            {
                "вид": row["kind"],
                "трек": row["track"],
                "с": row["since"],
                "статус": tj.STATUS_ACTIVE,
                "доказательства": json.loads(row["evidence"]),
                "отмена": row["cancel"],
                "другой": row["other"],
            }
            for row in scenarios
        ],
        "решение": None
        if decision is None
        else {
            "вид": decision["kind"],
            "трек": decision["track"],
            "основание": decision["reason"],
            "горизонт": decision["horizon"],
            "кандидаты": json.loads(decision["candidates"]),
            "равенство": bool(decision["tie"]),
            "доступно": decision["available_at"],
        },
    }


def read_report(conn: sqlite3.Connection, run_id: int, db_path: str | Path | None = None) -> dict:
    run = conn.execute(
        "SELECT order_no, window, state FROM runs WHERE id = ?", (run_id,)
    ).fetchone()
    if run is None:
        raise KeyError(f"Нет запуска {run_id}")
    frames = conn.execute(
        "SELECT COUNT(*) AS total, MIN(t) AS first, MAX(t) AS last FROM frames WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    decisions = conn.execute(
        """
        SELECT kind, reason, COUNT(*) AS total FROM decisions
        WHERE run_id = ? GROUP BY kind, reason ORDER BY kind, reason
        """,
        (run_id,),
    ).fetchall()
    hits = conn.execute(
        """
        SELECT o.horizon,
               COUNT(*) AS total,
               SUM(CASE WHEN o.event_ok = 1 THEN 1 ELSE 0 END) AS event_hits,
               SUM(CASE WHEN o.process_ok = 1 THEN 1 ELSE 0 END) AS process_hits
        FROM outcomes AS o JOIN decisions AS d ON d.id = o.decision_id
        WHERE d.run_id = ? GROUP BY o.horizon ORDER BY o.horizon
        """,
        (run_id,),
    ).fetchall()
    delay = conn.execute(
        """
        SELECT COUNT(*) AS total, AVG(detected - born) AS mean
        FROM episodes WHERE run_id = ? AND detected IS NOT NULL
        """,
        (run_id,),
    ).fetchone()
    episodes = conn.execute(
        """
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN detected IS NOT NULL THEN 1 ELSE 0 END) AS confirmed,
               SUM(CASE WHEN detected IS NULL AND closed IS NOT NULL THEN 1 ELSE 0 END) AS false
        FROM episodes WHERE run_id = ?
        """,
        (run_id,),
    ).fetchone()
    counts = {
        "шаги": conn.execute(
            "SELECT COUNT(*) FROM track_steps AS s JOIN frames AS f ON f.id = s.frame_id "
            "WHERE f.run_id = ?",
            (run_id,),
        ).fetchone()[0],
        "пики": conn.execute(
            "SELECT COUNT(*) FROM peaks AS p JOIN frames AS f ON f.id = p.frame_id "
            "WHERE f.run_id = ?",
            (run_id,),
        ).fetchone()[0],
        "связи": conn.execute(
            "SELECT COUNT(*) FROM peak_links WHERE run_id = ?", (run_id,)
        ).fetchone()[0],
        "эпизоды": episodes["total"],
        "подтверждено": episodes["confirmed"] or 0,
        "сценарии": conn.execute(
            "SELECT COUNT(*) FROM scenarios WHERE run_id = ?", (run_id,)
        ).fetchone()[0],
    }
    rows = conn.execute(
        "SELECT t, leader FROM frames WHERE run_id = ? ORDER BY t", (run_id,)
    ).fetchall()
    switches: list[dict] = []
    previous: tuple[int, ...] | None = None
    for row in rows:
        leader = json.loads(row["leader"])
        current = tuple(leader["leaders"])
        if previous is not None and current != previous:
            switches.append({"t": row["t"], "было": list(previous), "стало": list(current)})
        previous = current
    for item in switches[:2]:
        item["сценарии"] = [
            dict(row)
            for row in conn.execute(
                """
                SELECT s.kind, s.track, s.other, s.evidence,
                       CASE WHEN EXISTS (
                           SELECT 1 FROM scenario_updates AS u
                           WHERE u.scenario_id = s.id AND u.status = ? AND u.available_at <= ?
                       ) THEN ? ELSE ? END AS status
                FROM scenarios AS s
                WHERE s.run_id = ? AND s.since = ?
                ORDER BY s.kind, s.track
                """,
                (
                    tj.STATUS_CANCELLED,
                    item["t"],
                    tj.STATUS_CANCELLED,
                    tj.STATUS_ACTIVE,
                    run_id,
                    item["t"],
                ),
            ).fetchall()
        ]
    returns = conn.execute(
        "SELECT COUNT(*) FROM scenarios WHERE run_id = ? AND kind = ?",
        (run_id, tj.SCENARIO_RETURN),
    ).fetchone()[0]
    size = Path(db_path).stat().st_size if db_path is not None and Path(db_path).exists() else None
    return {
        "запуск": run_id,
        "ордер": run["order_no"],
        "окно": run["window"],
        "состояние": run["state"],
        "кадры": frames["total"],
        "первый": frames["first"],
        "последний": frames["last"],
        "объёмы": counts,
        "решения": [dict(row) for row in decisions],
        "попадания": [dict(row) for row in hits],
        "задержка": {"эпизодов": delay["total"], "средняя": delay["mean"]},
        "ложные старты": episodes["false"] or 0,
        "смены": switches,
        "смен_всего": len(switches),
        "возвраты": returns,
        "размер_байт": size,
    }


def _parse_tracks(text: str | None) -> tuple[int, ...]:
    if not text:
        return ()
    return tuple(int(part) for part in text.split(",") if part.strip())


def _format_report(report: dict) -> str:
    lines = [
        f"Запуск {report['запуск']}: ордер {report['ордер']}, окно {report['окно']}, "
        f"состояние {report['состояние']}",
        f"Кадры: {report['кадры']} (t={report['первый']}..{report['последний']})",
    ]
    volumes = report["объёмы"]
    lines.append(
        f"Шаги: {volumes['шаги']}, пики: {volumes['пики']}, связи: {volumes['связи']}, "
        f"эпизоды: {volumes['эпизоды']} (подтверждено {volumes['подтверждено']}), "
        f"сценарии: {volumes['сценарии']}"
    )
    for row in report["решения"]:
        lines.append(f"Решения {row['kind']} ({row['reason']}): {row['total']}")
    for row in report["попадания"]:
        lines.append(
            f"h={row['horizon']}: событие {row['event_hits']}/{row['total']}, "
            f"процесс {row['process_hits']}/{row['total']}"
        )
    delay = report["задержка"]
    mean = delay["средняя"]
    lines.append(
        f"Задержка обнаружения: {delay['эпизодов']} эпизодов, "
        f"средняя {mean:.2f}" if mean is not None else "Задержка обнаружения: нет данных"
    )
    lines.append(f"Ложные старты (закрыты до подтверждения): {report['ложные старты']}")
    lines.append(f"Возвраты лидера: {report['возвраты']}")
    lines.append(f"Смены множества первых: {report['смен_всего']}")
    for item in report["смены"][:2]:
        kinds = ", ".join(
            f"{row['kind']} трек {row['track']} ({row['status']})" for row in item["сценарии"]
        )
        lines.append(
            f"Смена t={item['t']}: {item['было']}→{item['стало']}; {kinds or 'без сценария'}"
        )
    if report["размер_байт"] is not None:
        lines.append(f"Размер БД: {report['размер_байт']} байт")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="journal", description="Журнал траекторий")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="путь к SQLite")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="собрать один запуск")
    build.add_argument("--order", type=int, required=True)
    build.add_argument("--window", type=int, required=True)
    build.add_argument("--csv", default=str(config.DEFAULT_CSV))
    build.add_argument("--off", default="")

    build_all = sub.add_parser("build-all", help="собрать все ордера и окна")
    build_all.add_argument("--windows", default="60,120,240")
    build_all.add_argument("--csv", default=str(config.DEFAULT_CSV))
    build_all.add_argument("--off", default="")

    sub.add_parser("runs", help="список запусков")

    state = sub.add_parser("state", help="состояние на шаге")
    state.add_argument("--run", type=int, required=True)
    state.add_argument("--t", type=int, required=True)

    report = sub.add_parser("report", help="метрики запуска")
    report.add_argument("--run", type=int, required=True)

    args = parser.parse_args(argv)
    conn = connect(args.db)
    ensure_schema(conn)
    if args.command == "build":
        archive = tj.load_archive(args.csv)
        run_id = build_run(conn, archive, args.order, args.window, _parse_tracks(args.off))
        print(f"Запуск {run_id} собран")
    elif args.command == "build-all":
        archive = tj.load_archive(args.csv)
        windows = [int(part) for part in args.windows.split(",") if part.strip()]
        for window in windows:
            for order in range(1, tj.ORDER_COUNT + 1):
                run_id = build_run(conn, archive, order, window, _parse_tracks(args.off))
                print(f"Ордер {order}, окно {window}: запуск {run_id}")
    elif args.command == "runs":
        for row in read_runs(conn):
            print(
                f"{row['id']}: ордер {row['order_no']}, окно {row['window']}, "
                f"{row['state']}, строк {row['rows']}, {row['path']}"
            )
    elif args.command == "state":
        print(json.dumps(read_state(conn, args.run, args.t), ensure_ascii=False, indent=2))
    elif args.command == "report":
        print(_format_report(read_report(conn, args.run, args.db)))
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
