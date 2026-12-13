"""Наблюдатель этапов 7–8 (docs/audit_astra63.md §5.3, §6, §8).

Ограниченное чтение SQLite на t, сопоставимые неперекрывающиеся аналоги,
контрпример, журнал версионированных гипотез и проверок, три детерминированных
способа выбора с бюджетом 1. Измерения не меняются: предложения пишутся в
отдельную базу observer.db.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import config
import journal
import trajectory as tj
import wave_lab as wl

DEFAULT_DB = config.DATA_DIR / "observer.db"

AGENT_BASELINE = "исходное решение"
AGENT_FRAME = "агент кадра"
AGENT_HISTORY = "агент с историей"

KIND_PATTERN = "паттерн"
KIND_HYPOTHESIS = "гипотеза"
KIND_RULE = "правило"
KIND_SKILL = "навык"
KIND_VERDICT = "вывод"

STATUS_PROPOSED = "предложена"
STATUS_CONFIRMED = "подтверждена"
STATUS_REFUTED = "опровергнута"

VERDICT_SUPPORTED = "поддержано"
VERDICT_REFUTED = "опровергнуто"
VERDICT_REFUSED = "отказ"

METHOD_VERSION = "observer-1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    t INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    evidence TEXT NOT NULL,
    available_at INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY,
    proposal_id INTEGER NOT NULL REFERENCES proposals(id) ON DELETE CASCADE,
    t INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    evidence TEXT NOT NULL,
    available_at INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (proposal_id, horizon)
);

CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    key TEXT NOT NULL,
    version INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    evidence TEXT NOT NULL,
    status TEXT NOT NULL,
    available_at INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (run_id, key, version)
);

CREATE TRIGGER IF NOT EXISTS proposals_immutable
BEFORE UPDATE ON proposals
BEGIN
    SELECT RAISE(ABORT, 'предложение неизменяемо');
END;

CREATE TRIGGER IF NOT EXISTS proposals_keep
BEFORE DELETE ON proposals
BEGIN
    SELECT RAISE(ABORT, 'предложение неизменяемо');
END;

CREATE TRIGGER IF NOT EXISTS hypotheses_immutable
BEFORE UPDATE ON hypotheses
BEGIN
    SELECT RAISE(ABORT, 'версия гипотезы неизменяема');
END;

CREATE INDEX IF NOT EXISTS checks_proposal ON checks (proposal_id);
CREATE INDEX IF NOT EXISTS hypotheses_run ON hypotheses (run_id, key, version);
"""


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def state_at(conn: sqlite3.Connection, run_id: int, t: int) -> dict:
    """Ограниченное чтение состояния на t."""
    return journal.read_state(conn, run_id, t)


@dataclass(frozen=True, slots=True)
class Analogue:
    t: int
    horizon: int
    matured_at: int
    event: int
    wave: int
    gap: int | None
    tie: bool
    core_size: int
    decision_track: int | None
    decision_kind: str
    event_ok: bool | None
    process_ok: bool | None


def _run_row(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT id, order_no, window, state FROM runs WHERE id = ?", (run_id,)
    ).fetchone()
    if row is None:
        raise KeyError(f"Нет запуска {run_id}")
    return row


def _leader_of(conn: sqlite3.Connection, run_id: int, t: int) -> dict | None:
    row = conn.execute(
        "SELECT leader FROM frames WHERE run_id = ? AND t = ?", (run_id, t)
    ).fetchone()
    return None if row is None else json.loads(row["leader"])


def analogues(
    conn: sqlite3.Connection,
    run_id: int,
    t: int,
    horizon: int = 1,
    limit: int = 50,
) -> tuple[Analogue, ...]:
    """Сопоставимые аналоги того же запуска: исход созрел, окна не наложены."""
    run = _run_row(conn, run_id)
    window = int(run["window"])
    lo = window
    hi = t - max(int(horizon), window)
    if hi < lo:
        return ()
    current = state_at(conn, run_id, t)
    lead = current["лидер"]
    decision = current["решение"] or {}
    rows = conn.execute(
        """
        SELECT t, value, leader FROM frames
        WHERE run_id = ? AND t >= ? AND t <= ?
        ORDER BY t DESC LIMIT ?
        """,
        (run_id, lo, hi, int(limit)),
    ).fetchall()
    picked: list[tuple[sqlite3.Row, dict]] = []
    for row in rows:
        leader = json.loads(row["leader"])
        if leader["wave"] != lead["волна"]:
            continue
        if leader["gap"] != lead["отрыв"]:
            continue
        if bool(leader["tie"]) != bool(lead["равенство"]):
            continue
        if len(leader["core"]) != len(lead["ядро"]):
            continue
        picked.append((row, leader))
    if not picked:
        return ()
    steps = [int(row["t"]) + int(horizon) for row, _ in picked]
    placeholders = ",".join("?" for _ in steps)
    facts = {
        int(row["t"]): row
        for row in conn.execute(
            f"SELECT t, value, leader FROM frames WHERE run_id = ? AND t IN ({placeholders})",
            (run_id, *steps),
        ).fetchall()
    }
    result: list[Analogue] = []
    for row, leader in picked:
        future = facts.get(int(row["t"]) + int(horizon))
        if future is None:
            continue
        future_leader = json.loads(future["leader"])
        track = decision.get("трек")
        result.append(
            Analogue(
                t=int(row["t"]),
                horizon=int(horizon),
                matured_at=int(row["t"]) + int(horizon),
                event=int(row["value"]),
                wave=int(leader["wave"]),
                gap=leader["gap"],
                tie=bool(leader["tie"]),
                core_size=len(leader["core"]),
                decision_track=track,
                decision_kind=str(decision.get("вид", "")),
                event_ok=None if track is None else int(future["value"]) == int(track),
                process_ok=None if track is None else int(track) in future_leader["leaders"],
            )
        )
    return tuple(result)


def counterexample(
    conn: sqlite3.Connection,
    run_id: int,
    t: int,
    horizon: int = 1,
    limit: int = 50,
) -> Analogue | None:
    """Аналог с другим исходом: сначала промах при попадании текущего решения."""
    items = analogues(conn, run_id, t, horizon, limit)
    if not items:
        return None
    current = state_at(conn, run_id, t)["решение"] or {}
    track = current.get("трек")
    if track is None:
        return next((item for item in items if item.event_ok is not None), None)
    for item in items:
        if item.event_ok is False:
            return item
    return next((item for item in items if item.event_ok is True), None)


def propose(
    conn: sqlite3.Connection,
    run_id: int,
    t: int,
    kind: str,
    text: str,
    evidence: Sequence[str],
    available_at: int,
) -> int:
    """Неизменяемое предложение до проверки."""
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO proposals (run_id, t, kind, text, evidence, available_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, t, kind, text, json.dumps(list(evidence)), available_at, _now()),
        )
    return int(cursor.lastrowid)


def check(
    conn: sqlite3.Connection,
    proposal_id: int,
    t: int,
    horizon: int,
    verdict: str,
    evidence: Sequence[str],
    available_at: int,
) -> int:
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO checks (proposal_id, t, horizon, verdict, evidence, available_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (proposal_id, t, horizon, verdict, json.dumps(list(evidence)), available_at, _now()),
        )
    return int(cursor.lastrowid)


def hypothesis(
    conn: sqlite3.Connection,
    run_id: int,
    key: str,
    kind: str,
    text: str,
    evidence: Sequence[str],
    status: str,
    available_at: int,
) -> int:
    """Новая версия гипотезы: прежние версии не переписываются."""
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) AS version FROM hypotheses WHERE run_id = ? AND key = ?",
        (run_id, key),
    ).fetchone()
    version = int(row["version"]) + 1
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO hypotheses
                (run_id, key, version, kind, text, evidence, status, available_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                key,
                version,
                kind,
                text,
                json.dumps(list(evidence)),
                status,
                available_at,
                _now(),
            ),
        )
    return int(cursor.lastrowid)


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def read_journal(conn: sqlite3.Connection, run_id: int) -> dict:
    if not _has_table(conn, "proposals"):
        return {"предложения": [], "проверки": [], "гипотезы": []}
    proposals = conn.execute(
        "SELECT * FROM proposals WHERE run_id = ? ORDER BY id", (run_id,)
    ).fetchall()
    checks = conn.execute(
        """
        SELECT c.* FROM checks AS c JOIN proposals AS p ON p.id = c.proposal_id
        WHERE p.run_id = ? ORDER BY c.id
        """,
        (run_id,),
    ).fetchall()
    hypotheses = conn.execute(
        "SELECT * FROM hypotheses WHERE run_id = ? ORDER BY key, version", (run_id,)
    ).fetchall()
    return {
        "предложения": [
            {
                "id": row["id"],
                "t": row["t"],
                "вид": row["kind"],
                "текст": row["text"],
                "доказательства": json.loads(row["evidence"]),
                "доступно": row["available_at"],
            }
            for row in proposals
        ],
        "проверки": [
            {
                "id": row["id"],
                "предложение": row["proposal_id"],
                "t": row["t"],
                "горизонт": row["horizon"],
                "вердикт": row["verdict"],
                "доказательства": json.loads(row["evidence"]),
                "доступно": row["available_at"],
            }
            for row in checks
        ],
        "гипотезы": [
            {
                "id": row["id"],
                "ключ": row["key"],
                "версия": row["version"],
                "вид": row["kind"],
                "текст": row["text"],
                "доказательства": json.loads(row["evidence"]),
                "статус": row["status"],
                "доступно": row["available_at"],
            }
            for row in hypotheses
        ],
    }


def ui_journal(conn: sqlite3.Connection, run_id: int, t: int) -> dict:
    """Компактная карточка журнала: только то, что доступно на t."""
    journal_view = read_journal(conn, run_id)
    return {
        "t": t,
        "предложения": [item for item in journal_view["предложения"] if item["доступно"] <= t],
        "проверки": [item for item in journal_view["проверки"] if item["доступно"] <= t],
        "гипотезы": [item for item in journal_view["гипотезы"] if item["доступно"] <= t],
    }


@dataclass(frozen=True, slots=True)
class Choice:
    agent: str
    t: int
    track: int | None
    reason: str
    candidates: tuple[int, ...]


def baseline_choice(state: dict) -> Choice:
    decision = state["решение"] or {}
    return Choice(
        agent=AGENT_BASELINE,
        t=int(state["t"]),
        track=decision.get("трек"),
        reason=str(decision.get("основание", "нет решения")),
        candidates=tuple(decision.get("кандидаты", ())),
    )


def frame_choice(state: dict) -> Choice:
    """Агент текущего кадра без памяти: только лидер, рост и равенство."""
    lead = state["лидер"]
    leaders = tuple(lead["треки"])
    growth = tuple(lead["рост"])
    if not leaders:
        return Choice(AGENT_FRAME, int(state["t"]), None, "нет лидера", ())
    best = max(growth)
    if best <= 0:
        return Choice(AGENT_FRAME, int(state["t"]), None, "нет роста", leaders)
    top = [
        track
        for track, value in zip(leaders, growth, strict=True)
        if value == best
    ]
    if len(top) > 1:
        return Choice(AGENT_FRAME, int(state["t"]), None, "равенство роста", leaders)
    return Choice(AGENT_FRAME, int(state["t"]), top[0], "рост лидера", leaders)


def history_choice(state: dict) -> Choice:
    """Агент с историей доступных сценариев: ослабление и возврат."""
    scenarios = state["сценарии"]
    weak = {
        int(item["трек"])
        for item in scenarios
        if item["вид"] in (tj.SCENARIO_EXHAUSTED, tj.SCENARIO_SUPPRESSED)
    }
    returns = sorted(
        int(item["трек"]) for item in scenarios if item["вид"] == tj.SCENARIO_RETURN
    )
    leaders = tuple(state["лидер"]["треки"])
    if leaders and leaders[0] in weak:
        return Choice(
            AGENT_HISTORY,
            int(state["t"]),
            None,
            "сценарий ослабления лидера",
            leaders,
        )
    for track in returns:
        if track in leaders:
            return Choice(AGENT_HISTORY, int(state["t"]), track, "сценарий возврата", leaders)
    if returns:
        return Choice(
            AGENT_HISTORY,
            int(state["t"]),
            None,
            "возврат вне первых мест",
            tuple(returns),
        )
    return frame_choice(state)


def _fact(conn: sqlite3.Connection, run_id: int, t: int) -> tuple[int, tuple[int, ...]] | None:
    row = conn.execute(
        "SELECT value, leader FROM frames WHERE run_id = ? AND t = ?", (run_id, t)
    ).fetchone()
    if row is None:
        return None
    return int(row["value"]), tuple(json.loads(row["leader"])["leaders"])


def _run_meta(conn: sqlite3.Connection, run_id: int) -> dict:
    row = conn.execute(
        """
        SELECT r.algorithm, s.checksum FROM runs AS r
        JOIN sources AS s ON s.id = r.source_id WHERE r.id = ?
        """,
        (run_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Нет запуска {run_id}")
    return {"алгоритм": row["algorithm"], "checksum": row["checksum"]}


def compare_agents(
    conn: sqlite3.Connection,
    run_id: int,
    horizon: int = 1,
    limit: int = 600,
    journal_conn: sqlite3.Connection | None = None,
) -> dict:
    """Сравнить три способа выбора с фактом на горизонте при бюджете 1."""
    if int(horizon) not in tj.HORIZONS:
        raise ValueError(f"Горизонт должен быть в диапазоне 1..{max(tj.HORIZONS)}")
    meta = _run_meta(conn, run_id)
    rows = conn.execute(
        """
        SELECT t FROM decisions WHERE run_id = ? ORDER BY t LIMIT ?
        """,
        (run_id, int(limit)),
    ).fetchall()
    agents = (AGENT_BASELINE, AGENT_FRAME, AGENT_HISTORY)
    stats = {
        name: {
            "выборов": 0,
            "отказов": 0,
            "оценено": 0,
            "событие": 0,
            "процесс": 0,
            "кандидатов": 0,
        }
        for name in agents
    }
    pairs = {
        "кадр_к_исходному": (AGENT_BASELINE, AGENT_FRAME),
        "история_к_исходному": (AGENT_BASELINE, AGENT_HISTORY),
        "история_к_кадру": (AGENT_FRAME, AGENT_HISTORY),
    }
    compared = {
        name: {"исправлено": 0, "внесено": 0, "оба_верно": 0, "оба_мимо": 0}
        for name in pairs
    }
    same_candidates = 0
    frames = 0
    for row in rows:
        t = int(row["t"])
        state = state_at(conn, run_id, t)
        choices = {
            AGENT_BASELINE: baseline_choice(state),
            AGENT_FRAME: frame_choice(state),
            AGENT_HISTORY: history_choice(state),
        }
        proposals: dict[str, int] = {}
        if journal_conn is not None:
            for name, choice in choices.items():
                proposals[name] = propose(
                    journal_conn,
                    run_id,
                    t,
                    KIND_RULE,
                    f"{name}: {choice.reason}",
                    (
                        f"checksum={meta['checksum']}",
                        f"алгоритм={meta['алгоритм']}",
                        f"конфигурация=горизонт:{int(horizon)},предел:{int(limit)}",
                        f"t={t}",
                        f"метод={METHOD_VERSION}",
                        f"выбор={choice.track}",
                    ),
                    t,
                )
        fact = _fact(conn, run_id, t + int(horizon))
        if fact is None:
            continue
        frames += 1
        event, leaders = fact
        for name, choice in choices.items():
            item = stats[name]
            item["кандидатов"] += len(choice.candidates)
            if choice.track is None:
                item["отказов"] += 1
                verdict = VERDICT_REFUSED
            else:
                item["выборов"] += 1
                item["оценено"] += 1
                item["событие"] += int(choice.track == event)
                item["процесс"] += int(choice.track in leaders)
                verdict = VERDICT_SUPPORTED if choice.track == event else VERDICT_REFUTED
            if journal_conn is not None:
                check(
                    journal_conn,
                    proposals[name],
                    t,
                    int(horizon),
                    verdict,
                    (
                        f"t={t + int(horizon)}",
                        f"событие={event}",
                        f"лидеры={list(leaders)}",
                        f"метод={METHOD_VERSION}",
                    ),
                    t + int(horizon),
                )
        if len({len(choice.candidates) for choice in choices.values()}) == 1:
            same_candidates += 1
        for name, (left, right) in pairs.items():
            base = choices[left].track
            track = choices[right].track
            if base is None or track is None:
                continue
            base_ok = base == event
            agent_ok = track == event
            if base_ok and agent_ok:
                compared[name]["оба_верно"] += 1
            elif base_ok and not agent_ok:
                compared[name]["внесено"] += 1
            elif agent_ok and not base_ok:
                compared[name]["исправлено"] += 1
            else:
                compared[name]["оба_мимо"] += 1
    for item in stats.values():
        item["покрытие"] = 0.0 if frames == 0 else round(item["выборов"] / frames, 4)
        item["кандидатов_средне"] = (
            0.0 if frames == 0 else round(item["кандидатов"] / frames, 4)
        )
    return {
        "запуск": run_id,
        "горизонт": int(horizon),
        "кадров": frames,
        "агенты": stats,
        "сравнения": compared,
        "одинаковые_кандидаты": same_candidates,
    }


def compare_horizons(
    conn: sqlite3.Connection,
    run_id: int,
    horizons: Sequence[int] = tj.HORIZONS,
    limit: int = 600,
    journal_conn: sqlite3.Connection | None = None,
) -> dict:
    """Сравнение трёх способов выбора на горизонтах 1..3."""
    return {
        str(int(horizon)): compare_agents(
            conn, run_id, int(horizon), limit, journal_conn
        )
        for horizon in horizons
    }


def joint_control(trajectory: tj.Trajectory, limit: int | None = None) -> dict:
    """Сколько решений объясняется только стыком и что даёт исключение стыка."""
    steps = {(item.t, item.track): item for item in trajectory.transitions}
    only_joint = 0
    only_field = 0
    both = 0
    neither = 0
    changed = 0
    refused = 0
    switched = 0
    kept = 0
    total = 0
    for decision in trajectory.decisions:
        if decision.track is None:
            continue
        if limit is not None and total >= int(limit):
            break
        step = steps.get((decision.t, decision.track))
        if step is None:
            continue
        total += 1
        joint = step.joint_part != 0
        field = step.field_part != 0
        if joint and not field:
            only_joint += 1
        elif field and not joint:
            only_field += 1
        elif joint and field:
            both += 1
        else:
            neither += 1
        frame = trajectory.frame_at(decision.t)
        joint_only = tuple(
            track
            for track in frame.active
            if (item := steps.get((decision.t, track))) is not None
            and item.joint_part != 0
            and item.field_part == 0
        )
        active = tuple(track for track in frame.active if track not in joint_only)
        if not active:
            continue
        _, after = wl.recompute_decision(trajectory, decision.t, active=active)
        if (after.track, after.kind) != (decision.track, decision.kind):
            changed += 1
            if after.track is None:
                refused += 1
            else:
                switched += 1
        else:
            kept += 1
    return {
        "решений": total,
        "только_стык": only_joint,
        "только_поле": only_field,
        "стык_и_поле": both,
        "ни_то_ни_другое": neither,
        "исключение_стыка": {
            "изменилось": changed,
            "стало_отказом": refused,
            "сменило_трек": switched,
            "сохранилось": kept,
        },
    }


def real_check(
    db_path: str | Path = journal.DEFAULT_DB,
    order: int = 1,
    window: int = 240,
    horizon: int = 1,
    limit: int = 600,
    journal_path: str | Path | None = DEFAULT_DB,
) -> dict:
    """Реальное сравнение одного ордера W240 на data/trajectory.db."""
    conn = journal.connect(db_path)
    journal_conn = None if journal_path is None else connect(journal_path)
    try:
        runs = journal.read_runs(conn)
        run = next(
            (
                item
                for item in runs
                if item["order_no"] == order
                and item["window"] == window
                and item["off_tracks"] == "[]"
                and item["state"] == journal.STATE_READY
            ),
            None,
        )
        if run is None:
            raise KeyError(f"Нет готового запуска ордер {order} W{window}")
        source = Path(run["path"])
        checksum_ok = False
        if source.exists():
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            checksum_ok = digest == run["checksum"]
        rows = conn.execute(
            """
            SELECT t FROM decisions
            WHERE run_id = ? AND kind = ? ORDER BY t LIMIT 200
            """,
            (run["id"], tj.DECISION_CANDIDATE),
        ).fetchall()
        t = None
        items: tuple[Analogue, ...] = ()
        for row in rows:
            candidate_t = int(row["t"])
            found = analogues(conn, run["id"], candidate_t, horizon)
            if found:
                t = candidate_t
                items = found
                break
        if t is None and rows:
            t = int(rows[0]["t"])
            items = analogues(conn, run["id"], t, horizon)
        state = state_at(conn, run["id"], t) if t is not None else None
        counter = counterexample(conn, run["id"], t, horizon) if t is not None else None
        agents = compare_horizons(conn, run["id"], tj.HORIZONS, limit, journal_conn)
    finally:
        if journal_conn is not None:
            journal_conn.close()
        conn.close()
    archive = tj.load_archive(source)
    trajectory = tj.analyze(archive, order, window)
    return {
        "база": str(db_path),
        "запуск": run["id"],
        "ордер": order,
        "окно": window,
        "состояние": run["state"],
        "путь": str(source),
        "существует": source.exists(),
        "checksum": run["checksum"],
        "checksum_совпал": checksum_ok,
        "строк": run["rows"],
        "t": t,
        "решение": None if state is None else state["решение"],
        "аналоги": [
            {
                "t": item.t,
                "созрел": item.matured_at,
                "событие": item.event,
                "исход": item.event_ok,
                "процесс": item.process_ok,
            }
            for item in items
        ],
        "контрпример": None
        if counter is None
        else {
            "t": counter.t,
            "созрел": counter.matured_at,
            "событие": counter.event,
            "исход": counter.event_ok,
            "процесс": counter.process_ok,
        },
        "агенты": agents,
        "стык": joint_control(trajectory),
    }


def ui_observer(
    conn: sqlite3.Connection,
    run_id: int,
    t: int,
    horizon: int = 1,
    limit: int = 20,
) -> dict:
    """Компактная карточка наблюдателя для интерфейса."""
    state = state_at(conn, run_id, t)
    items = analogues(conn, run_id, t, horizon, limit)
    counter = counterexample(conn, run_id, t, horizon, limit)
    return {
        "t": t,
        "решение": state["решение"],
        "лидер": state["лидер"]["треки"],
        "аналоги": [
            {"t": item.t, "созрел": item.matured_at, "исход": item.event_ok}
            for item in items
        ],
        "контрпример": None if counter is None else counter.t,
        "журнал": ui_journal(conn, run_id, t),
    }
