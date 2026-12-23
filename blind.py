from __future__ import annotations

import json
import random
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import config

MIN_ANCHORS = 2
MAX_ANCHORS = 3
MAX_CANDIDATES = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS blind_frames (
    id INTEGER PRIMARY KEY,
    checksum TEXT NOT NULL,
    filename TEXT,
    matrix_size INTEGER NOT NULL,
    position INTEGER NOT NULL,
    hist_back INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    series INTEGER,
    anchors TEXT,
    excluded TEXT,
    candidates TEXT,
    thinned INTEGER,
    saved_at TEXT,
    winners TEXT,
    revealed_at TEXT,
    UNIQUE(checksum, matrix_size, position)
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open the blind-labelling database, creating its table when missing."""
    target = Path(path) if path is not None else Path(config.BLIND_DB)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.isolation_level = None
    conn.executescript(SCHEMA)
    return conn


def min_excluded(nums: int) -> int:
    """Minimum excluded numbers: half of the row plus one (11 of 20)."""
    return int(nums) // 2 + 1


def plan_frames(rows: int, matrix_size: int, rng: random.Random) -> list[int]:
    """Shuffled H-back of every frame; a block of M+1 rows keeps outcomes out of windows."""
    block = int(matrix_size) + 1
    count = int(rows) // block
    if count <= 0:
        raise ValueError(
            f"В архиве {int(rows)} строк: для одного кадра нужно не меньше {block}"
        )
    offset = rng.randrange(0, int(rows) - count * block + 1)
    plan = [offset + index * block + 1 for index in range(count)]
    rng.shuffle(plan)
    return plan


def ensure_plan(
    conn: sqlite3.Connection,
    checksum: str,
    filename: str | None,
    rows: int,
    matrix_size: int,
) -> int:
    """Insert the frame plan once and return the number of frames."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        found = conn.execute(
            "SELECT COUNT(*) FROM blind_frames WHERE checksum = ? AND matrix_size = ?",
            (checksum, int(matrix_size)),
        ).fetchone()[0]
        if found:
            conn.commit()
            return int(found)
        plan = plan_frames(rows, matrix_size, random.SystemRandom())
        created = _now()
        conn.executemany(
            "INSERT INTO blind_frames"
            " (checksum, filename, matrix_size, position, hist_back, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [
                (checksum, filename, int(matrix_size), position, hist_back, created)
                for position, hist_back in enumerate(plan)
            ],
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return len(plan)


def current_frame(
    conn: sqlite3.Connection,
    checksum: str,
    matrix_size: int,
) -> dict | None:
    """First frame of the plan that has no saved record yet."""
    row = conn.execute(
        "SELECT * FROM blind_frames WHERE checksum = ? AND matrix_size = ?"
        " AND saved_at IS NULL ORDER BY position LIMIT 1",
        (checksum, int(matrix_size)),
    ).fetchone()
    return dict(row) if row is not None else None


def frame_by_id(conn: sqlite3.Connection, frame_id: int) -> dict | None:
    row = conn.execute(
        "SELECT * FROM blind_frames WHERE id = ?", (int(frame_id),)
    ).fetchone()
    return dict(row) if row is not None else None


def progress(conn: sqlite3.Connection, checksum: str, matrix_size: int) -> tuple[int, int]:
    """Saved and total frames of one archive."""
    row = conn.execute(
        "SELECT COUNT(*) AS total, COUNT(saved_at) AS saved FROM blind_frames"
        " WHERE checksum = ? AND matrix_size = ?",
        (checksum, int(matrix_size)),
    ).fetchone()
    return int(row["saved"]), int(row["total"])


def frame_window(
    data: np.ndarray,
    hist_back: int,
    matrix_size: int,
    series: int,
) -> np.ndarray:
    """Window of one frame: all orders for series 0, one column otherwise."""
    array = np.asarray(data)
    start = int(hist_back)
    stop = start + int(matrix_size)
    if start < 0 or stop > array.shape[0]:
        raise ValueError("Окно кадра выходит за границы архива")
    if int(series) <= 0:
        return array[start:stop]
    column = int(series) - 1
    if column >= array.shape[1]:
        raise ValueError(f"Ордер {int(series)} вне архива")
    return array[start:stop, column]


def passing_tracks(
    sum_tracks: np.ndarray,
    x: int,
    deep: int,
    excluded: Sequence[int] = (),
) -> list[int]:
    """1-based numbers whose depth at column x equals deep."""
    column = np.asarray(sum_tracks)[int(x)]
    skip = {int(number) for number in excluded or ()}
    return [
        index + 1
        for index, value in enumerate(column)
        if int(value) == int(deep) and (index + 1) not in skip
    ]


def validate(
    anchors: Sequence[Sequence[int]],
    excluded: Sequence[int],
    candidates: Sequence[int],
    nums: int,
    matrix_size: int,
) -> None:
    """Check one draft against the labelling rules; raises ValueError."""
    cells = [list(cell) for cell in anchors or ()]
    if not MIN_ANCHORS <= len(cells) <= MAX_ANCHORS:
        raise ValueError(f"Нужно от {MIN_ANCHORS} до {MAX_ANCHORS} опорных точек")
    seen: set[tuple[int, int]] = set()
    for cell in cells:
        if len(cell) != 2:
            raise ValueError("Опорная точка задаётся парой x и глубина")
        x = int(cell[0])
        if not 0 <= x < int(matrix_size):
            raise ValueError(f"Опорная точка x={x} вне матрицы 0..{int(matrix_size) - 1}")
        key = (x, int(cell[1]))
        if key in seen:
            raise ValueError("Опорные точки не должны повторяться")
        seen.add(key)

    numbers = [int(value) for value in excluded or ()]
    if len(set(numbers)) != len(numbers):
        raise ValueError("Исключённые числа не должны повторяться")
    for number in numbers:
        if not 1 <= number <= int(nums):
            raise ValueError(f"Число {number} вне диапазона 1..{int(nums)}")
    need = min_excluded(nums)
    if len(numbers) < need:
        raise ValueError(f"Нужно исключить не меньше {need} чисел, исключено {len(numbers)}")
    if len(numbers) >= int(nums):
        raise ValueError("Нельзя исключить все числа")

    picked = [int(value) for value in candidates or ()]
    if len(picked) > MAX_CANDIDATES:
        raise ValueError(f"Кандидатов не больше {MAX_CANDIDATES}")
    if len(set(picked)) != len(picked):
        raise ValueError("Кандидаты не должны повторяться")
    for number in picked:
        if not 1 <= number <= int(nums):
            raise ValueError(f"Число {number} вне диапазона 1..{int(nums)}")
        if number in set(numbers):
            raise ValueError(f"Число {number} исключено и не может быть кандидатом")


def save_frame(
    conn: sqlite3.Connection,
    frame_id: int,
    series: int,
    anchors: Sequence[Sequence[int]],
    excluded: Sequence[int],
    candidates: Sequence[int],
    thinned: bool,
) -> None:
    """Write the draft of one frame; a saved record is never overwritten."""
    conn.execute("BEGIN IMMEDIATE")
    cursor = conn.execute(
        "UPDATE blind_frames SET series = ?, anchors = ?, excluded = ?, candidates = ?,"
        " thinned = ?, saved_at = ? WHERE id = ? AND saved_at IS NULL",
        (
            int(series),
            json.dumps([list(cell) for cell in anchors]),
            json.dumps([int(value) for value in excluded]),
            json.dumps([int(value) for value in candidates]),
            int(bool(thinned)),
            _now(),
            int(frame_id),
        ),
    )
    conn.commit()
    if cursor.rowcount != 1:
        raise ValueError("Кадр уже сохранён: запись не изменяется")


def reveal(conn: sqlite3.Connection, frame_id: int, data: np.ndarray) -> list[int]:
    """Outcome of a saved frame; the save must be committed before this call."""
    frame = frame_by_id(conn, frame_id)
    if frame is None:
        raise ValueError("Кадр не найден")
    if not frame.get("saved_at"):
        raise ValueError("Сначала сохраните разметку кадра")
    if frame.get("winners"):
        return [int(value) for value in json.loads(frame["winners"])]

    array = np.asarray(data)
    row = int(frame["hist_back"]) - 1
    if row < 0 or row >= array.shape[0]:
        raise ValueError("Строка исхода вне архива")
    series = int(frame.get("series") or 0)
    winners = (
        [int(value) for value in array[row]]
        if series <= 0
        else [int(array[row, series - 1])]
    )

    conn.execute("BEGIN IMMEDIATE")
    conn.execute(
        "UPDATE blind_frames SET winners = ?, revealed_at = ?"
        " WHERE id = ? AND winners IS NULL",
        (json.dumps(winners), _now(), int(frame_id)),
    )
    conn.commit()
    return winners
