"""Волновой эксперимент этапа 6 (docs/audit_astra63.md §4).

Сумма склеенных путей с кратностью, арифметическое вычитание, отключение
участников с полным пересчётом через trajectory.py и локальная комплексная
проекция из прошлого. Измерения не меняются: всё считается заново из архива
или читается из готовой траектории.
"""

from __future__ import annotations

import cmath
import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import config
import journal
import trajectory as tj

PHASE_MIN_MODULE = 0.25
PHASE_MIN_SAMPLES = 4
PHASE_WEIGHTS = "хэнн"


def wrap_phase(value: float) -> float:
    """Привести угол к интервалу (-pi, pi]."""
    wrapped = (float(value) + math.pi) % (2 * math.pi) - math.pi
    return math.pi if wrapped == -math.pi else wrapped


@dataclass(frozen=True, slots=True)
class PathSum:
    t: int
    positive: int
    negative: int
    total: int
    multiplicity: tuple[tuple[int, int], ...]
    cells: int
    repeated: int
    per_track: tuple[tuple[int, int], ...]


def path_sum(frame: tj.Frame) -> PathSum:
    """Сумма склеенных путей: стороны раздельно, кратность ячейки явно."""
    per_track = tuple((track, frame.wave[track - 1]) for track in frame.active)
    positive = sum(value for _, value in per_track if value > 0)
    negative = sum(value for _, value in per_track if value < 0)
    counts: dict[int, int] = {}
    for track in frame.active:
        depth = frame.depths[track - 1]
        counts[depth] = counts.get(depth, 0) + 1
    multiplicity = tuple(sorted(counts.items()))
    cells = sum(frame.field[depth] for depth in counts)
    total = positive + negative
    return PathSum(
        t=frame.t,
        positive=positive,
        negative=negative,
        total=total,
        multiplicity=multiplicity,
        cells=cells,
        repeated=total - cells,
        per_track=per_track,
    )


def path_sum_at(trajectory: tj.Trajectory, t: int) -> PathSum:
    return path_sum(trajectory.frame_at(t))


def subtract_curve(total: int, curve: int) -> int:
    """Вычесть готовую кривую из фиксированной суммы при неизменном окружении."""
    return int(total) - int(curve)


def arithmetic_delta(frame: tj.Frame, track: int) -> int:
    """Арифметический вклад трека: его собственное значение в общей шкале."""
    return frame.wave[track - 1]


def disable(
    archive: tj.Archive,
    order: int,
    window: int,
    tracks: Sequence[int],
) -> tj.Trajectory:
    """Отключить участников на входе и полностью пересчитать поле."""
    return tj.analyze(archive, order, window, off_tracks=tuple(tracks))


def peaks_view(frame: tj.Frame) -> list[dict]:
    return [
        {
            "глубина": peak.depth,
            "высота": peak.height,
            "плато": list(peak.span),
            "участники": list(peak.members),
        }
        for peak in frame.peaks
    ]


def decision_view(decision: tj.Decision) -> dict:
    return {
        "вид": decision.kind,
        "трек": decision.track,
        "основание": decision.reason,
        "горизонт": decision.horizon,
        "кандидаты": list(decision.candidates),
        "равенство": decision.tie,
    }


def frame_delta(full: tj.Frame, off: tj.Frame) -> dict:
    """Разность поля и волны между полным расчётом и расчётом без участников."""
    return {
        "поле": {
            str(depth): off.field[depth] - full.field[depth]
            for depth in range(len(full.field))
        },
        "волна": {
            str(track): off.wave[track - 1] - full.wave[track - 1]
            for track in full.active
        },
        "пики_до": peaks_view(full),
        "пики_после": peaks_view(off),
    }


def compare_disable(
    archive: tj.Archive,
    order: int,
    window: int,
    tracks: Sequence[int],
    t: int,
    full: tj.Trajectory | None = None,
) -> dict:
    """Сравнить решение до и после отключения участников."""
    off_tracks = tuple(sorted({int(track) for track in tracks}))
    base = full if full is not None else tj.analyze(archive, order, window)
    off = tj.analyze(archive, order, window, off_tracks=off_tracks)
    full_frame = base.frame_at(t)
    off_frame = off.frame_at(t)
    before = base.decision_at(t)
    after = off.decision_at(t)
    return {
        "t": t,
        "ордер": order,
        "окно": window,
        "отключены": list(off_tracks),
        "решение_до": decision_view(before),
        "решение_после": decision_view(after),
        "изменилось": (before.track, before.kind) != (after.track, after.kind),
        "лидер_до": list(base.leadership_at(t).leaders),
        "лидер_после": list(off.leadership_at(t).leaders),
        "сумма_до": path_sum(full_frame).total,
        "сумма_после": path_sum(off_frame).total,
        "разность": frame_delta(full_frame, off_frame),
        "глубины_до": {track: full_frame.depths[track - 1] for track in off_tracks},
        "глубины_после": {track: off_frame.depths[track - 1] for track in off_tracks},
    }


def pair_remainder(
    archive: tj.Archive,
    order: int,
    window: int,
    first: int,
    second: int,
    t: int,
) -> dict:
    """Остаток Δij − Δi − Δj для суммы путей и для волны лидера."""
    full = tj.analyze(archive, order, window)
    only_first = tj.analyze(archive, order, window, off_tracks=(first,))
    only_second = tj.analyze(archive, order, window, off_tracks=(second,))
    both = tj.analyze(archive, order, window, off_tracks=(first, second))
    full_frame = full.frame_at(t)
    both_frame = both.frame_at(t)
    totals = {
        "полная": path_sum(full_frame).total,
        "без_первого": path_sum(only_first.frame_at(t)).total,
        "без_второго": path_sum(only_second.frame_at(t)).total,
        "без_пары": path_sum(both_frame).total,
    }
    waves = {
        "полная": full.leadership_at(t).wave,
        "без_первого": only_first.leadership_at(t).wave,
        "без_второго": only_second.leadership_at(t).wave,
        "без_пары": both.leadership_at(t).wave,
    }
    delta_total = {
        "первый": totals["полная"] - totals["без_первого"],
        "второй": totals["полная"] - totals["без_второго"],
        "пара": totals["полная"] - totals["без_пары"],
    }
    delta_wave = {
        "первый": waves["полная"] - waves["без_первого"],
        "второй": waves["полная"] - waves["без_второго"],
        "пара": waves["полная"] - waves["без_пары"],
    }
    return {
        "t": t,
        "ордер": order,
        "окно": window,
        "пара": [first, second],
        "суммы": totals,
        "дельты_суммы": delta_total,
        "остаток_суммы": delta_total["пара"] - delta_total["первый"] - delta_total["второй"],
        "волны": waves,
        "дельты_волны": delta_wave,
        "остаток_волны": delta_wave["пара"] - delta_wave["первый"] - delta_wave["второй"],
        "решение_до": decision_view(full.decision_at(t)),
        "решение_после": decision_view(both.decision_at(t)),
    }


def core_at(trajectory: tj.Trajectory, t: int) -> tuple[int, ...]:
    """Ядро, видимое на t по событиям эпизодов с моментом доступности."""
    core: set[int] = set()
    for episode in trajectory.episodes:
        if episode.born > t or (episode.closed is not None and episode.closed <= t):
            continue
        visible = tj._episode_as_of(episode, t)
        if visible.detected is not None:
            core |= set(visible.core)
    return tuple(sorted(core))


def recompute_decision(
    trajectory: tj.Trajectory,
    t: int,
    active: Sequence[int] | None = None,
) -> tuple[tj.Leadership, tj.Decision]:
    """Пересчитать лидера и решение на t для заданного состава активных треков."""
    frame = trajectory.frame_at(t)
    if active is not None:
        frame = dataclasses.replace(frame, active=tuple(int(track) for track in active))
    previous = None
    for item in trajectory.frames:
        if item.t == t - 1:
            previous = item
            break
    core = core_at(trajectory, t)
    lead = tj._leadership(frame, previous, core)
    return lead, tj._decision(frame, lead, core)


def recompute_audit(trajectory: tj.Trajectory) -> dict:
    """Сверка локального пересчёта с решениями траектории без фильтра."""
    steps: list[int] = []
    for frame in trajectory.frames:
        _, decision = recompute_decision(trajectory, frame.t)
        if decision != trajectory.decision_at(frame.t):
            steps.append(frame.t)
    return {
        "кадров": len(trajectory.frames),
        "совпало": len(trajectory.frames) - len(steps),
        "расхождений": len(steps),
        "шаги": steps,
    }


@dataclass(frozen=True, slots=True)
class Projection:
    t: int
    freq: float
    window: int
    samples: int
    module: float
    phase: float | None
    trend: float
    remainder: tuple[float, ...]
    interpretable: bool


def phase_projection(
    series: Sequence[float],
    t: int,
    freq: float,
    window: int,
    start: int = 1,
    min_module: float = PHASE_MIN_MODULE,
) -> Projection:
    """C(f,X) = Σ w[j] r[X−j] exp(+2πi f j) по окну, заканчивающемуся в X.

    series[i] — значение шага start+i. Медленная составляющая снимается
    средним по доступному окну и возвращается отдельно как trend.
    """
    available = t - start + 1
    samples = min(int(window), available)
    if samples < PHASE_MIN_SAMPLES:
        return Projection(
            t=t,
            freq=freq,
            window=window,
            samples=max(samples, 0),
            module=0.0,
            phase=None,
            trend=0.0,
            remainder=(),
            interpretable=False,
        )
    raw = [float(series[t - start - j]) for j in range(samples)]
    trend = sum(raw) / samples
    remainder = [value - trend for value in raw]
    if samples > 1:
        weights = [
            0.5 - 0.5 * math.cos(2 * math.pi * j / (samples - 1)) for j in range(samples)
        ]
    else:
        weights = [1.0]
    total = sum(weights)
    projection = sum(
        weight * value * cmath.exp(2j * math.pi * freq * j)
        for j, (weight, value) in enumerate(zip(weights, remainder, strict=True))
    )
    module = abs(projection) / total
    interpretable = module >= min_module
    return Projection(
        t=t,
        freq=freq,
        window=window,
        samples=samples,
        module=module,
        phase=wrap_phase(cmath.phase(projection)) if interpretable else None,
        trend=trend,
        remainder=tuple(remainder),
        interpretable=interpretable,
    )


def wave_series(
    trajectory: tj.Trajectory,
    track: int,
    upto: int | None = None,
) -> tuple[int, tuple[float, ...]]:
    """Ряд волны трека в хронологическом порядке и номер его первого шага."""
    if not trajectory.frames:
        return 1, ()
    start = trajectory.frames[0].t
    last = trajectory.frames[-1].t if upto is None else min(upto, trajectory.frames[-1].t)
    values = [
        float(frame.wave[track - 1]) for frame in trajectory.frames if frame.t <= last
    ]
    return start, tuple(values)


def phase_at(
    trajectory: tj.Trajectory,
    t: int,
    freq: float,
    window: int,
    min_module: float = PHASE_MIN_MODULE,
) -> dict[int, Projection]:
    frame = trajectory.frame_at(t)
    result: dict[int, Projection] = {}
    for track in frame.active:
        start, values = wave_series(trajectory, track, upto=t)
        result[track] = phase_projection(
            values, t, freq, window, start=start, min_module=min_module
        )
    return result


def phase_filter(
    frame: tj.Frame,
    projections: dict[int, Projection],
    min_module: float = PHASE_MIN_MODULE,
) -> tuple[tj.Frame, tuple[int, ...]]:
    """Оставить в составе только треки с читаемой фазой."""
    kept = tuple(
        track
        for track in frame.active
        if track in projections
        and projections[track].interpretable
        and projections[track].module >= min_module
    )
    if not kept:
        return frame, ()
    dropped = tuple(track for track in frame.active if track not in kept)
    return dataclasses.replace(frame, active=kept), dropped


def compare_phase(
    trajectory: tj.Trajectory,
    t: int,
    freq: float,
    window: int,
    min_module: float = PHASE_MIN_MODULE,
) -> dict:
    """Сравнить решение до и после фильтра фазы на одном и том же кадре."""
    frame = trajectory.frame_at(t)
    projections = phase_at(trajectory, t, freq, window, min_module)
    filtered, dropped = phase_filter(frame, projections, min_module)
    lead, decision = recompute_decision(trajectory, t, active=filtered.active)
    before = trajectory.decision_at(t)
    return {
        "t": t,
        "частота": freq,
        "окно": window,
        "порог_модуля": min_module,
        "применён": bool(dropped),
        "исключены": list(dropped),
        "решение_до": decision_view(before),
        "решение_после": decision_view(decision),
        "изменилось": (before.track, before.kind) != (decision.track, decision.kind),
        "лидер_до": list(trajectory.leadership_at(t).leaders),
        "лидер_после": list(lead.leaders),
        "проекции": {
            str(track): {
                "модуль": round(item.module, 6),
                "фаза": None if item.phase is None else round(item.phase, 6),
                "читается": item.interpretable,
                "точек": item.samples,
            }
            for track, item in projections.items()
        },
    }


def sine_probe(
    freq: float = 0.125,
    shift: float = 0.3,
    length: int = 64,
    amplitude: float = 1.0,
    window: int = 32,
    min_module: float = PHASE_MIN_MODULE,
) -> dict:
    """Проверка проекции на косинусе с известным сдвигом."""
    series = [
        amplitude * math.cos(2 * math.pi * freq * n + shift) for n in range(1, length + 1)
    ]
    projection = phase_projection(series, length, freq, window, min_module=min_module)
    expected = wrap_phase(2 * math.pi * freq * length + shift)
    error = None if projection.phase is None else wrap_phase(projection.phase - expected)
    return {
        "частота": freq,
        "сдвиг": shift,
        "длина": length,
        "окно": window,
        "амплитуда": amplitude,
        "ожидаемая_фаза": expected,
        "модуль": projection.module,
        "фаза": projection.phase,
        "ошибка": error,
        "читается": projection.interpretable,
    }


def weak_amplitude_probe(
    freq: float = 0.125,
    shift: float = 0.3,
    length: int = 64,
    amplitude: float = 0.01,
    window: int = 32,
    min_module: float = PHASE_MIN_MODULE,
) -> dict:
    """Малый модуль: фазу не интерпретировать."""
    result = sine_probe(freq, shift, length, amplitude, window, min_module)
    result["порог_модуля"] = min_module
    return result


def ui_wave(
    trajectory: tj.Trajectory,
    t: int,
    freq: float = 0.125,
    window: int = 32,
    min_module: float = PHASE_MIN_MODULE,
) -> dict:
    """Компактная карточка волнового эксперимента для интерфейса."""
    frame = trajectory.frame_at(t)
    total = path_sum(frame)
    lead = trajectory.leadership_at(t)
    phase = compare_phase(trajectory, t, freq, window, min_module)
    return {
        "t": t,
        "сумма": {
            "плюс": total.positive,
            "минус": total.negative,
            "итого": total.total,
            "ячейки": total.cells,
            "повтор": total.repeated,
            "кратность": [list(item) for item in total.multiplicity],
        },
        "пики": peaks_view(frame),
        "лидер": {"треки": list(lead.leaders), "отрыв": lead.gap},
        "решение": decision_view(trajectory.decision_at(t)),
        "фаза": phase["проекции"],
        "фаза_изменила": phase["изменилось"],
        "фаза_исключила": phase["исключены"],
    }


def real_wave_check(
    archive_path: str | Path = config.DEFAULT_CSV,
    db_path: str | Path = journal.DEFAULT_DB,
    order: int = 1,
    window: int = 240,
    t: int | None = None,
    freq: float = 0.125,
    phase_window: int = 32,
) -> dict:
    """Волновой эксперимент на реальном t, где есть решение."""
    source = Path(archive_path)
    archive = tj.load_archive(source)
    conn = journal.connect(db_path)
    try:
        row = conn.execute(
            "SELECT checksum, rows FROM sources WHERE path = ? ORDER BY id DESC LIMIT 1",
            (str(source),),
        ).fetchone()
    finally:
        conn.close()
    checksum_ok = row is not None and row["checksum"] == archive.checksum
    trajectory = tj.analyze(archive, order, window)
    if t is None:
        t = next(
            (item.t for item in trajectory.decisions if item.track is not None),
            trajectory.frames[-1].t,
        )
    decision = trajectory.decision_at(t)
    lead = trajectory.leadership_at(t)
    total = path_sum_at(trajectory, t)
    phase = compare_phase(trajectory, t, freq, phase_window)
    target = decision.track if decision.track is not None else lead.leaders[0]
    disabled = compare_disable(archive, order, window, (target,), t, full=trajectory)
    return {
        "путь": str(source),
        "существует": source.exists(),
        "checksum": archive.checksum,
        "checksum_совпал": checksum_ok,
        "строк": archive.size,
        "ордер": order,
        "окно": window,
        "t": t,
        "решение": decision_view(decision),
        "лидер": list(lead.leaders),
        "сумма": {
            "плюс": total.positive,
            "минус": total.negative,
            "итого": total.total,
            "ячейки": total.cells,
            "повтор": total.repeated,
        },
        "фаза": phase,
        "отключение": disabled,
        "сверка_пересчёта": recompute_audit(trajectory),
    }
