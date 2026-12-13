from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

TRACK_COUNT = 20
ORDER_COUNT = 4
CONFIRM_STEPS = 3
CORE_SHARE = 0.5
HORIZONS = (1, 2, 3)
ALGORITHM = "trajectory-3"

BEHAVIOR_GROWTH = "усиление"
BEHAVIOR_DECAY = "затухание"
BEHAVIOR_HOLD = "удержание"

DECISION_CANDIDATE = "кандидат"
DECISION_REFUSAL = "отказ"

SCENARIO_EXHAUSTED = "исчерпал"
SCENARIO_SUPPRESSED = "подавлен"
SCENARIO_OVERTAKEN = "обогнали"
SCENARIO_RETURN = "возврат"

STATUS_ACTIVE = "активен"
STATUS_CANCELLED = "отменён"

EVENT_BORN = "рождение"
EVENT_CONFIRMED = "подтверждение"
EVENT_COMPOSITION = "смена состава"
EVENT_CORE = "смена ядра"
EVENT_WEAKENED = "ослабление"
EVENT_DECAY = "распад"
EVENT_SPLIT = "разделение"
EVENT_MERGE = "слияние"


def _check_order(order: int) -> None:
    if not 1 <= int(order) <= ORDER_COUNT:
        raise ValueError(f"Ордер должен быть в диапазоне 1..{ORDER_COUNT}")


def _check_window(window: int, size: int) -> None:
    if int(window) < 1:
        raise ValueError("Окно должно быть положительным")
    if int(window) > size:
        raise ValueError(f"Окно {window} больше архива {size}")


def _check_tracks(off_tracks: Sequence[int]) -> tuple[int, ...]:
    tracks = tuple(sorted({int(track) for track in off_tracks}))
    for track in tracks:
        if not 1 <= track <= TRACK_COUNT:
            raise ValueError(f"Трек должен быть в диапазоне 1..{TRACK_COUNT}")
    return tracks


@dataclass(frozen=True, slots=True)
class Archive:
    path: str
    checksum: str
    rows: tuple[tuple[int, ...], ...]

    @property
    def size(self) -> int:
        return len(self.rows)

    def order_values(self, order: int) -> tuple[int, ...]:
        _check_order(order)
        return tuple(row[order - 1] for row in self.rows)

    def value(self, order: int, t: int) -> int:
        _check_order(order)
        if not 1 <= t <= self.size:
            raise ValueError(f"Шаг {t} вне архива 1..{self.size}")
        return self.rows[t - 1][order - 1]


def _delimiter(line: str) -> str:
    for candidate in ("\t", ";", ","):
        if candidate in line:
            return candidate
    return "\t"


def load_archive(path: str | Path) -> Archive:
    source = Path(path)
    text = source.read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Архив пуст")
    delimiter = _delimiter(lines[0])
    rows: list[tuple[int, ...]] = []
    for line in lines:
        values = tuple(int(part) for part in line.split(delimiter) if part.strip())
        if len(values) != ORDER_COUNT:
            raise ValueError(f"Ожидается {ORDER_COUNT} ордера в строке, получено {len(values)}")
        if any(value < 1 or value > TRACK_COUNT for value in values):
            raise ValueError(f"Значения должны быть в диапазоне 1..{TRACK_COUNT}")
        rows.append(values)
    rows.reverse()
    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Archive(path=str(source), checksum=checksum, rows=tuple(rows))


@dataclass(frozen=True, slots=True)
class Peak:
    depth: int
    parity: int
    height: int
    span: tuple[int, int]
    members: tuple[int, ...]


def compute_peaks(
    field: Sequence[int],
    depths: Sequence[int],
    window: int,
    active: Sequence[int] | None = None,
) -> tuple[Peak, ...]:
    peaks: list[Peak] = []
    size = len(field)
    tracks = range(1, len(depths) + 1) if active is None else active
    depth = 0
    while depth < size:
        value = field[depth]
        if value <= 0:
            depth += 1
            continue
        end = depth
        while end + 1 < size and field[end + 1] == value:
            end += 1
        left = field[depth - 1] if depth > 0 else None
        right = field[end + 1] if end + 1 < size else None
        if (left is None or left < value) and (right is None or right < value):
            members = tuple(track for track in tracks if depths[track - 1] == depth)
            peaks.append(
                Peak(
                    depth=depth,
                    parity=depth % 2,
                    height=value,
                    span=(depth, end),
                    members=members,
                )
            )
        depth = end + 1
    return tuple(peaks)


@dataclass(frozen=True, slots=True)
class Frame:
    t: int
    order: int
    window: int
    start: int
    value: int
    depths: tuple[int, ...]
    wave: tuple[int, ...]
    histogram: tuple[int, ...]
    field: tuple[int, ...]
    peaks: tuple[Peak, ...]
    active: tuple[int, ...]


def iter_frames(
    archive: Archive,
    order: int,
    window: int,
    off_tracks: Sequence[int] = (),
) -> Iterator[Frame]:
    _check_order(order)
    _check_window(window, archive.size)
    off = frozenset(_check_tracks(off_tracks))
    active = tuple(track for track in range(1, TRACK_COUNT + 1) if track not in off)
    values = archive.order_values(order)
    counts = [0] * (TRACK_COUNT + 1)
    for index in range(window):
        counts[values[index]] += 1
    for t in range(window, archive.size + 1):
        if t > window:
            counts[values[t - window - 1]] -= 1
            counts[values[t - 1]] += 1
        depths = tuple(counts[track] for track in range(1, TRACK_COUNT + 1))
        histogram = [0] * (window + 1)
        for track in active:
            histogram[depths[track - 1]] += 1
        field = tuple(
            histogram[depth] - (histogram[depth + 1] if depth + 1 <= window else 0)
            for depth in range(window + 1)
        )
        yield Frame(
            t=t,
            order=order,
            window=window,
            start=t - window + 1,
            value=values[t - 1],
            depths=depths,
            wave=tuple(field[depths[track - 1]] for track in range(1, TRACK_COUNT + 1)),
            histogram=tuple(histogram),
            field=field,
            peaks=compute_peaks(field, depths, window, active),
            active=active,
        )


@dataclass(frozen=True, slots=True)
class Transition:
    t: int
    track: int
    depth_from: int
    depth_to: int
    value_from: int
    value_to: int
    delta: int
    direction: int
    lower_available: bool
    upper_available: bool
    field_part: int
    joint_part: int


@dataclass(frozen=True, slots=True)
class Behavior:
    t: int
    track: int
    kind: str
    direction: int
    turned: bool
    returned: bool


@dataclass(frozen=True, slots=True)
class PeakLink:
    t_from: int
    t_to: int
    depth_from: int
    depth_to: int
    shared: tuple[int, ...]
    moved: bool
    continues: bool
    ambiguous: bool


def peak_links(previous: Frame, frame: Frame) -> tuple[PeakLink, ...]:
    raw: list[tuple[Peak, Peak, tuple[int, ...], bool, bool]] = []
    for source in previous.peaks:
        for target in frame.peaks:
            shared = tuple(sorted(set(source.members) & set(target.members)))
            moved = abs(target.depth - source.depth) <= 1
            continues = bool(shared)
            if continues or moved:
                raw.append((source, target, shared, moved, continues))
    source_counts: dict[tuple[int, tuple[int, bool]], int] = {}
    target_counts: dict[tuple[int, tuple[int, bool]], int] = {}
    for source, target, shared, moved, continues in raw:
        if not continues:
            continue
        key = (len(shared), moved)
        source_counts[(source.depth, key)] = source_counts.get((source.depth, key), 0) + 1
        target_counts[(target.depth, key)] = target_counts.get((target.depth, key), 0) + 1
    links: list[PeakLink] = []
    for source, target, shared, moved, continues in raw:
        key = (len(shared), moved)
        ambiguous = continues and (
            source_counts[(source.depth, key)] > 1 or target_counts[(target.depth, key)] > 1
        )
        links.append(
            PeakLink(
                t_from=previous.t,
                t_to=frame.t,
                depth_from=source.depth,
                depth_to=target.depth,
                shared=shared,
                moved=moved,
                continues=continues,
                ambiguous=ambiguous,
            )
        )
    return tuple(links)


@dataclass(frozen=True, slots=True)
class EpisodeEvent:
    t: int
    kind: str
    members: tuple[int, ...]
    core: tuple[int, ...]
    available_at: int
    depth: int = 0


@dataclass(frozen=True, slots=True)
class Episode:
    line: int
    born: int
    detected: int | None
    closed: int | None
    depth: int
    parity: int
    members: tuple[int, ...]
    core: tuple[int, ...]
    continuity: int
    parents: tuple[int, ...]
    events: tuple[EpisodeEvent, ...]


@dataclass(frozen=True, slots=True)
class Leadership:
    t: int
    leaders: tuple[int, ...]
    wave: int
    tie: bool
    growth: tuple[int, ...]
    core: tuple[int, ...]
    rival_wave: int | None
    gap: int | None


@dataclass(frozen=True, slots=True)
class ScenarioUpdate:
    t: int
    status: str
    note: str
    available_at: int


@dataclass(frozen=True, slots=True)
class Scenario:
    kind: str
    track: int
    since: int
    status: str
    evidence: tuple[str, ...]
    cancel: str
    other: int | None = None
    updates: tuple[ScenarioUpdate, ...] = ()


@dataclass(frozen=True, slots=True)
class Decision:
    t: int
    track: int | None
    kind: str
    reason: str
    horizon: int
    candidates: tuple[int, ...]
    tie: bool
    available_at: int


@dataclass(frozen=True, slots=True)
class Expectation:
    t: int
    horizon: int
    process: str
    event: str


@dataclass(frozen=True, slots=True)
class Outcome:
    t: int
    horizon: int
    available_at: int
    track: int | None
    process_ok: bool | None
    event_ok: bool | None


def _scenario_as_of(scenario: Scenario, t: int) -> Scenario:
    updates = tuple(update for update in scenario.updates if update.available_at <= t)
    status = (
        STATUS_CANCELLED
        if any(update.status == STATUS_CANCELLED for update in updates)
        else STATUS_ACTIVE
    )
    return dataclasses.replace(scenario, status=status, updates=updates)


def _scenario_visible(scenario: Scenario, t: int) -> bool:
    if scenario.since > t:
        return False
    return not any(
        update.status == STATUS_CANCELLED and update.available_at <= t
        for update in scenario.updates
    )


def _episode_as_of(episode: Episode, t: int) -> Episode:
    events = tuple(event for event in episode.events if event.available_at <= t)
    detected = episode.detected if episode.detected is not None and episode.detected <= t else None
    closed = episode.closed if episode.closed is not None and episode.closed <= t else None
    members = events[-1].members if events else episode.members
    core = events[-1].core if events else episode.core
    depth = events[-1].depth if events else episode.depth
    continuity = min(episode.continuity, t - episode.born + 1)
    return dataclasses.replace(
        episode,
        detected=detected,
        closed=closed,
        members=members,
        core=core,
        depth=depth,
        parity=depth % 2,
        continuity=continuity,
        events=events,
    )


def false_starts(episodes: Sequence[Episode]) -> tuple[Episode, ...]:
    return tuple(
        episode
        for episode in episodes
        if episode.detected is None and episode.closed is not None
    )


@dataclass(frozen=True, slots=True)
class Trajectory:
    order: int
    window: int
    off_tracks: tuple[int, ...]
    frames: tuple[Frame, ...]
    transitions: tuple[Transition, ...]
    behaviors: tuple[Behavior, ...]
    links: tuple[PeakLink, ...]
    episodes: tuple[Episode, ...]
    leadership: tuple[Leadership, ...]
    scenarios: tuple[Scenario, ...]
    decisions: tuple[Decision, ...]

    def frame_at(self, t: int) -> Frame:
        for frame in self.frames:
            if frame.t == t:
                return frame
        raise KeyError(f"Нет кадра t={t}")

    def leadership_at(self, t: int) -> Leadership:
        for item in self.leadership:
            if item.t == t:
                return item
        raise KeyError(f"Нет лидерства t={t}")

    def decision_at(self, t: int) -> Decision:
        for item in self.decisions:
            if item.t == t:
                return item
        raise KeyError(f"Нет решения t={t}")

    def expectations(self) -> tuple[Expectation, ...]:
        items: list[Expectation] = []
        for decision in self.decisions:
            if decision.track is None:
                continue
            for horizon in HORIZONS:
                items.append(
                    Expectation(
                        t=decision.t,
                        horizon=horizon,
                        process="лидер удерживает первое место",
                        event=f"событие t+{horizon} = трек {decision.track}",
                    )
                )
        return tuple(items)


@dataclass(slots=True)
class _Line:
    line: int
    born: int
    detected: int | None
    closed: int | None
    depth: int
    parity: int
    height: int
    members: tuple[int, ...]
    continuity: int
    presence: dict[int, int]
    parents: tuple[int, ...]
    events: list[EpisodeEvent] = dataclasses.field(default_factory=list)

    def core(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                track
                for track, count in self.presence.items()
                if track in self.members
                and self.continuity
                and count / self.continuity >= CORE_SHARE
            )
        )

    def freeze(self) -> Episode:
        return Episode(
            line=self.line,
            born=self.born,
            detected=self.detected,
            closed=self.closed,
            depth=self.depth,
            parity=self.parity,
            members=self.members,
            core=self.core(),
            continuity=self.continuity,
            parents=self.parents,
            events=tuple(self.events),
        )


def _new_line(index: int, t: int, peak: Peak, parents: tuple[int, ...] = ()) -> _Line:
    presence = {track: 1 for track in peak.members}
    builder = _Line(
        line=index,
        born=t,
        detected=None,
        closed=None,
        depth=peak.depth,
        parity=peak.parity,
        height=peak.height,
        members=peak.members,
        continuity=1,
        presence=presence,
        parents=parents,
    )
    builder.events.append(
        EpisodeEvent(t, EVENT_BORN, peak.members, builder.core(), t, peak.depth)
    )
    return builder


def _update_line(builder: _Line, t: int, peak: Peak) -> None:
    previous_members = builder.members
    previous_core = builder.core()
    previous_depth = builder.depth
    previous_height = builder.height
    builder.continuity += 1
    for track in peak.members:
        builder.presence[track] = builder.presence.get(track, 0) + 1
    builder.depth = peak.depth
    builder.parity = peak.parity
    builder.height = peak.height
    builder.members = peak.members
    if builder.detected is None and builder.continuity >= CONFIRM_STEPS:
        builder.detected = t
        builder.events.append(
            EpisodeEvent(t, EVENT_CONFIRMED, peak.members, builder.core(), t, peak.depth)
        )
    if peak.members != previous_members:
        builder.events.append(
            EpisodeEvent(t, EVENT_COMPOSITION, peak.members, builder.core(), t, peak.depth)
        )
    elif builder.core() != previous_core or peak.depth != previous_depth:
        builder.events.append(
            EpisodeEvent(t, EVENT_CORE, peak.members, builder.core(), t, peak.depth)
        )
    if peak.height < previous_height:
        builder.events.append(
            EpisodeEvent(t, EVENT_WEAKENED, peak.members, builder.core(), t, peak.depth)
        )


def _close_line(builder: _Line, t: int, kind: str) -> None:
    if builder.closed is not None:
        return
    builder.closed = t
    builder.events.append(
        EpisodeEvent(t, kind, builder.members, builder.core(), t, builder.depth)
    )


@dataclass(slots=True)
class _Scenario:
    kind: str
    track: int
    since: int
    status: str
    evidence: tuple[str, ...]
    cancel: str
    other: int | None = None
    updates: list[ScenarioUpdate] = dataclasses.field(default_factory=list)

    def freeze(self) -> Scenario:
        return Scenario(
            kind=self.kind,
            track=self.track,
            since=self.since,
            status=self.status,
            evidence=self.evidence,
            cancel=self.cancel,
            other=self.other,
            updates=tuple(self.updates),
        )


def _open_scenario(
    builders: dict[tuple[str, int, int], _Scenario],
    kind: str,
    track: int,
    t: int,
    evidence: tuple[str, ...],
    cancel: str,
    other: int | None = None,
) -> None:
    key = (kind, track, t)
    if key in builders:
        return
    builders[key] = _Scenario(
        kind=kind,
        track=track,
        since=t,
        status=STATUS_ACTIVE,
        evidence=evidence,
        cancel=cancel,
        other=other,
    )


def _scenario_cancelled(
    builder: _Scenario,
    lead: Leadership,
    previous_lead: Leadership | None,
    frame: Frame,
    previous: Frame | None,
) -> str | None:
    track = builder.track
    growth = frame.wave[track - 1] - (previous.wave[track - 1] if previous is not None else 0)
    if builder.kind == SCENARIO_EXHAUSTED:
        return "волна выросла" if growth > 0 else None
    if builder.kind == SCENARIO_SUPPRESSED:
        rival = lead.rival_wave
        rival_prev = previous_lead.rival_wave if previous_lead is not None else None
        if rival is not None and rival_prev is not None and rival < rival_prev and growth <= 0:
            return "встречная группа ушла без восстановления"
        return None
    if builder.kind == SCENARIO_OVERTAKEN:
        if builder.other is None:
            return "трек вернулся в первые" if track in lead.leaders else None
        return "новый первый потерял отрыв" if builder.other not in lead.leaders else None
    if builder.kind == SCENARIO_RETURN:
        return "волна упала" if growth < 0 else None
    return None


def _update_scenarios(
    builders: dict[tuple[str, int, int], _Scenario],
    frame: Frame,
    previous: Frame | None,
    lead: Leadership,
    previous_lead: Leadership | None,
    core_now: tuple[int, ...],
    leader_log: list[tuple[int, tuple[int, ...]]],
    runs: dict[int, int],
) -> None:
    current = set(lead.leaders)
    before = set(leader_log[-2][1]) if len(leader_log) >= 2 else set()
    wave_now = frame.wave
    wave_prev = previous.wave if previous is not None else frame.wave
    if previous is not None and current != before:
        for track in sorted(before - current):
            if runs.get(track, 0) < CONFIRM_STEPS:
                continue
            growth = wave_now[track - 1] - wave_prev[track - 1]
            if growth < 0:
                _open_scenario(
                    builders,
                    SCENARIO_EXHAUSTED,
                    track,
                    frame.t,
                    (
                        f"t={frame.t} волна {track} падает: "
                        f"{wave_prev[track - 1]}→{wave_now[track - 1]}",
                        f"t={frame.t} ядро {track}: "
                        f"{'удержано' if track in core_now else 'расходится'}",
                    ),
                    "рост волны трека при том же окружении",
                )
            else:
                other = lead.leaders[0] if len(lead.leaders) == 1 else None
                _open_scenario(
                    builders,
                    SCENARIO_OVERTAKEN,
                    track,
                    frame.t,
                    (
                        f"t={frame.t} волна {track} держится: "
                        f"{wave_prev[track - 1]}→{wave_now[track - 1]}",
                        f"t={frame.t} первые {list(lead.leaders)} с волной {lead.wave}",
                    ),
                    "новый первый теряет отрыв",
                    other,
                )
        for track in sorted(current - before):
            growth = wave_now[track - 1] - wave_prev[track - 1]
            earlier = [t for t, leaders in leader_log[:-1] if track in leaders]
            if earlier and growth > 0 and track in core_now:
                _open_scenario(
                    builders,
                    SCENARIO_RETURN,
                    track,
                    frame.t,
                    (
                        f"t={earlier[-1]} {track} был первым",
                        f"t={frame.t} {track} снова первый, волна "
                        f"{wave_prev[track - 1]}→{wave_now[track - 1]}",
                    ),
                    "падение волны трека",
                )
    if previous is not None and len(lead.leaders) == 1 and current == before:
        track = lead.leaders[0]
        growth = wave_now[track - 1] - wave_prev[track - 1]
        if growth < 0:
            if track in core_now:
                _open_scenario(
                    builders,
                    SCENARIO_SUPPRESSED,
                    track,
                    frame.t,
                    (
                        f"t={frame.t} волна {track} падает: "
                        f"{wave_prev[track - 1]}→{wave_now[track - 1]}",
                        f"t={frame.t} ядро {track} удержано",
                    ),
                    "уход встречной группы без восстановления лидера",
                )
            else:
                _open_scenario(
                    builders,
                    SCENARIO_EXHAUSTED,
                    track,
                    frame.t,
                    (
                        f"t={frame.t} волна {track} падает: "
                        f"{wave_prev[track - 1]}→{wave_now[track - 1]}",
                        f"t={frame.t} ядро {track} расходится",
                    ),
                    "рост волны трека при том же окружении",
                )
    for builder in builders.values():
        if builder.status != STATUS_ACTIVE:
            continue
        note = _scenario_cancelled(builder, lead, previous_lead, frame, previous)
        if note is not None:
            builder.status = STATUS_CANCELLED
            builder.updates.append(
                ScenarioUpdate(frame.t, STATUS_CANCELLED, note, frame.t + 1)
            )


def _leadership(frame: Frame, previous: Frame | None, core_now: tuple[int, ...]) -> Leadership:
    values = {track: frame.wave[track - 1] for track in frame.active}
    best = max(values.values())
    leaders = tuple(track for track in frame.active if values[track] == best)
    growth = tuple(
        best - (previous.wave[track - 1] if previous is not None else best)
        for track in leaders
    )
    rival = max((value for value in values.values() if value < best), default=None)
    return Leadership(
        t=frame.t,
        leaders=leaders,
        wave=best,
        tie=len(leaders) > 1,
        growth=growth,
        core=tuple(track for track in leaders if track in core_now),
        rival_wave=rival,
        gap=None if rival is None else best - rival,
    )


def _decision(frame: Frame, lead: Leadership, core_now: tuple[int, ...]) -> Decision:
    horizon = max(HORIZONS)
    if lead.tie:
        growing = [
            track
            for track, growth in zip(lead.leaders, lead.growth, strict=True)
            if growth > 0 and track in core_now
        ]
        if len(growing) == 1:
            chosen = growing[0]
            own = lead.growth[lead.leaders.index(chosen)]
            others = [
                growth
                for track, growth in zip(lead.leaders, lead.growth, strict=True)
                if track != chosen
            ]
            if all(growth < own for growth in others):
                return Decision(
                    t=frame.t,
                    track=chosen,
                    kind=DECISION_CANDIDATE,
                    reason="рост ядра при равенстве",
                    horizon=horizon,
                    candidates=tuple(growing),
                    tie=True,
                    available_at=frame.t,
                )
        return Decision(
            t=frame.t,
            track=None,
            kind=DECISION_REFUSAL,
            reason="равенство первых мест",
            horizon=horizon,
            candidates=lead.leaders,
            tie=True,
            available_at=frame.t,
        )
    candidates = tuple(
        track
        for track, growth in zip(lead.leaders, lead.growth, strict=True)
        if growth > 0 and track in core_now
    )
    if not candidates:
        reason = "нет роста" if all(growth <= 0 for growth in lead.growth) else "нет ядра"
        return Decision(
            t=frame.t,
            track=None,
            kind=DECISION_REFUSAL,
            reason=reason,
            horizon=horizon,
            candidates=lead.leaders,
            tie=False,
            available_at=frame.t,
        )
    return Decision(
        t=frame.t,
        track=candidates[0],
        kind=DECISION_CANDIDATE,
        reason="рост и ядро",
        horizon=horizon,
        candidates=candidates,
        tie=False,
        available_at=frame.t,
    )


def _transition(previous: Frame, frame: Frame, track: int) -> Transition:
    depth_from = previous.depths[track - 1]
    depth_to = frame.depths[track - 1]
    value_from = previous.wave[track - 1]
    value_to = frame.wave[track - 1]
    return Transition(
        t=frame.t,
        track=track,
        depth_from=depth_from,
        depth_to=depth_to,
        value_from=value_from,
        value_to=value_to,
        delta=value_to - value_from,
        direction=(value_to > value_from) - (value_to < value_from),
        lower_available=depth_to > 0,
        upper_available=depth_to < frame.window,
        field_part=frame.field[depth_from] - previous.field[depth_from],
        joint_part=frame.field[depth_to] - frame.field[depth_from],
    )


def _behavior(
    transition: Transition,
    history: Sequence[int],
    previous_direction: int,
) -> Behavior:
    if transition.delta > 0:
        kind = BEHAVIOR_GROWTH
    elif transition.delta < 0:
        kind = BEHAVIOR_DECAY
    else:
        kind = BEHAVIOR_HOLD
    turned = (
        previous_direction != 0
        and transition.direction != 0
        and transition.direction != previous_direction
    )
    returned = transition.depth_to != transition.depth_from and transition.value_to in history
    return Behavior(
        t=transition.t,
        track=transition.track,
        kind=kind,
        direction=transition.direction,
        turned=turned,
        returned=returned,
    )


def _advance_lines(
    builders: list[_Line],
    line_of: dict[tuple[int, int], int],
    previous: Frame,
    frame: Frame,
    links: Sequence[PeakLink],
) -> dict[int, int]:
    continuing = [link for link in links if link.continues]
    by_source: dict[int, list[PeakLink]] = {}
    by_target: dict[int, list[PeakLink]] = {}
    for link in continuing:
        by_source.setdefault(link.depth_from, []).append(link)
        by_target.setdefault(link.depth_to, []).append(link)
    for peak in previous.peaks:
        outs = by_source.get(peak.depth, [])
        builder = builders[line_of[(previous.t, peak.depth)]]
        if not outs:
            _close_line(builder, frame.t, EVENT_DECAY)
        elif len(outs) > 1:
            _close_line(builder, frame.t, EVENT_SPLIT)
    for peak in frame.peaks:
        ins = by_target.get(peak.depth, [])
        if len(ins) == 1 and len(by_source[ins[0].depth_from]) == 1:
            builder = builders[line_of[(previous.t, ins[0].depth_from)]]
            _update_line(builder, frame.t, peak)
        else:
            parents = []
            for link in ins:
                parent = builders[line_of[(previous.t, link.depth_from)]]
                kind = EVENT_SPLIT if len(by_source[link.depth_from]) > 1 else EVENT_MERGE
                _close_line(parent, frame.t, kind)
                parents.append(parent.line)
            builder = _new_line(len(builders), frame.t, peak, tuple(sorted(parents)))
            builders.append(builder)
        line_of[(frame.t, peak.depth)] = builder.line
    return {peak.depth: line_of[(frame.t, peak.depth)] for peak in frame.peaks}


def analyze(
    archive: Archive,
    order: int,
    window: int,
    off_tracks: Sequence[int] = (),
    first: int | None = None,
    last: int | None = None,
) -> Trajectory:
    _check_order(order)
    _check_window(window, archive.size)
    off = _check_tracks(off_tracks)
    frames: list[Frame] = []
    transitions: list[Transition] = []
    behaviors: list[Behavior] = []
    links: list[PeakLink] = []
    leadership: list[Leadership] = []
    decisions: list[Decision] = []
    builders: list[_Line] = []
    line_of: dict[tuple[int, int], int] = {}
    active: dict[int, int] = {}
    history: dict[int, list[int]] = {track: [] for track in range(1, TRACK_COUNT + 1)}
    direction: dict[int, int] = {track: 0 for track in range(1, TRACK_COUNT + 1)}
    leader_log: list[tuple[int, tuple[int, ...]]] = []
    runs: dict[int, int] = {}
    scenario_builders: dict[tuple[str, int, int], _Scenario] = {}
    previous: Frame | None = None
    for frame in iter_frames(archive, order, window, off):
        if previous is not None:
            frame_links = peak_links(previous, frame)
            links.extend(frame_links)
            active = _advance_lines(builders, line_of, previous, frame, frame_links)
            for track in frame.active:
                transition = _transition(previous, frame, track)
                transitions.append(transition)
                behavior = _behavior(transition, history[track], direction[track])
                behaviors.append(behavior)
                direction[track] = behavior.direction
                history[track].append(frame.wave[track - 1])
        else:
            for peak in frame.peaks:
                builder = _new_line(len(builders), frame.t, peak)
                builders.append(builder)
                line_of[(frame.t, peak.depth)] = builder.line
            active = {peak.depth: line_of[(frame.t, peak.depth)] for peak in frame.peaks}
            for track in frame.active:
                history[track].append(frame.wave[track - 1])
        core_now = tuple(
            sorted(
                {
                    track
                    for line in active.values()
                    for track in builders[line].core()
                    if builders[line].detected is not None
                }
            )
        )
        lead = _leadership(frame, previous, core_now)
        previous_lead = leadership[-1] if leadership else None
        leadership.append(lead)
        leader_log.append((frame.t, lead.leaders))
        _update_scenarios(
            scenario_builders, frame, previous, lead, previous_lead, core_now, leader_log, runs
        )
        for track in frame.active:
            if track in lead.leaders:
                runs[track] = runs.get(track, 0) + 1
            else:
                runs.pop(track, None)
        decisions.append(_decision(frame, lead, core_now))
        frames.append(frame)
        previous = frame
    episodes = tuple(builder.freeze() for builder in builders)
    scenarios = tuple(builder.freeze() for builder in scenario_builders.values())
    if first is not None or last is not None:
        lo = 1 if first is None else max(1, int(first))
        hi = archive.size if last is None else min(archive.size, int(last))
        frames = [frame for frame in frames if lo <= frame.t <= hi]
        transitions = [item for item in transitions if lo <= item.t <= hi]
        behaviors = [item for item in behaviors if lo <= item.t <= hi]
        links = [item for item in links if lo <= item.t_from and item.t_to <= hi]
        leadership = [item for item in leadership if lo <= item.t <= hi]
        decisions = [item for item in decisions if lo <= item.t <= hi]
        episodes = tuple(
            _episode_as_of(episode, hi)
            for episode in episodes
            if episode.born <= hi and (episode.closed is None or episode.closed >= lo)
        )
        scenarios = tuple(
            _scenario_as_of(scenario, hi)
            for scenario in scenarios
            if _scenario_visible(scenario, lo)
        )
    return Trajectory(
        order=order,
        window=window,
        off_tracks=off,
        frames=tuple(frames),
        transitions=tuple(transitions),
        behaviors=tuple(behaviors),
        links=tuple(links),
        episodes=episodes,
        leadership=tuple(leadership),
        scenarios=scenarios,
        decisions=tuple(decisions),
    )


def observe(
    trajectory: Trajectory,
    decisions: Sequence[Decision] | None = None,
) -> tuple[Outcome, ...]:
    frames = {frame.t: frame for frame in trajectory.frames}
    leadership = {item.t: item for item in trajectory.leadership}
    outcomes: list[Outcome] = []
    for decision in decisions if decisions is not None else trajectory.decisions:
        if decision.track is None:
            continue
        for horizon in HORIZONS:
            t = decision.t + horizon
            frame = frames.get(t)
            if frame is None or t not in leadership:
                continue
            outcomes.append(
                Outcome(
                    t=t,
                    horizon=horizon,
                    available_at=t,
                    track=decision.track,
                    process_ok=decision.track in leadership[t].leaders,
                    event_ok=frame.value == decision.track,
                )
            )
    return tuple(outcomes)


def state_at(trajectory: Trajectory, t: int) -> dict:
    frame = trajectory.frame_at(t)
    lead = trajectory.leadership_at(t)
    decision = trajectory.decision_at(t)
    episodes = [
        _episode_as_of(episode, t)
        for episode in trajectory.episodes
        if episode.born <= t and (episode.closed is None or episode.closed >= t)
    ]
    scenarios = [
        _scenario_as_of(scenario, t)
        for scenario in trajectory.scenarios
        if _scenario_visible(scenario, t)
    ]
    return {
        "t": t,
        "ордер": trajectory.order,
        "окно": trajectory.window,
        "начало": frame.start,
        "событие": frame.value,
        "глубины": {
            str(track): frame.depths[track - 1] for track in range(1, TRACK_COUNT + 1)
        },
        "волна": {str(track): frame.wave[track - 1] for track in range(1, TRACK_COUNT + 1)},
        "поле": {str(depth): frame.field[depth] for depth in range(len(frame.field))},
        "пики": [
            {
                "глубина": peak.depth,
                "чётность": peak.parity,
                "высота": peak.height,
                "плато": list(peak.span),
                "участники": list(peak.members),
            }
            for peak in frame.peaks
        ],
        "лидер": {
            "треки": list(lead.leaders),
            "волна": lead.wave,
            "равенство": lead.tie,
            "рост": list(lead.growth),
            "ядро": list(lead.core),
            "соперник": lead.rival_wave,
            "отрыв": lead.gap,
        },
        "эпизоды": [
            {
                "линия": episode.line,
                "рождение": episode.born,
                "обнаружение": episode.detected,
                "закрытие": episode.closed,
                "глубина": episode.depth,
                "ядро": list(episode.core),
                "непрерывность": episode.continuity,
                "ложный_старт": episode.detected is None and episode.closed is not None,
            }
            for episode in episodes
        ],
        "сценарии": [
            {
                "вид": scenario.kind,
                "трек": scenario.track,
                "с": scenario.since,
                "статус": scenario.status,
                "доказательства": list(scenario.evidence),
                "отмена": scenario.cancel,
                "другой": scenario.other,
            }
            for scenario in scenarios
        ],
        "решение": {
            "вид": decision.kind,
            "трек": decision.track,
            "основание": decision.reason,
            "горизонт": decision.horizon,
            "кандидаты": list(decision.candidates),
            "равенство": decision.tie,
        },
    }
