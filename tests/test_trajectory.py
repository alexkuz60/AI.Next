from __future__ import annotations

import json
import sqlite3

import pytest

import config
import journal
import trajectory as tj

OFF_TAIL = tuple(range(5, tj.TRACK_COUNT + 1))


def _archive(rows: list[tuple[int, ...]]) -> tj.Archive:
    return tj.Archive(path="manual", checksum="manual", rows=tuple(rows))


def _rows(values: list[int]) -> list[tuple[int, ...]]:
    return [(value, 1, 1, 1) for value in values]


def _frame(t: int, depths: list[int], window: int = 4) -> tj.Frame:
    histogram = [0] * (window + 1)
    for depth in depths:
        histogram[depth] += 1
    field = tuple(
        histogram[depth] - (histogram[depth + 1] if depth + 1 <= window else 0)
        for depth in range(window + 1)
    )
    return tj.Frame(
        t=t,
        order=1,
        window=window,
        start=t - window + 1,
        value=1,
        depths=tuple(depths),
        wave=tuple(field[depths[track - 1]] for track in range(1, tj.TRACK_COUNT + 1)),
        histogram=tuple(histogram),
        field=field,
        peaks=tj.compute_peaks(field, tuple(depths), window),
        active=tuple(range(1, tj.TRACK_COUNT + 1)),
    )


def _start(frame: tj.Frame) -> tuple[list, dict[tuple[int, int], int]]:
    builders: list = []
    line_of: dict[tuple[int, int], int] = {}
    for peak in frame.peaks:
        builder = tj._new_line(len(builders), frame.t, peak)
        builders.append(builder)
        line_of[(frame.t, peak.depth)] = builder.line
    return builders, line_of


def _advance(previous: tj.Frame, current: tj.Frame) -> list[tj.Episode]:
    builders, line_of = _start(previous)
    tj._advance_lines(
        builders, line_of, previous, current, tj.peak_links(previous, current)
    )
    return [builder.freeze() for builder in builders]


def _lead(
    leaders: tuple[int, ...],
    growth: tuple[int, ...],
    core: tuple[int, ...],
    tie: bool,
) -> tj.Leadership:
    return tj.Leadership(
        t=10,
        leaders=leaders,
        wave=5,
        tie=tie,
        growth=growth,
        core=core,
        rival_wave=4,
        gap=1,
    )


def test_depths_count_repeats_inside_window() -> None:
    archive = _archive(_rows([1, 1, 2, 1]))

    frames = list(tj.iter_frames(archive, 1, 3))

    assert [frame.t for frame in frames] == [3, 4]
    assert frames[0].depths[0] == 2
    assert frames[0].depths[1] == 1
    assert frames[1].depths[0] == 2
    assert frames[1].depths[1] == 1


def test_field_is_histogram_difference() -> None:
    archive = _archive(_rows([1, 2, 3, 4]))

    frame = next(tj.iter_frames(archive, 1, 4))

    assert sum(frame.histogram) == tj.TRACK_COUNT
    assert len(frame.field) == 5
    for depth in range(4):
        assert frame.field[depth] == frame.histogram[depth] - frame.histogram[depth + 1]
    assert frame.field[4] == frame.histogram[4]


def test_wave_is_field_at_track_depth() -> None:
    archive = _archive(_rows([1, 2, 3, 4]))

    frame = next(tj.iter_frames(archive, 1, 4))

    for track in range(1, tj.TRACK_COUNT + 1):
        assert frame.wave[track - 1] == frame.field[frame.depths[track - 1]]


def test_off_tracks_leave_histogram() -> None:
    archive = _archive(_rows([1, 2, 3, 4]))

    frame = next(tj.iter_frames(archive, 1, 4, off_tracks=(1,)))

    assert sum(frame.histogram) == tj.TRACK_COUNT - 1
    assert frame.depths[0] == 1
    assert frame.histogram[1] == 3
    assert 1 not in frame.active
    assert all(1 not in peak.members for peak in frame.peaks)


def test_joint_decomposition_is_exact() -> None:
    archive = _archive(_rows([1, 2, 1, 3, 1, 2]))

    result = tj.analyze(archive, 1, 3)

    assert result.transitions
    for transition in result.transitions:
        assert transition.field_part + transition.joint_part == transition.delta
        assert transition.value_to - transition.value_from == transition.delta


def test_plateau_peak_keeps_lowest_depth_and_parity() -> None:
    peaks = tj.compute_peaks((0, 3, 3, 1, 0), (0,) * tj.TRACK_COUNT, 4)

    assert len(peaks) == 1
    assert peaks[0].depth == 1
    assert peaks[0].span == (1, 2)
    assert peaks[0].parity == 1
    assert peaks[0].height == 3


def test_edge_value_is_not_a_plateau() -> None:
    peaks = tj.compute_peaks((2, 2, 1), (0,) * tj.TRACK_COUNT, 2)

    assert len(peaks) == 1
    assert peaks[0].depth == 0
    assert peaks[0].span == (0, 1)


def test_leadership_reads_glued_wave_not_depth() -> None:
    frame = _frame(10, [4, 1] + [0] * 18, window=4)

    lead = tj._leadership(frame, None, ())

    assert frame.depths[0] == max(frame.depths)
    assert lead.leaders == tuple(range(3, tj.TRACK_COUNT + 1))
    assert 1 not in lead.leaders
    assert lead.wave == frame.field[0]
    assert lead.tie is True


def test_off_tracks_leave_leaders_and_steps() -> None:
    archive = _archive(_rows([1, 2, 1, 2, 1, 2]))

    result = tj.analyze(archive, 1, 2, off_tracks=(2,))

    assert all(item.track != 2 for item in result.transitions)
    assert all(item.track != 2 for item in result.behaviors)
    assert all(2 not in item.leaders for item in result.leadership)
    assert all(2 not in peak.members for frame in result.frames for peak in frame.peaks)


def test_full_tie_refuses_decision() -> None:
    archive = _archive(_rows([1, 2, 1]))

    result = tj.analyze(archive, 1, 2)

    last = result.leadership[-1]
    assert last.tie is True
    assert len(last.leaders) > 1
    assert result.decisions[-1].kind == tj.DECISION_REFUSAL
    assert result.decisions[-1].reason == "равенство первых мест"
    assert result.decisions[-1].track is None


def test_tie_break_uses_growth_not_index() -> None:
    frame = _frame(10, [0] * tj.TRACK_COUNT)
    lead = _lead((5, 9), (1, 3), (9,), True)

    decision = tj._decision(frame, lead, (9,))

    assert decision.kind == tj.DECISION_CANDIDATE
    assert decision.track == 9
    assert decision.reason == "рост ядра при равенстве"


def test_tie_break_refuses_equal_growth() -> None:
    frame = _frame(10, [0] * tj.TRACK_COUNT)
    lead = _lead((5, 9), (3, 3), (9,), True)

    decision = tj._decision(frame, lead, (9,))

    assert decision.kind == tj.DECISION_REFUSAL
    assert decision.reason == "равенство первых мест"


def test_tie_break_refuses_two_core_members() -> None:
    frame = _frame(10, [0] * tj.TRACK_COUNT)
    lead = _lead((5, 9), (3, 1), (5, 9), True)

    decision = tj._decision(frame, lead, (5, 9))

    assert decision.kind == tj.DECISION_REFUSAL
    assert decision.track is None


def test_split_closes_ancestor_and_keeps_full_parents() -> None:
    previous = _frame(10, [2, 2] + [0] * 18, window=4)
    current = _frame(11, [1, 3] + [1] * 8 + [0] * 10, window=4)

    episodes = _advance(previous, current)

    assert episodes[1].closed == 11
    assert episodes[1].events[-1].kind == tj.EVENT_SPLIT
    assert episodes[0].closed == 11
    assert episodes[0].events[-1].kind == tj.EVENT_MERGE
    assert episodes[2].born == 11
    assert episodes[2].parents == (0, 1)
    assert episodes[3].born == 11
    assert episodes[3].parents == (1,)


def test_full_replacement_by_movement_does_not_continue() -> None:
    previous = _frame(10, [2, 2, 1, 1] + [0] * 16, window=4)
    current = _frame(11, [1, 1, 3, 3] + [0] * 16, window=4)

    links = tj.peak_links(previous, current)
    moved = [link for link in links if link.depth_from == 2 and link.depth_to == 3]
    episodes = _advance(previous, current)

    assert moved and moved[0].moved is True
    assert moved[0].continues is False
    assert episodes[1].closed == 11
    assert episodes[1].events[-1].kind == tj.EVENT_DECAY
    assert episodes[2].born == 11
    assert episodes[2].parents == ()


def test_false_start_is_closed_before_confirmation() -> None:
    previous = _frame(10, [2, 2, 1, 1] + [0] * 16, window=4)
    current = _frame(11, [1, 1, 3, 3] + [0] * 16, window=4)

    episodes = _advance(previous, current)
    starts = tj.false_starts(episodes)

    assert [episode.line for episode in starts] == [1]
    assert starts[0].detected is None
    assert starts[0].closed == 11


def test_core_needs_share_and_confirmation() -> None:
    line = tj._Line(
        line=0,
        born=1,
        detected=None,
        closed=None,
        depth=1,
        parity=1,
        height=1,
        members=(1, 2),
        continuity=3,
        presence={1: 1, 2: 3},
        parents=(),
    )

    assert line.core() == (2,)


def test_confirmation_appears_after_three_steps() -> None:
    archive = _archive(_rows([1, 1, 1, 1, 1]))

    result = tj.analyze(archive, 1, 2, off_tracks=OFF_TAIL)
    episode = next(item for item in result.episodes if item.depth == 2)
    early = tj.state_at(result, 3)
    early_episode = next(item for item in early["эпизоды"] if item["глубина"] == 2)

    assert episode.detected == 4
    assert episode.core == (1,)
    assert episode.continuity == 4
    assert early_episode["обнаружение"] is None


def test_equal_links_are_marked_ambiguous() -> None:
    previous = _frame(10, [3, 3] + [0] * 18)
    current = _frame(11, [2, 4, 2] + [0] * 17)

    links = tj.peak_links(previous, current)

    source = [link for link in links if link.depth_from == 3]
    assert len(source) == 2
    assert all(link.ambiguous for link in source)
    assert sorted(link.depth_to for link in source) == [2, 4]


def test_state_at_hides_future_cancellation() -> None:
    archive = tj.load_archive(config.DEFAULT_CSV)

    result = tj.analyze(archive, 1, 60)
    scenario = next(item for item in result.scenarios if item.updates)
    t = scenario.updates[0].t

    at_t = tj.state_at(result, t)
    at_next = tj.state_at(result, t + 1)

    assert scenario.updates[0].available_at == t + 1
    assert any(
        item["вид"] == scenario.kind
        and item["трек"] == scenario.track
        and item["статус"] == tj.STATUS_ACTIVE
        for item in at_t["сценарии"]
    )
    assert not any(
        item["вид"] == scenario.kind and item["трек"] == scenario.track
        for item in at_next["сценарии"]
    )


def test_slice_last_hides_future_closure() -> None:
    archive = tj.load_archive(config.DEFAULT_CSV)

    full = tj.analyze(archive, 1, 60)
    batch = tj.analyze(archive, 1, 60, first=200, last=260)

    late = [
        episode
        for episode in full.episodes
        if episode.born <= 260 and episode.closed is not None and episode.closed > 260
    ]
    assert late
    sliced = {episode.line: episode for episode in batch.episodes}
    for episode in late:
        assert sliced[episode.line].closed is None
        assert all(event.available_at <= 260 for event in sliced[episode.line].events)


def test_prefix_invariance() -> None:
    archive = tj.load_archive(config.DEFAULT_CSV)
    prefix = tj.Archive(archive.path, archive.checksum, archive.rows[:300])

    full = tj.analyze(archive, 1, 60)
    short = tj.analyze(prefix, 1, 60)

    assert [frame for frame in full.frames if frame.t <= 300] == list(short.frames)
    assert [item for item in full.decisions if item.t <= 300] == list(short.decisions)
    assert [item for item in full.leadership if item.t <= 300] == list(short.leadership)
    assert [
        tj._episode_as_of(episode, 300)
        for episode in full.episodes
        if episode.born <= 300
    ] == [tj._episode_as_of(episode, 300) for episode in short.episodes]
    assert [
        tj._scenario_as_of(scenario, 300)
        for scenario in full.scenarios
        if scenario.since <= 300
    ] == [tj._scenario_as_of(scenario, 300) for scenario in short.scenarios]


def test_batch_matches_full_slice() -> None:
    archive = tj.load_archive(config.DEFAULT_CSV)

    full = tj.analyze(archive, 2, 60)
    batch = tj.analyze(archive, 2, 60, first=200, last=260)

    assert [frame for frame in full.frames if 200 <= frame.t <= 260] == list(batch.frames)
    assert [item for item in full.decisions if 200 <= item.t <= 260] == list(batch.decisions)
    assert [item for item in full.leadership if 200 <= item.t <= 260] == list(batch.leadership)
    assert [
        tj._episode_as_of(episode, 260)
        for episode in full.episodes
        if episode.born <= 260 and (episode.closed is None or episode.closed >= 200)
    ] == list(batch.episodes)
    assert [
        tj._scenario_as_of(scenario, 260)
        for scenario in full.scenarios
        if tj._scenario_visible(scenario, 200)
    ] == list(batch.scenarios)


def test_last_frame_needs_no_future() -> None:
    archive = tj.load_archive(config.DEFAULT_CSV)

    result = tj.analyze(archive, 1, 240)

    assert result.frames[-1].t == archive.size
    assert result.decisions[-1].t == archive.size
    assert result.leadership[-1].t == archive.size
    for outcome in tj.observe(result):
        assert outcome.t <= archive.size
        assert outcome.available_at == outcome.t


def test_observer_opens_outcome_only_after_horizon() -> None:
    archive = _archive(_rows([1, 1, 1, 2, 2, 2]))

    result = tj.analyze(archive, 1, 2, off_tracks=OFF_TAIL)
    decision = tj.Decision(
        t=3,
        track=1,
        kind=tj.DECISION_CANDIDATE,
        reason="рост и ядро",
        horizon=3,
        candidates=(1,),
        tie=False,
        available_at=3,
    )
    outcomes = tj.observe(result, [decision])

    assert [outcome.t for outcome in outcomes] == [4, 5, 6]
    assert [outcome.horizon for outcome in outcomes] == [1, 2, 3]
    for outcome in outcomes:
        assert outcome.track == 1
        assert outcome.t == decision.t + outcome.horizon
        assert outcome.available_at == outcome.t
    last = result.decisions[-1]
    assert not [item for item in outcomes if item.t - item.horizon == last.t]


def test_journal_build_is_idempotent(tmp_path) -> None:
    archive = tj.load_archive(config.DEFAULT_CSV)
    short = tj.Archive(archive.path, archive.checksum, archive.rows[:400])
    db = tmp_path / "trajectory.db"
    conn = journal.connect(db)
    journal.ensure_schema(conn)

    first = journal.build_run(conn, short, 1, 60)
    second = journal.build_run(conn, short, 1, 60)

    assert first == second
    frames = conn.execute(
        "SELECT COUNT(*) FROM frames WHERE run_id = ?", (first,)
    ).fetchone()[0]
    assert frames == short.size - 60 + 1
    steps = conn.execute(
        "SELECT COUNT(*) FROM track_steps AS s JOIN frames AS f ON f.id = s.frame_id "
        "WHERE f.run_id = ?",
        (first,),
    ).fetchone()[0]
    assert steps == (frames - 1) * tj.TRACK_COUNT
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE decisions SET reason = 'x' WHERE run_id = ?", (first,))
    report = journal.read_report(conn, first, db)
    assert report["кадры"] == frames
    assert report["размер_байт"] > 0
    assert report["ложные старты"] == conn.execute(
        "SELECT COUNT(*) FROM episodes WHERE run_id = ? AND detected IS NULL "
        "AND closed IS NOT NULL",
        (first,),
    ).fetchone()[0]
    state = journal.read_state(conn, first, 100)
    assert state["t"] == 100
    assert len(state["шаги"]) == tj.TRACK_COUNT
    assert len(state["волна"]) == tj.TRACK_COUNT
    assert isinstance(state["сценарии"], list)
    conn.close()


def test_state_at_reports_frame_facts() -> None:
    archive = _archive(_rows([1, 1, 1, 1, 2, 3]))

    result = tj.analyze(archive, 1, 4, off_tracks=OFF_TAIL)
    state = tj.state_at(result, 6)

    assert state["t"] == 6
    assert state["событие"] == 3
    assert 1 in state["лидер"]["треки"]
    assert state["решение"]["вид"] in {tj.DECISION_CANDIDATE, tj.DECISION_REFUSAL}
    assert state["пики"][0]["глубина"] == 1
    assert state["эпизоды"]
    assert len(state["волна"]) == tj.TRACK_COUNT


def test_invalid_order_and_window() -> None:
    archive = _archive(_rows([1, 2, 3]))

    with pytest.raises(ValueError):
        tj.analyze(archive, 0, 2)
    with pytest.raises(ValueError):
        tj.analyze(archive, 1, 4)
    with pytest.raises(ValueError):
        list(tj.iter_frames(archive, 1, 2, off_tracks=(21,)))


def test_core_drops_departed_member() -> None:
    line = tj._Line(
        line=0,
        born=1,
        detected=1,
        closed=None,
        depth=2,
        parity=0,
        height=1,
        members=(2,),
        continuity=3,
        presence={1: 3, 2: 3},
        parents=(),
    )

    assert line.core() == (2,)


def test_core_event_written_without_composition_change() -> None:
    line = tj._Line(
        line=0,
        born=1,
        detected=1,
        closed=None,
        depth=2,
        parity=0,
        height=1,
        members=(1, 2),
        continuity=3,
        presence={1: 1, 2: 3},
        parents=(),
    )
    peak = tj.Peak(depth=2, parity=0, height=1, span=(2, 2), members=(1, 2))

    tj._update_line(line, 4, peak)

    assert line.members == (1, 2)
    assert line.core() == (1, 2)
    assert [event.kind for event in line.events] == [tj.EVENT_CORE]
    assert line.events[0].core == (1, 2)


def test_scenario_updates_index_exists(tmp_path) -> None:
    conn = journal.connect(tmp_path / "trajectory.db")
    journal.ensure_schema(conn)

    names = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    }
    conn.close()

    assert "scenario_updates_open" in names


def test_journal_read_state_restores_intermediate_core(tmp_path) -> None:
    archive = tj.load_archive(config.DEFAULT_CSV)
    short = tj.Archive(archive.path, archive.checksum, archive.rows[:400])
    db = tmp_path / "trajectory.db"
    conn = journal.connect(db)
    journal.ensure_schema(conn)
    run_id = journal.build_run(conn, short, 1, 60)
    result = tj.analyze(short, 1, 60)
    t = 300

    state = journal.read_state(conn, run_id, t)
    expected = tj.state_at(result, t)
    final = {
        row[0]: json.loads(row[1])
        for row in conn.execute("SELECT line, core FROM episodes WHERE run_id = ?", (run_id,))
    }
    conn.close()

    assert [
        (item["линия"], item["глубина"], item["ядро"], item["непрерывность"])
        for item in state["эпизоды"]
    ] == [
        (item["линия"], item["глубина"], item["ядро"], item["непрерывность"])
        for item in expected["эпизоды"]
    ]
    assert any(item["ядро"] != final[item["линия"]] for item in state["эпизоды"])
