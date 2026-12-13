from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import config
import journal
import observer as ob
import trajectory as tj
import wave_lab as wl

SLICE = 600
WINDOW = 60
REAL_WINDOW = 240


@pytest.fixture(scope="module")
def slice_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    text = Path(config.DEFAULT_CSV).read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip()]
    path = tmp_path_factory.mktemp("csv") / "slice.csv"
    path.write_text("\n".join(lines[-SLICE:]) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def slice_archive(slice_csv: Path) -> tj.Archive:
    return tj.load_archive(slice_csv)


@pytest.fixture(scope="module")
def slice_trajectory(slice_archive: tj.Archive) -> tj.Trajectory:
    return tj.analyze(slice_archive, 1, WINDOW)


@pytest.fixture(scope="module")
def lab_db(slice_archive: tj.Archive, tmp_path_factory: pytest.TempPathFactory) -> dict:
    path = tmp_path_factory.mktemp("lab") / "trajectory.db"
    conn = journal.connect(path)
    journal.ensure_schema(conn)
    run_id = journal.build_run(conn, slice_archive, 1, WINDOW)
    run_wide = journal.build_run(conn, slice_archive, 1, REAL_WINDOW)
    conn.close()
    return {"path": path, "run_id": run_id, "run_wide": run_wide}


@pytest.fixture()
def run_conn(lab_db: dict):
    conn = journal.connect(lab_db["path"])
    try:
        yield conn
    finally:
        conn.close()


def test_path_sum_splits_sides_and_multiplicity(slice_trajectory: tj.Trajectory) -> None:
    frame = slice_trajectory.frame_at(80)
    total = wl.path_sum(frame)
    assert total.positive >= 0
    assert total.negative <= 0
    assert total.total == total.positive + total.negative
    assert sum(count for _, count in total.multiplicity) == len(frame.active)
    assert total.repeated == total.total - total.cells
    assert dict(total.per_track)[10] == frame.wave[9]


def test_subtract_curve_is_arithmetic(slice_trajectory: tj.Trajectory) -> None:
    frame = slice_trajectory.frame_at(80)
    total = wl.path_sum(frame).total
    first = wl.arithmetic_delta(frame, 1)
    second = wl.arithmetic_delta(frame, 2)
    assert wl.subtract_curve(total, first) == total - first
    remainder = (total - (total - first - second)) - first - second
    assert remainder == 0


def test_disable_recomputes_field_and_decision(slice_archive: tj.Archive) -> None:
    result = wl.compare_disable(slice_archive, 1, WINDOW, (1,), 80)
    assert result["глубины_после"] == result["глубины_до"]
    assert result["глубины_после"][1] > 0
    assert any(value != 0 for value in result["разность"]["поле"].values())
    assert isinstance(result["изменилось"], bool)
    assert result["решение_до"]["вид"] in (tj.DECISION_CANDIDATE, tj.DECISION_REFUSAL)


def test_pair_remainder_reports_nonlinearity(slice_archive: tj.Archive) -> None:
    result = wl.pair_remainder(slice_archive, 1, WINDOW, 1, 2, 80)
    sums = result["суммы"]
    deltas = result["дельты_суммы"]
    assert deltas["первый"] == sums["полная"] - sums["без_первого"]
    assert deltas["пара"] == sums["полная"] - sums["без_пары"]
    assert result["остаток_суммы"] == (
        deltas["пара"] - deltas["первый"] - deltas["второй"]
    )
    assert result["остаток_волны"] == (
        result["дельты_волны"]["пара"]
        - result["дельты_волны"]["первый"]
        - result["дельты_волны"]["второй"]
    )


def test_sine_probe_recovers_phase() -> None:
    result = wl.sine_probe()
    assert result["читается"] is True
    assert result["модуль"] == pytest.approx(0.5, abs=1e-3)
    assert abs(result["ошибка"]) < 1e-2


def test_weak_amplitude_not_interpretable() -> None:
    result = wl.weak_amplitude_probe()
    assert result["читается"] is False
    assert result["фаза"] is None
    assert result["модуль"] < result["порог_модуля"]


def test_compare_phase_reports_before_and_after(slice_trajectory: tj.Trajectory) -> None:
    result = wl.compare_phase(slice_trajectory, 80, 0.125, 32)
    assert result["решение_до"] == wl.decision_view(slice_trajectory.decision_at(80))
    assert isinstance(result["изменилось"], bool)
    if result["применён"]:
        assert result["исключены"]
        for track in result["исключены"]:
            assert result["проекции"][str(track)]["читается"] is False
    else:
        assert result["исключены"] == []


def test_recompute_audit_matches_trajectory(slice_trajectory: tj.Trajectory) -> None:
    audit = wl.recompute_audit(slice_trajectory)
    assert audit["кадров"] == len(slice_trajectory.frames)
    assert audit["совпало"] + audit["расхождений"] == audit["кадров"]
    assert audit["расхождений"] == 0


def test_core_at_drops_lines_closed_on_t(slice_trajectory: tj.Trajectory) -> None:
    closed_on_t = [
        episode
        for episode in slice_trajectory.episodes
        if episode.closed is not None and episode.detected is not None
    ]
    assert closed_on_t
    for episode in closed_on_t[:20]:
        t = int(episode.closed)
        others: set[int] = set()
        for other in slice_trajectory.episodes:
            if other.line == episode.line:
                continue
            if other.born > t or (other.closed is not None and other.closed <= t):
                continue
            visible = tj._episode_as_of(other, t)
            if visible.detected is not None:
                others |= set(visible.core)
        unique = set(tj._episode_as_of(episode, t).core) - others
        assert not (unique & set(wl.core_at(slice_trajectory, t)))
    for frame in slice_trajectory.frames[:120]:
        _, decision = wl.recompute_decision(slice_trajectory, frame.t)
        assert decision == slice_trajectory.decision_at(frame.t)


def test_analogues_do_not_overlap_and_are_matured(run_conn, lab_db: dict) -> None:
    items = ob.analogues(run_conn, lab_db["run_id"], 170, 1)
    assert items
    for item in items:
        assert item.matured_at <= 170
        assert item.t + WINDOW <= 170
        assert item.event_ok is not None


def test_counterexample_differs(run_conn, lab_db: dict) -> None:
    counter = ob.counterexample(run_conn, lab_db["run_id"], 170, 1)
    assert counter is not None
    assert counter.event_ok is False
    assert counter.t + WINDOW <= 170


def test_proposals_are_immutable(tmp_path: Path) -> None:
    conn = ob.connect(tmp_path / "observer.db")
    try:
        proposal = ob.propose(conn, 1, 170, ob.KIND_HYPOTHESIS, "лидер удержит", ["t=170"], 170)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE proposals SET text = 'иначе' WHERE id = ?", (proposal,))
        conn.rollback()
        ob.check(conn, proposal, 171, 1, ob.VERDICT_REFUTED, ["t=171"], 171)
        first = ob.hypothesis(
            conn, 1, "лидер", ob.KIND_HYPOTHESIS, "версия 1", ["t=170"], ob.STATUS_PROPOSED, 170
        )
        second = ob.hypothesis(
            conn, 1, "лидер", ob.KIND_HYPOTHESIS, "версия 2", ["t=171"], ob.STATUS_REFUTED, 171
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE hypotheses SET text = 'иначе' WHERE id = ?", (first,))
        conn.rollback()
        view = ob.read_journal(conn, 1)
        assert [item["id"] for item in view["предложения"]] == [proposal]
        assert view["проверки"][0]["вердикт"] == ob.VERDICT_REFUTED
        assert [item["версия"] for item in view["гипотезы"]] == [1, 2]
        assert view["гипотезы"][1]["id"] == second
        assert ob.ui_journal(conn, 1, 170)["гипотезы"] == [view["гипотезы"][0]]
        assert ob.ui_journal(conn, 1, 170)["проверки"] == []
    finally:
        conn.close()


def test_compare_agents_three_ways(run_conn, lab_db: dict) -> None:
    result = ob.compare_agents(run_conn, lab_db["run_id"], 1, 200)
    assert result["кадров"] > 0
    for name in (ob.AGENT_BASELINE, ob.AGENT_FRAME, ob.AGENT_HISTORY):
        item = result["агенты"][name]
        assert item["выборов"] + item["отказов"] == result["кадров"]
        assert 0.0 <= item["покрытие"] <= 1.0
    assert set(result["сравнения"]) == {
        "кадр_к_исходному",
        "история_к_исходному",
        "история_к_кадру",
    }
    assert "исправлено" not in result
    assert "внесено" not in result
    assert 0 <= result["одинаковые_кандидаты"] <= result["кадров"]


def test_compare_agents_rejects_bad_horizon(run_conn, lab_db: dict) -> None:
    for horizon in (0, 4):
        with pytest.raises(ValueError):
            ob.compare_agents(run_conn, lab_db["run_id"], horizon, 10)


def test_compare_agents_journals_before_fact(run_conn, lab_db: dict, tmp_path: Path) -> None:
    journal_conn = ob.connect(tmp_path / "observer.db")
    try:
        result = ob.compare_agents(run_conn, lab_db["run_id"], 1, 60, journal_conn)
        view = ob.read_journal(journal_conn, lab_db["run_id"])
        assert len(view["предложения"]) == 3 * 60
        assert len(view["проверки"]) == 3 * result["кадров"]
        for item in view["предложения"]:
            text = " ".join(item["доказательства"])
            assert "checksum=" in text
            assert "алгоритм=" in text
            assert "конфигурация=" in text
            assert f"метод={ob.METHOD_VERSION}" in text
        for item in view["проверки"]:
            assert item["доступно"] == item["t"] + item["горизонт"]
            assert item["вердикт"] in (
                ob.VERDICT_SUPPORTED,
                ob.VERDICT_REFUTED,
                ob.VERDICT_REFUSED,
            )
        first_t = min(item["t"] for item in view["проверки"])
        opened = ob.ui_journal(journal_conn, lab_db["run_id"], first_t)
        assert all(item["доступно"] <= first_t for item in opened["проверки"])
        assert len(opened["проверки"]) < len(view["проверки"])
    finally:
        journal_conn.close()


def test_compare_horizons_covers_three(run_conn, lab_db: dict) -> None:
    result = ob.compare_horizons(run_conn, lab_db["run_id"], tj.HORIZONS, 120)
    assert set(result) == {"1", "2", "3"}
    for horizon, item in result.items():
        assert item["горизонт"] == int(horizon)
        assert item["кадров"] > 0
        assert set(item["сравнения"]) == {
            "кадр_к_исходному",
            "история_к_исходному",
            "история_к_кадру",
        }


def test_joint_control_counts(slice_trajectory: tj.Trajectory) -> None:
    result = ob.joint_control(slice_trajectory)
    assert result["решений"] > 0
    assert (
        result["только_стык"]
        + result["только_поле"]
        + result["стык_и_поле"]
        + result["ни_то_ни_другое"]
        == result["решений"]
    )
    exclusion = result["исключение_стыка"]
    assert exclusion["изменилось"] + exclusion["сохранилось"] == result["решений"]
    assert exclusion["стало_отказом"] + exclusion["сменило_трек"] == exclusion["изменилось"]


def test_ui_functions_are_compact(
    slice_trajectory: tj.Trajectory, run_conn, lab_db: dict
) -> None:
    wave = wl.ui_wave(slice_trajectory, 80)
    assert set(wave) == {
        "t",
        "сумма",
        "пики",
        "лидер",
        "решение",
        "фаза",
        "фаза_изменила",
        "фаза_исключила",
    }
    view = ob.ui_observer(run_conn, lab_db["run_id"], 170, 1, 5)
    assert set(view) == {"t", "решение", "лидер", "аналоги", "контрпример", "журнал"}


def test_real_wave_check(slice_csv: Path, lab_db: dict) -> None:
    result = wl.real_wave_check(archive_path=slice_csv, db_path=lab_db["path"])
    assert result["существует"] is True
    assert result["checksum_совпал"] is True
    assert result["ордер"] == 1
    assert result["окно"] == REAL_WINDOW
    assert result["решение"]["вид"] in (tj.DECISION_CANDIDATE, tj.DECISION_REFUSAL)
    assert result["фаза"]["t"] == result["t"]
    assert isinstance(result["отключение"]["изменилось"], bool)
    assert result["сверка_пересчёта"]["кадров"] > 0
    assert result["сверка_пересчёта"]["расхождений"] == 0


def test_real_check(lab_db: dict, tmp_path: Path) -> None:
    result = ob.real_check(
        db_path=lab_db["path"], journal_path=tmp_path / "observer.db"
    )
    assert result["запуск"] == lab_db["run_wide"]
    assert result["окно"] == REAL_WINDOW
    assert result["существует"] is True
    assert result["checksum_совпал"] is True
    assert result["t"] is not None
    for item in result["аналоги"]:
        assert item["созрел"] <= result["t"]
        assert item["t"] + REAL_WINDOW <= result["t"]
    assert result["контрпример"] is not None
    assert set(result["агенты"]) == {"1", "2", "3"}
    for item in result["агенты"].values():
        assert item["кадров"] > 0
    assert result["стык"]["решений"] > 0
