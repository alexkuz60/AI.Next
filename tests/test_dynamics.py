from __future__ import annotations

import numpy as np

import analyze_dynamics
import dynamics
import libdatas as ld
from markers_store import MarkerStore, archive_digest


def test_coarse_state_key_groups_similar_states() -> None:
    first = {
        "entropy": 0.71,
        "comochek_size": 8,
        "top1_share": 0.12,
        "family_entropy": 0.81,
        "leader_gap": 0.01,
    }
    same = {
        "entropy": 0.72,
        "comochek_size": 9,
        "top1_share": 0.13,
        "family_entropy": 0.82,
        "leader_gap": 0.011,
    }
    other = {**first, "entropy": 0.95, "comochek_size": 18}
    assert dynamics.coarse_state_key(first) == dynamics.coarse_state_key(same)
    assert dynamics.coarse_state_key(first) != dynamics.coarse_state_key(other)


def test_matrix_features_are_compact(csv_4x20: np.ndarray) -> None:
    features = dynamics.matrix_features(csv_4x20[1:21, 0], 20, 20)

    state = features.state
    assert state["comochek_size"] > 0
    assert 0.0 <= state["entropy"] <= 1.0
    assert 0.0 <= state["herfindahl"] <= 1.0
    assert 0.0 <= state["top1_share"] <= 1.0
    assert state["chances"].shape == (20,)
    assert abs(float(state["chances"].sum()) - 1.0) < 1e-6
    assert state["state_hash"]
    assert features.family_keys
    assert features.top_tracks


def test_match_prognosis_without_table(csv_4x20: np.ndarray) -> None:
    order_data = csv_4x20[1:21, 0]
    mark, cumulative = ld.calcAllTracks(order_data, 20, 20)
    max_deep = int(cumulative.max()) + 1
    passport = ld.calcPassport(cumulative, max_deep)
    _, leap_points = ld.extract_all_tracks(mark, cumulative)
    _, zones = ld.calcLeapPoints(passport, leap_points)
    levels, diff = ld.calcWavesForDeepLevels(passport, max_deep)

    result = ld.matchPrognosis(
        diff, levels, zones, 20, with_table=False
    )

    assert result.mr_table.empty
    assert len(result.chances) == 20
    assert result.occurrences
    assert all(occ.key is not None for occ in result.occurrences)


def test_target_rows_follow_horizons() -> None:
    data = np.arange(1, 21, dtype=int).reshape(10, 2)
    rows = dynamics.target_rows(data, 0, 7, (1, 2, 3))
    assert [(row["horizon"], row["winner_track"]) for row in rows] == [
        (1, 13),
        (2, 11),
        (3, 9),
    ]


def test_build_dense_states_has_lags(csv_4x20: np.ndarray) -> None:
    states, targets, anchors = dynamics.build_dense_states(
        csv_4x20[:80],
        order_index=0,
        matrix_size=20,
        max_nums=20,
        horizons=(1, 2, 3),
        limit=5,
        anchor_every=20,
    )

    assert len(states) == 5
    assert len(targets) == 15
    assert all("jaccard_1" in state for state in states[1:])
    assert all("new_family_rate" in state for state in states)
    assert states[0]["hist_back"] > states[-1]["hist_back"]
    assert isinstance(anchors, list)


def test_enrich_states_detects_mutation_and_zone() -> None:
    states = [
        {
            "hist_back": 100 - index,
            "order_index": 0,
            "entropy": 0.9 if index < 40 else 0.3,
            "comochek_size": 4 if index < 40 else 12,
            "top1_share": 0.2 if index < 40 else 0.5,
            "family_entropy": 0.9 if index < 40 else 0.5,
        }
        for index in range(80)
    ]
    mutations = dynamics.detect_mutations(
        states, window=10, persistence=3, threshold=1.0
    )
    assert mutations
    events, zones = dynamics.enrich_states(
        states,
        mutations,
        mutation_window=20,
        zone_threshold=0.6,
        zone_min_duration=2,
    )
    assert events
    assert any(state["mutation_age"] is not None for state in states)
    assert any(state["relative_order_m"] is not None for state in states)
    assert zones


def test_collect_dense_writes_v4_without_marker_dict(
    tmp_path, csv_4x20: np.ndarray
) -> None:
    store = MarkerStore(tmp_path / "markers.db")
    run_id = dynamics.collect_order(
        csv_4x20[:80],
        0,
        store,
        archive="4x20.csv",
        archive_hash=archive_digest(csv_4x20[:80]),
        matrix_size=20,
        max_nums=20,
        limit=3,
    )

    counts = store.dynamics_counts()
    assert counts["matrix_state"] == 3
    assert counts["targets"] == 9
    assert store.count_matrices() == 0
    assert store.count_markers() == 0
    run = store.runs_table(1).iloc[0]
    assert int(run["id"]) == run_id
    assert run["window_policy"] == "dense"
    assert run["feature_version"] == "1.0"

    report = analyze_dynamics.report_run(store, run, top_k=5)
    assert report is not None
    assert report["states"] == 3
    assert report["targets"] == 9

    null_rows = analyze_dynamics.null_report(
        store,
        run,
        top_k=5,
        null_runs=3,
        block=20,
    )
    assert len(null_rows) == 6
    assert {row["method"] for row in null_rows} == {"block", "stationary"}
    assert {row["h"] for row in null_rows} == {1, 2, 3}
    assert all("null_p95" in row for row in null_rows)

    recurrence_rows = analyze_dynamics.recurrence_report(
        store,
        run,
        top_k=5,
        k_neighbors=5,
        null_runs=3,
        block=20,
    )
    assert len(recurrence_rows) == 6
    assert all("k_eff" in row for row in recurrence_rows)

    curve = analyze_dynamics.dynamics_curve(store, run)
    assert not curve.empty
    assert {"hist_back", "orderliness", "coverage", "zone"} <= set(curve.columns)

    orderliness_rows = analyze_dynamics.orderliness_report(
        store, run, null_runs=3, block=20
    )
    assert len(orderliness_rows) == 6
    assert all("spearman" in row for row in orderliness_rows)
    store.close()
