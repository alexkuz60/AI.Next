import numpy as np

import jepa_lab as jl


def make_data(rows=1200, orders=4, seed=3):
    return np.random.default_rng(seed).integers(1, 21, (rows, orders))


def window_features(data, start, order):
    marks, sums = jl.ld.calcAllTracks(
        data[start : start + jl.MATRIX_SIZE, order], jl.MATRIX_SIZE, jl.MAX_NUMS
    )
    return np.concatenate((jl.track_features(sums, marks), jl.maxima_distribution(sums)))


def test_chronology():
    data = make_data()
    features, restructuring = jl.window_series(data, 0, jl.MATRIX_SIZE)
    rows = data.shape[0]
    assert features.shape[0] == rows - jl.MATRIX_SIZE + 1
    assert restructuring.shape[0] == features.shape[0] - 1
    assert np.allclose(features[0], window_features(data, rows - jl.MATRIX_SIZE, 0))
    assert np.allclose(features[1], window_features(data, rows - jl.MATRIX_SIZE - 1, 0))
    assert np.allclose(features[-1], window_features(data, 0, 0))
    assert not np.allclose(features[0], features[1])


def test_alignment():
    data = make_data()
    _, restructuring = jl.window_series(data, 0, jl.MATRIX_SIZE)
    rows = data.shape[0]
    _, previous = jl.ld.calcAllTracks(
        data[rows - jl.MATRIX_SIZE :, 0], jl.MATRIX_SIZE, jl.MAX_NUMS
    )
    _, current = jl.ld.calcAllTracks(
        data[rows - jl.MATRIX_SIZE - 1 : rows - 1, 0], jl.MATRIX_SIZE, jl.MAX_NUMS
    )
    manual = 0.5 * np.abs(
        jl.maxima_distribution(previous[:-1]) - jl.maxima_distribution(current[1:])
    ).sum()
    assert np.isclose(restructuring[0], manual)


def test_no_future_leak():
    data = make_data()
    changed = data.copy()
    changed[:40] = 1
    first = jl.analyse(data, 0, 5, warmup=20)
    second = jl.analyse(changed, 0, 5, warmup=20)
    steps = first["features"].shape[0]
    assert steps == len(first["events"])
    assert np.allclose(first["features"][-1], window_features(data, 0, 0))
    assert np.allclose(first["features"][: steps - 40], second["features"][: steps - 40])
    assert np.allclose(
        first["restructuring"][: steps - 41], second["restructuring"][: steps - 41]
    )
    left = first["records"]["jepa"][1]
    right = second["records"]["jepa"][1]
    assert len(left) == len(right)
    safe = steps - 43
    for one, two in zip(left, right, strict=True):
        if one[0] <= safe:
            assert one[0] == two[0]
            assert np.isclose(one[1], two[1])
            assert one[2] == two[2]
            assert one[3] == two[3]


def test_model_update():
    rng = np.random.default_rng(0)
    encoder = jl.Encoder.create(6, jl.EMB, rng)
    target = encoder.clone()
    predictor = jl.Predictor.create(jl.EMB, rng)
    past = rng.normal(size=6)
    future = rng.normal(size=6)
    before = encoder.w.copy()
    loss = jl.jepa_update(encoder, predictor, target, past, future, 0.1)
    assert loss >= 0.0
    assert not np.allclose(before, encoder.w)
    frozen = target.w.copy()
    target.ema(encoder, jl.EMA_DECAY)
    assert not np.allclose(frozen, target.w)
    reader = jl.Reader.create(jl.EMB)
    weight = reader.w.copy()
    jl.reader_update(reader, encoder.encode(past), 1.0, 0.1)
    assert not np.allclose(weight, reader.w)


def test_control():
    rows = jl.CONTROL_ROWS
    synthetic = jl.synthetic_regimes(rows, jl.MATRIX_SIZE, 1)
    uniform = np.random.default_rng(2).integers(1, 21, (rows, 4))
    syn = jl.analyse(synthetic, 0, 3, warmup=300)
    uni = jl.analyse(uniform, 0, 3, warmup=300)
    assert 0.02 <= float(uni["events"].mean()) <= 0.3
    assert float(syn["restructuring"].max()) > float(uni["restructuring"].max())
    assert float(syn["restructuring"].mean()) > float(uni["restructuring"].mean())
    changes = jl.available_changes(
        [row - jl.MATRIX_SIZE for row in range(jl.MATRIX_SIZE, rows, jl.MATRIX_SIZE)],
        syn["eval_start"],
        1,
    )
    assert changes
    rows_hit = [[change - 1, 0.9, True, True] for change in changes]
    assert jl.change_hits(rows_hit, changes, 1) == len(changes)
    rows_late = [[change, 0.9, True, True] for change in changes]
    assert jl.change_hits(rows_late, changes, 1) == 0


def test_transfer_nonoverlap():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(900, 8))
    features[300:321] = 5.0 + rng.normal(0.0, 0.01, (21, 8))
    features[561:] = 5.0 + rng.normal(0.0, 0.01, (339, 8))
    events = np.zeros(899, dtype=bool)
    encoder = jl.Encoder.create(8, jl.EMB, rng)
    predictor = jl.Predictor.create(jl.EMB, rng)
    reader = jl.Reader.create(jl.EMB)
    series = (
        (encoder.clone(), predictor.clone(), reader.clone()),
        (encoder.clone(), predictor.clone(), reader.clone()),
        300,
        320,
    )
    transfer = jl.transfer_check(features, events, series, 100, jl.MATRIX_SIZE, 0)
    horizon = jl.HORIZONS[0]
    gap = jl.MATRIX_SIZE + horizon
    assert transfer["count"] > 0
    assert min(transfer["steps"]) >= 320 + gap
    for left, right in zip(transfer["steps"], transfer["steps"][1:], strict=False):
        assert right - left >= gap
    series_rows = set(range(301, 321 + jl.MATRIX_SIZE + 1))
    for step in transfer["steps"]:
        assert not series_rows & set(range(step + 1, step + jl.MATRIX_SIZE + 1))


def test_transfer_empty():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(900, 8))
    features[300:321] += 5.0
    features[321:] -= 5.0
    events = np.zeros(899, dtype=bool)
    encoder = jl.Encoder.create(8, jl.EMB, rng)
    predictor = jl.Predictor.create(jl.EMB, rng)
    reader = jl.Reader.create(jl.EMB)
    series = (
        (encoder.clone(), predictor.clone(), reader.clone()),
        (encoder.clone(), predictor.clone(), reader.clone()),
        300,
        320,
    )
    transfer = jl.transfer_check(features, events, series, 100, jl.MATRIX_SIZE, 0)
    assert transfer["count"] == 0
    assert transfer["brier_before"] is None
    assert transfer["brier_after"] is None
