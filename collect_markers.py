from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np

import config
import libdatas as ld
import pipeline
from markers_store import MarkerStore, archive_digest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Сбор таблиц маркеров расчётных матриц в словарь SQLite"
    )
    parser.add_argument("--csv", default=str(config.DEFAULT_CSV))
    parser.add_argument("--order", type=int, default=1, help="номер ордера, 1-based")
    parser.add_argument("--hist-from", type=int, default=1000)
    parser.add_argument("--hist-to", type=int, default=1)
    parser.add_argument("--matrix-size", type=int, default=config.STARTUP_MATRIX_SIZE)
    parser.add_argument("--db", default=str(config.MARKERS_DB))
    parser.add_argument("--stats", action="store_true")
    return parser.parse_args()


def collect_array(
    data: np.ndarray,
    archive: str,
    order_index: int,
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    store: MarkerStore,
) -> int:
    """Compute and persist one matrix per history depth from an in-memory array."""
    rows = data.shape[0]
    if not 0 <= order_index < data.shape[1]:
        raise ValueError(f"Ордер {order_index + 1} вне диапазона 1..{data.shape[1]}")

    max_nums = int(data.max())
    digest = archive_digest(data)

    step = -1 if hist_from >= hist_to else 1
    saved = 0
    for hist_back in range(hist_from, hist_to - 1, step):
        if hist_back < 0 or hist_back > rows - 2:
            continue
        m_size = min(int(matrix_size), rows - hist_back)
        if m_size < 2:
            continue

        order_data = data[hist_back: hist_back + m_size, order_index]
        win_track = ld.winnerTrack(data, hist_back, order_index)
        core = pipeline.compute_core(
            order_data,
            m_size,
            max_nums,
            0,
            config.STARTUP_DEEP_MODE,
            marker_resolver=store.resolve,
        )
        store.save_core(
            core,
            archive=archive,
            archive_hash=digest,
            order_index=order_index,
            hist_back=hist_back,
            win_track=win_track,
        )
        saved += 1

    return saved


def collect(
    csv_path: str | Path,
    order: int,
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    store: MarkerStore,
) -> int:
    """Compute and persist one matrix per history depth, return the saved count."""
    data = ld._load_csv_as_array(str(csv_path))
    archive = str(Path(csv_path))
    with contextlib.suppress(ValueError):
        archive = str(Path(csv_path).resolve().relative_to(config.BASE_DIR))
    return collect_array(
        data,
        archive,
        int(order) - 1,
        hist_from,
        hist_to,
        matrix_size,
        store,
    )


def main() -> None:
    args = _parse_args()
    with MarkerStore(args.db) as store:
        saved = collect(
            args.csv,
            args.order,
            args.hist_from,
            args.hist_to,
            args.matrix_size,
            store,
        )
        print(f"Сохранено матриц: {saved}")
        print(f"Маркеров в словаре: {store.count_markers()}")
        print(f"Матриц в базе: {store.count_matrices()}")
        if args.stats:
            print(store.marker_stats().to_string(index=False))


if __name__ == "__main__":
    main()
