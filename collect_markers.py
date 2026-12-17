from __future__ import annotations

import argparse
import contextlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config
import libdatas as ld
import packages
import pipeline
from markers_store import MarkerStore, archive_digest


@dataclass(slots=True)
class CollectRun:
    """Totals of one collection run."""

    run_id: int
    matrices_saved: int
    duration_sec: float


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
    parser.add_argument(
        "--sorted",
        action="store_true",
        help="сортировать каждую строку (ортогональный блок)",
    )
    parser.add_argument(
        "--deep-mode",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="0=Stazis, 1=Deep Y, 2=Smart",
    )
    parser.add_argument("--stats", action="store_true")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="шаг по hist_back; stride=matrix_size даёт неперекрывающиеся окна",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="процессов сбора; 1 — последовательно, 0 — по числу ядер",
    )
    parser.add_argument(
        "--all-orders",
        action="store_true",
        help="собрать пакет по всем ордерам архива",
    )
    parser.add_argument(
        "--group",
        action="store_true",
        help="собрать групповой пакет: окно всех ордеров строки",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="полностью очистить базу перед сбором",
    )
    parser.add_argument(
        "--clear-only",
        action="store_true",
        help="полностью очистить базу и выйти, без сбора",
    )
    return parser.parse_args()


def collect_array_with_run(
    data: np.ndarray,
    archive: str,
    order_index: int,
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    store: MarkerStore,
    *,
    sorted_flag: bool = False,
    deep_mode: int = 0,
    orders: int | None = None,
    stride: int = 1,
) -> CollectRun:
    """Compute and persist one matrix per history depth, return run totals.

    ``hist_back`` runs over ``hist_from .. hist_to`` inclusive in either
    direction and stops at ``rows - matrix_size - 1``: the window is
    ``hist_back .. hist_back + matrix_size - 1`` and the winner track is read
    from the row above it, so the deepest window keeps that row in the archive.
    """
    digest = archive_digest(data)
    if sorted_flag:
        data = ld.apply_sort(data, True)
    rows = data.shape[0]
    if order_index != config.ALL_ORDERS and not 0 <= order_index < data.shape[1]:
        raise ValueError(f"Ордер {order_index + 1} вне диапазона 1..{data.shape[1]}")

    stride = max(1, int(stride))
    orders = int(orders or data.shape[1])
    max_nums = int(data.max())
    run_id = store.start_run(
        archive=archive,
        archive_hash=digest,
        order_index=order_index,
        hist_from=hist_from,
        hist_to=hist_to,
        matrix_size=matrix_size,
        max_nums=max_nums,
        orders=orders,
        sorted_flag=sorted_flag,
        deep_mode=deep_mode,
        stride=stride,
    )
    start = time.perf_counter()

    step = -1 if hist_from >= hist_to else 1
    max_hist_back = rows - int(matrix_size) - 1
    saved = 0
    for hist_back in range(hist_from, hist_to + step, step * stride):
        if hist_back < 0 or hist_back > max_hist_back:
            continue
        m_size = int(matrix_size)
        if m_size < 2:
            continue

        if order_index == config.ALL_ORDERS:
            order_data = data[hist_back: hist_back + m_size, :]
            win_track = None
            repeated_track = None
        else:
            order_data = data[hist_back: hist_back + m_size, order_index]
            win_track = ld.winnerTrack(data, hist_back, order_index)
            repeated_track = (
                win_track
                if win_track is not None
                and order_data.size
                and int(order_data[0]) == win_track
                else None
            )
        core = pipeline.compute_core(
            order_data,
            m_size,
            max_nums,
            0,
            deep_mode,
            marker_resolver=store.resolve,
            with_fft=False,
        )
        store.save_core(
            core,
            archive=archive,
            archive_hash=digest,
            order_index=order_index,
            hist_back=hist_back,
            win_track=win_track,
            run_id=run_id,
            sorted_flag=sorted_flag,
            deep_mode=deep_mode,
            orders=orders,
            repeated_track=repeated_track,
        )
        saved += 1

    duration = time.perf_counter() - start
    store.finish_run(run_id, saved, duration)
    return CollectRun(run_id, saved, duration)


def collect_array(
    data: np.ndarray,
    archive: str,
    order_index: int,
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    store: MarkerStore,
    *,
    sorted_flag: bool = False,
    deep_mode: int = 0,
    orders: int | None = None,
    stride: int = 1,
) -> int:
    """Compute and persist one matrix per history depth from an in-memory array."""
    return collect_array_with_run(
        data,
        archive,
        order_index,
        hist_from,
        hist_to,
        matrix_size,
        store,
        sorted_flag=sorted_flag,
        deep_mode=deep_mode,
        orders=orders,
        stride=stride,
    ).matrices_saved


def _archive_name(csv_path: str | Path) -> str:
    """Return the archive name stored in the database, relative when possible."""
    archive = str(Path(csv_path))
    with contextlib.suppress(ValueError):
        archive = str(Path(csv_path).resolve().relative_to(config.BASE_DIR))
    return archive


def collect_with_run(
    csv_path: str | Path,
    order: int,
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    store: MarkerStore,
    *,
    sorted_flag: bool = False,
    deep_mode: int = 0,
    stride: int = 1,
) -> CollectRun:
    """Load a CSV and collect matrices, returning run totals."""
    data = ld._load_csv_as_array(str(csv_path))
    archive = _archive_name(csv_path)
    return collect_array_with_run(
        data,
        archive,
        int(order) - 1,
        hist_from,
        hist_to,
        matrix_size,
        store,
        sorted_flag=sorted_flag,
        deep_mode=deep_mode,
        stride=stride,
    )


def collect(
    csv_path: str | Path,
    order: int,
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    store: MarkerStore,
    *,
    sorted_flag: bool = False,
    deep_mode: int = 0,
    stride: int = 1,
) -> int:
    """Compute and persist one matrix per history depth, return the saved count."""
    return collect_with_run(
        csv_path,
        order,
        hist_from,
        hist_to,
        matrix_size,
        store,
        sorted_flag=sorted_flag,
        deep_mode=deep_mode,
        stride=stride,
    ).matrices_saved


def main() -> None:
    args = _parse_args()
    with MarkerStore(args.db) as store:
        if args.clear_only:
            store.clear_all()
            print("База очищена")
            return
        if args.clear:
            store.clear_all()
            print("База очищена, начинаю сбор")
        if args.workers != 1 or args.all_orders or args.group:
            data = ld._load_csv_as_array(args.csv)
            if args.group:
                order_indices = [config.ALL_ORDERS]
            elif args.all_orders:
                order_indices = range(data.shape[1])
            else:
                order_indices = [args.order - 1]
            runs = packages.collect_package(
                data,
                _archive_name(args.csv),
                order_indices,
                args.hist_from,
                args.hist_to,
                args.matrix_size,
                store,
                workers=args.workers,
                sorted_flag=args.sorted,
                deep_mode=args.deep_mode,
                stride=args.stride,
            )
            for run in runs:
                label = (
                    "Все ордера"
                    if run.order_index == config.ALL_ORDERS
                    else f"Ордер {run.order_index + 1}"
                )
                print(
                    f"{label}: сохранено матриц "
                    f"{run.matrices_saved}, время {run.duration_sec:.2f} сек"
                )
        else:
            run = collect_with_run(
                args.csv,
                args.order,
                args.hist_from,
                args.hist_to,
                args.matrix_size,
                store,
                sorted_flag=args.sorted,
                deep_mode=args.deep_mode,
                stride=args.stride,
            )
            print(f"Сохранено матриц: {run.matrices_saved}")
            print(f"Время прогона: {run.duration_sec:.2f} сек")
        print(f"Маркеров в словаре: {store.count_markers()}")
        print(f"Матриц в базе: {store.count_matrices()}")
        if args.stats:
            print(store.marker_stats().to_string(index=False))


if __name__ == "__main__":
    main()
