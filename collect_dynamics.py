"""Collect the dense x=1 dynamics series into DB v4.

Only compact ``matrix_state`` rows and separate ``targets`` are written; no
marker dictionary is built for every origin.  Exact markers remain available
for anchors/clusters through the legacy path.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import config
import dynamics
import libdatas as ld
from markers_store import MarkerStore, archive_digest


def _parse_horizons(value: str) -> tuple[int, ...]:
    horizons = tuple(sorted({int(item) for item in value.split(",") if item}))
    if not horizons or min(horizons) < 1:
        raise argparse.ArgumentTypeError("Горизонты должны быть положительными")
    return horizons


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Плотный сбор matrix_state/targets для динамики (DB v4)"
    )
    parser.add_argument("--csv", default=str(config.DEFAULT_CSV))
    parser.add_argument("--db", default=str(config.MARKERS_DB))
    parser.add_argument("--order", type=int, default=1, help="номер ордера, 1-based")
    parser.add_argument(
        "--all-orders",
        action="store_true",
        help="собрать все ордера архива",
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=config.PACK_MATRIX_SIZE,
        help="длина окна W",
    )
    parser.add_argument(
        "--horizons",
        type=_parse_horizons,
        default=(1, 2, 3),
        help="горизонты через запятую, например 1,2,3",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="ограничить число origins (для проверки)",
    )
    parser.add_argument(
        "--anchor-every",
        type=int,
        default=50,
        help="шаг сетки якорей; не меньше W + max(horizon)",
    )
    parser.add_argument("--feature-version", default="1.0")
    parser.add_argument(
        "--mutation-window",
        type=int,
        default=100,
        help="M: сколько последних мутаций образуют локальную базу",
    )
    parser.add_argument("--zone-threshold", type=float, default=0.7)
    parser.add_argument("--zone-min-duration", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    data = ld._load_csv_as_array(args.csv)
    if data.ndim != 2 or data.shape[0] < 4:
        print("Нужен двумерный архив хотя бы с четырьмя строками")
        return 2
    if args.matrix_size < 2:
        print("matrix-size должен быть >= 2")
        return 2
    order_indices = (
        list(range(data.shape[1])) if args.all_orders else [args.order - 1]
    )
    if any(not 0 <= index < data.shape[1] for index in order_indices):
        print("Некорректный номер ордера")
        return 2

    store = MarkerStore(args.db)
    started = time.perf_counter()
    try:
        run_ids = dynamics.collect_dense(
            data,
            store,
            archive=Path(args.csv).name,
            archive_hash=archive_digest(data),
            order_indices=order_indices,
            matrix_size=args.matrix_size,
            max_nums=int(data.max()),
            horizons=args.horizons,
            limit=args.limit,
            anchor_every=args.anchor_every,
            feature_version=args.feature_version,
            mutation_window=args.mutation_window,
            zone_threshold=args.zone_threshold,
            zone_min_duration=args.zone_min_duration,
        )
        counts = store.dynamics_counts()
    finally:
        store.close()

    elapsed = time.perf_counter() - started
    print(
        f"runs={len(run_ids)} states={counts['matrix_state']} "
        f"targets={counts['targets']} anchors={counts['anchors']} "
        f"elapsed={elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
