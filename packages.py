from __future__ import annotations

import multiprocessing
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

import config
import libcore as lc
import libdatas as ld
import pipeline
from markers_store import MarkerStore, archive_digest


@dataclass(slots=True)
class PackageJob:
    """One matrix window of a package: order plus history depth."""

    order_index: int
    hist_back: int
    matrix_size: int
    max_nums: int
    deep_mode: int


@dataclass(slots=True)
class MatrixPayload:
    """Compact result of one matrix: no plot arrays, only what the database needs."""

    order_index: int
    hist_back: int
    matrix_size: int
    max_nums: int
    win_track: int | None
    repeated_track: int | None
    occurrences: list[tuple]
    track_stats: list[tuple]
    calc_time: float


@dataclass(slots=True)
class PackageRun:
    """Totals of one order inside a parallel package."""

    run_id: int
    order_index: int
    matrices_saved: int
    duration_sec: float


_WORKER_DATA: np.ndarray | None = None


def _init_worker(data: np.ndarray) -> None:
    global _WORKER_DATA
    _WORKER_DATA = data


def compute_payload(job: PackageJob) -> MatrixPayload:
    """Compute one matrix window inside a worker process."""
    data = _WORKER_DATA
    if data is None:
        raise RuntimeError("Воркер не получил архив")

    if job.order_index < 0:
        order_data = data[job.hist_back: job.hist_back + job.matrix_size, :]
        win_track = None
        win_tracks = ld.winnerTracks(data, job.hist_back, data.shape[1])
        winners = {int(track) for track in win_tracks if track is not None}
        first_row = (
            {int(value) for value in order_data[0]} if order_data.size else set()
        )
        repeated_track = None
    else:
        order_data = data[job.hist_back: job.hist_back + job.matrix_size, job.order_index]
        win_track = ld.winnerTrack(data, job.hist_back, job.order_index)
        winners = {int(win_track)} if win_track is not None else set()
        first_row = {int(order_data[0])} if order_data.size else set()
        repeated_track = (
            win_track
            if win_track is not None and win_track in first_row
            else None
        )
    core = pipeline.compute_core(
        order_data,
        job.matrix_size,
        job.max_nums,
        0,
        job.deep_mode,
        marker_resolver=None,
        with_fft=False,
        with_prognosis=True,
    )
    occurrences = []
    for occ in core.marker_occurrences:
        key = occ.key or lc.marker_key_from_matrix(occ.matrix, occ.deep_parity)
        occurrences.append(
            (
                key,
                int(occ.track),
                int(occ.zone_pos),
                int(occ.pair_role),
                int(occ.deep),
                int(occ.deep_parity),
                int(occ.step_len),
                str(occ.freq_class),
            )
        )
    track_stats = []
    for track, chance in enumerate(core.chances):
        track_len = int(core.track_max_deep[track])
        track_stats.append(
            (
                track,
                chance,
                track_len,
                int((track + 1) in winners),
                lc.track_freq_class(track_len, int(core.matrix_size)),
                int((track + 1) in first_row and (track + 1) in winners),
            )
        )
    return MatrixPayload(
        order_index=job.order_index,
        hist_back=job.hist_back,
        matrix_size=job.matrix_size,
        max_nums=job.max_nums,
        win_track=win_track,
        repeated_track=repeated_track,
        occurrences=occurrences,
        track_stats=track_stats,
        calc_time=float(core.calc_time),
    )


def compute_payloads(jobs: Sequence[PackageJob]) -> list[MatrixPayload]:
    """Compute a chunk of jobs in the current process."""
    return [compute_payload(job) for job in jobs]


def build_jobs(
    order_indices: Iterable[int],
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    max_nums: int,
    *,
    deep_mode: int = 0,
    stride: int = 1,
    rows: int | None = None,
) -> list[PackageJob]:
    """Build the matrix windows of a package in collection order.

    The depth runs from ``hist_from`` towards ``hist_to`` in either direction
    with ``stride``, exactly like the sequential collector, and stops at
    ``rows - matrix_size - 1`` so the winner row stays inside the archive.
    """
    stride = max(1, int(stride))
    matrix_size = int(matrix_size)
    if matrix_size < 2:
        return []
    step = -1 if hist_from >= hist_to else 1
    max_hist_back = None if rows is None else int(rows) - matrix_size - 1
    jobs = []
    for order_index in order_indices:
        for hist_back in range(hist_from, hist_to + step, step * stride):
            if hist_back < 0:
                continue
            if max_hist_back is not None and hist_back > max_hist_back:
                continue
            jobs.append(
                PackageJob(
                    order_index=int(order_index),
                    hist_back=int(hist_back),
                    matrix_size=matrix_size,
                    max_nums=int(max_nums),
                    deep_mode=int(deep_mode),
                )
            )
    return jobs


def group_targets(
    data: np.ndarray,
    payloads: Sequence[MatrixPayload],
    orders: int,
) -> list[dict]:
    """Whole-row targets of a group package: horizon equals the row width.

    One row of the archive is a batch of ``orders`` events, so the next row is
    ``orders`` events ahead and its whole set of tracks is the target.
    """
    rows = []
    for payload in payloads:
        row = int(payload.hist_back) - 1
        if not 0 <= row < data.shape[0]:
            continue
        rows.append(
            {
                "order_index": config.ALL_ORDERS,
                "hist_back": int(payload.hist_back),
                "horizon": int(orders),
                "tracks": sorted({int(value) for value in data[row, :]}),
            }
        )
    return rows


def _chunk(jobs: Sequence[PackageJob], parts: int) -> list[list[PackageJob]]:
    size = max(1, (len(jobs) + parts - 1) // parts)
    return [list(jobs[start: start + size]) for start in range(0, len(jobs), size)]


def _run_jobs(
    data: np.ndarray,
    jobs: Sequence[PackageJob],
    workers: int,
) -> list[MatrixPayload]:
    if not jobs:
        return []
    if workers <= 1:
        _init_worker(data)
        return compute_payloads(jobs)

    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork") if "fork" in methods else None
    chunks = _chunk(jobs, workers * 2)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(data,),
    ) as pool:
        results = list(pool.map(compute_payloads, chunks))
    return [payload for chunk in results for payload in chunk]


def collect_package(
    data: np.ndarray,
    archive: str,
    order_indices: Iterable[int],
    hist_from: int,
    hist_to: int,
    matrix_size: int,
    store: MarkerStore,
    *,
    workers: int | None = None,
    sorted_flag: bool = False,
    deep_mode: int = 0,
    stride: int = 1,
    orders: int | None = None,
    bulk: bool = True,
) -> list[PackageRun]:
    """Collect a package of matrices in parallel and write it with one writer.

    Every worker computes its windows without touching the database and returns
    marker keys; the parent resolves the keys and inserts all matrices of an
    order in one transaction.  ``duration_sec`` of a run is the summed compute
    time of its matrices plus the write time, so parallel runs stay additive in
    ``run_stats``.
    """
    digest = archive_digest(data)
    if sorted_flag:
        data = ld.apply_sort(data, True)
    rows = int(data.shape[0])
    order_indices = [int(index) for index in order_indices]
    for order_index in order_indices:
        if order_index != config.ALL_ORDERS and not 0 <= order_index < data.shape[1]:
            raise ValueError(
                f"Ордер {order_index + 1} вне диапазона 1..{data.shape[1]}"
            )
    matrix_size = int(matrix_size)
    max_nums = int(data.max())
    orders = int(orders or data.shape[1])
    stride = max(1, int(stride))
    jobs = build_jobs(
        order_indices,
        hist_from,
        hist_to,
        matrix_size,
        max_nums,
        deep_mode=deep_mode,
        stride=stride,
        rows=rows,
    )
    workers = max(1, int(workers or os.cpu_count() or 1))
    workers = min(workers, max(1, len(jobs)))

    run_ids = {
        order_index: store.start_run(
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
        for order_index in order_indices
    }

    payloads = _run_jobs(data, jobs, workers)
    by_order: dict[int, list[MatrixPayload]] = {index: [] for index in order_indices}
    for payload in payloads:
        by_order[payload.order_index].append(payload)

    runs = []
    for order_index in order_indices:
        chunk = by_order[order_index]
        write_start = time.perf_counter()
        saved = store.save_payloads(
            chunk,
            archive=archive,
            archive_hash=digest,
            order_index=order_index,
            run_id=run_ids[order_index],
            sorted_flag=sorted_flag,
            deep_mode=deep_mode,
            orders=orders,
            bulk=bulk,
        )
        if order_index == config.ALL_ORDERS:
            store.save_group_targets(
                run_ids[order_index],
                group_targets(data, chunk, orders),
            )
        duration = sum(payload.calc_time for payload in chunk)
        duration += time.perf_counter() - write_start
        store.finish_run(run_ids[order_index], saved, duration)
        runs.append(
            PackageRun(
                run_id=run_ids[order_index],
                order_index=order_index,
                matrices_saved=saved,
                duration_sec=duration,
            )
        )
    return runs
