from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "csv_data"
DEFAULT_CSV = CSV_DIR / "4x20.csv"
DATA_DIR = BASE_DIR / "data"
TRAJECTORY_DB = Path(os.getenv("TRAJECTORY_DB_PATH", DATA_DIR / "trajectory.db"))
MARKERS_DB = Path(os.getenv("MARKERS_DB_PATH", DATA_DIR / "markers.db"))
BLIND_DB = Path(os.getenv("BLIND_DB_PATH", DATA_DIR / "blind.db"))

APP_DEBUG = os.getenv("APP_DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8050"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "16"))

STARTUP_ORDER = 0
STARTUP_HIST_BACK = 0
STARTUP_MATRIX_SIZE = 240
STARTUP_DEEP = 0
STARTUP_DEEP_MODE = 0
STARTUP_SORTED = False
STARTUP_GROUP = False

# Групповой режим: окно всех ордеров строки, отдельно от ордеров 0..N-1.
ALL_ORDERS = -1

STARTUP_WINDOW = 240
WINDOW_CHOICES = (60, 120, 240)

# ── Пакет матриц (этап 1) ────────────────────────────────────────────────────
# Длина 240 определена самым редким разрывом архива (221) плюс запас.
PACK_MATRIX_SIZE = 240
PACK_STRIDE = 240
PACK_HIST_FROM = 1
PACK_HIST_TO = 6721  # 1 + 28 * 240, последняя матрица покрывает 6721..6960

# ── Детектор кластеров (этап 2) ──────────────────────────────────────────────
# Значения фиксируются до первого прогона и не подбираются после результата.
CLUSTER_BASE_WINDOW = 29
CLUSTER_EXCESS_PP = 5.0
CLUSTER_MIN_DURATION = 3

# ── Временный кластер кандидатов и метрика (этапы 3–4) ───────────────────────
HOMO_MAXIMA = 11
HOMO_TOP_K = 11

# ── Суррогаты (этап 5) ───────────────────────────────────────────────────────
SURROGATE_BLOCK = 240
SURROGATE_RUNS = 200
