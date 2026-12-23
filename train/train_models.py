"""Train chronological, API-compatible multi-horizon reservoir forecasts (v4).

Run from the repository root: ``python train/train_models.py``.

Architecture & training redesign over v3:
  1. Single shared-trunk multi-horizon ``ReservoirLSTM`` (4x fewer deployed
     models: 9 LSTMs instead of 36 independent horizon LSTMs) — natively
     supported by ``backend/services/forecast_service.py`` with zero API changes.
  2. Curated clean hydrological feature set (``CORE_HYDRO_FEATURES``, 26 cols),
     dropping unit-shifted cumulative flows, zero-to-nonzero jump columns,
     corrupted ``Live Above Cill`` / level spikes, constant columns, and exact
     collinear duplicates.
  3. Physics-preserving clipped scaling ``Pipeline`` (storage normalized by live
     capacity, calendar features unscaled, flows/rain standardized and clipped
     to ``[-8, 8]``). Uses only standard scikit-learn + ``np.clip`` so
     unmodified ``ForecastService`` loads and runs it directly.
  4. Strictly causal calendar-bucketed Global Multi-Dam Pretraining across all
     reservoirs (never exceeding any bucket cutoff or any dam's dev cutoff, so
     zero future or test leakage).
  5. Per-dam adaptive mode selection on rolling-origin OOF CV: compares
     ``global_pretrained_ft`` (with epoch-0 zero-shot eligible) against
     ``per_dam_shared`` (from scratch) and deploys whichever scores higher on
     dev OOF CV. The final 15% chronological holdout is strictly reporting-only.

Env vars: SEED (default 42), N_SEEDS (default 1), LOG_EVERY (default 10),
HEARTBEAT_SEC (default 30; 0 disables).
"""

from __future__ import annotations

import copy
import csv
import glob
import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch import nn

# Make prints show up immediately in PowerShell / VS Code terminals.
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

_T0 = time.time()
_STATE = {"dam": "-", "stage": "starting"}


def _log(message: str) -> None:
    elapsed = int(time.time() - _T0)
    print(f"[{elapsed // 60:02d}:{elapsed % 60:02d}] {message}", flush=True)


def _stage(message: str) -> None:
    _STATE["stage"] = message
    _log(f"  > {message}")


def _start_heartbeat(period: int) -> None:
    if period <= 0:
        return

    def beat() -> None:
        while True:
            time.sleep(period)
            _log(f"  ... still running | dam={_STATE['dam']} | {_STATE['stage']}")

    threading.Thread(target=beat, daemon=True).start()


_log("starting: importing backend...")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.models import DAM_METADATA, FEATURES_DIR, IMD_DIR, MODELS_DIR, ReservoirLSTM

_log("backend imported")

HORIZONS = (1, 7, 14, 30)
SEQUENCE_LENGTH = 14  # Must match ForecastService and prediction/predict.py.
MODEL_ARCH_NAME = "shared_horizon_lstm_v2"

# --- Curated clean hydrological features (26 cols) --------------------------
CORE_HYDRO_FEATURES = (
    "Current_Storage_TMC",
    "Inflow (Cusecs)",
    "Outflow to River (Cusecs)",
    "Canal Withdrawal (Cusecs)",
    "RAINFALL",
    "sin_doy",
    "cos_doy",
    "is_monsoon",
    "storage_lag_1",
    "storage_lag_2",
    "storage_lag_7",
    "storage_lag_14",
    "storage_lag_30",
    "inflow_lag_1",
    "outflow_lag_1",
    "inflow_lag_7",
    "outflow_lag_7",
    "inflow_lag_14",
    "outflow_lag_14",
    "inflow_roll_mean_3d",
    "inflow_roll_mean_7d",
    "inflow_roll_mean_14d",
    "rain_roll_mean_3d",
    "rain_roll_mean_7d",
    "rain_roll_mean_14d",
    "rain_roll_mean_30d",
)
STORAGE_FRACTION_COLS = frozenset({
    "Current_Storage_TMC",
    "storage_lag_1",
    "storage_lag_2",
    "storage_lag_7",
    "storage_lag_14",
    "storage_lag_30",
})
CALENDAR_IDENTITY_COLS = frozenset({"sin_doy", "cos_doy", "is_monsoon"})
INPUT_CLIP_BOUND = 8.0

# --- Splits -----------------------------------------------------------------
FOLD_EDGES = (0.55, 0.65, 0.75, 0.85)
DEV_FRACTION = FOLD_EDGES[-1]
EARLY_STOP_TAIL = 0.15
MAX_LABEL_DATE_TOLERANCE_DAYS = 1
MAX_WINDOW_SPAN_DAYS = 45

MIN_FIT_ORIGINS = 40
MIN_STOP_ORIGINS = 10
MIN_VAL_ORIGINS = 10
MIN_DEPLOY_ORIGINS = 30
MIN_TEST_ORIGINS = 12
DEFAULT_EPOCHS_NO_CV = 20

# --- Baselines --------------------------------------------------------------
TREND_LOOKBACK_DAYS = 30
TREND_MAX_OBSERVATION_GAP_DAYS = 90
TREND_SHRINK = 0.25
SEASONAL_LAGS_YEARS = (1, 2, 3)
SEASONAL_TOLERANCE_DAYS = 14

# --- Promotion gate ---------------------------------------------------------
MIN_SKILL_PCT = 2.0
FOLD_WIN_FRACTION = 2 / 3
N_BOOT = 1000
MIN_BOOT_BLOCKS = 8
SHRINK_GRID = (1.0, 0.85, 0.7, 0.5, 0.3)
MIN_GLOBAL_MODEL_OOF_DAYS = 180
MIN_SCRATCH_MODEL_OOF_DAYS = 365

# --- Optimisation -----------------------------------------------------------
GLOBAL_BUCKET_SPAN_DAYS = 365
GLOBAL_STOP_FRACTION = 0.12
GLOBAL_MAX_EPOCHS = 55
GLOBAL_PATIENCE = 12
GLOBAL_BATCH_SIZE = 256
GLOBAL_LR = 1.2e-3
GLOBAL_WEIGHT_DECAY = 2e-3
GLOBAL_NOISE_STD = 0.05

FT_MAX_EPOCHS = 40
FT_PATIENCE = 10
FT_BATCH_SIZE = 128
FT_LR = 4e-4
FT_WEIGHT_DECAY = 2e-3
FT_NOISE_STD = 0.06

SCRATCH_MAX_EPOCHS = 70
SCRATCH_PATIENCE = 14
SCRATCH_BATCH_SIZE = 128
SCRATCH_LR = 1e-3
SCRATCH_WEIGHT_DECAY = 2e-3
SCRATCH_NOISE_STD = 0.07

HIDDEN_DIM = 64
NUM_LAYERS = 2

SEED = int(os.environ.get("SEED", 42))
N_SEEDS = max(1, int(os.environ.get("N_SEEDS", 1)))
SEED_STRIDE = 7919

# --- Logging ----------------------------------------------------------------
LOG_EVERY = max(1, int(os.environ.get("LOG_EVERY", 10)))
HEARTBEAT_SEC = int(os.environ.get("HEARTBEAT_SEC", 30))

EVALUATION_FIELDS = (
    "dam_name", "horizon_days", "rmse_tmc", "mae_tmc", "nse", "r2",
    "persistence_rmse_tmc", "persistence_mae_tmc", "selected_strategy",
    "mae_skill_pct", "rmse_skill_pct", "n_test_origins",
    "validation_coverage_days", "validation_start", "validation_end",
    "test_coverage_days", "test_start", "test_end", "test_diagnostics",
)


# =============================================================================
# Data prep
# =============================================================================
def _seed_for_dam(dam_id: str) -> int:
    """Stable per-dam seed without relying on Python's salted hash."""
    return SEED + sum((index + 1) * ord(char) for index, char in enumerate(dam_id))


def _select_clean_features(frame: pd.DataFrame, warmup_rows: int) -> list[str]:
    """Select finite columns from the curated hydrological feature set."""
    if "Current_Storage_TMC" not in frame.columns:
        raise ValueError("required numeric input Current_Storage_TMC is missing or incomplete")
    if warmup_rows >= len(frame):
        raise ValueError("no complete numeric feature columns are available")

    selected: list[str] = []
    missing: list[str] = []
    for column in CORE_HYDRO_FEATURES:
        if column not in frame.columns:
            missing.append(column)
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        usable = values.iloc[warmup_rows:].to_numpy(dtype=float)
        if values.notna().sum() == 0 or not np.isfinite(usable).all():
            missing.append(column)
            continue
        frame[column] = values
        selected.append(column)

    if "Current_Storage_TMC" not in selected:
        raise ValueError("required numeric input Current_Storage_TMC is missing or incomplete")
    if missing:
        _log(f"  WARN: dropped unavailable/non-finite curated feature(s): {missing}")
    if not selected:
        raise ValueError("no complete numeric feature columns are available")
    return selected


def _match_future_observations(frame: pd.DataFrame, storage_column: str) -> pd.DataFrame:
    """Add future storage labels matched within one day after the calendar target."""
    observations = frame.loc[frame[storage_column].notna(), ["Date", storage_column]].copy()
    observations = observations.rename(columns={
        "Date": "_observed_date",
        storage_column: "_observed_storage",
    }).sort_values("_observed_date")

    labeled = frame.copy()
    origin_rows = np.arange(len(frame), dtype=int)
    tolerance = pd.Timedelta(days=MAX_LABEL_DATE_TOLERANCE_DAYS)
    for horizon in HORIZONS:
        query = pd.DataFrame({
            "_origin_row": origin_rows,
            "_wanted_date": frame["Date"] + pd.Timedelta(days=horizon),
        }).sort_values("_wanted_date")
        matched = pd.merge_asof(
            query,
            observations,
            left_on="_wanted_date",
            right_on="_observed_date",
            direction="forward",
            tolerance=tolerance,
        ).set_index("_origin_row").reindex(origin_rows)
        target_storage = matched["_observed_storage"].to_numpy(dtype=float)
        target_date = pd.to_datetime(matched["_observed_date"]).to_numpy()
        labeled[f"_target_storage_t_plus_{horizon}"] = target_storage
        labeled[f"_target_date_t_plus_{horizon}"] = target_date
        labeled[f"target_delta_t_plus_{horizon}"] = target_storage - labeled[storage_column].to_numpy(dtype=float)
    return labeled


def _prepare_dam(feature_path: str | Path, sequence_length: int) -> tuple[str, pd.DataFrame, list[str]]:
    dam_id = Path(feature_path).name.removesuffix("_features.csv")
    if dam_id not in DAM_METADATA:
        raise ValueError(f"{dam_id}: no matching reservoir entry in backend.models.DAM_METADATA")

    frame = pd.read_csv(feature_path)
    if "Date" not in frame.columns:
        raise ValueError("feature CSV must contain a Date column")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    if "Current_Storage_TMC" in frame:
        frame["Current_Storage_TMC"] = pd.to_numeric(frame["Current_Storage_TMC"], errors="coerce")
    if ("Current_Storage_TMC" not in frame or not frame["Current_Storage_TMC"].notna().any()) and "Reservoir Level (ft)" in frame:
        raise ValueError(
            "level-only feature data; training a TMC forecast needs measured storage values "
            "or a verified KRS level-to-storage curve"
        )
    if "Current_Storage_TMC" not in frame:
        raise ValueError("required numeric input Current_Storage_TMC is missing or incomplete")
    finite_storage = np.isfinite(frame["Current_Storage_TMC"].to_numpy(dtype=float))
    frame = (
        frame.loc[frame["Date"].notna() & finite_storage]
        .sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ValueError("feature CSV has no dated storage observations")

    source_path = Path(IMD_DIR) / f"{dam_id}_dam_ready.csv"
    if source_path.exists():
        source_dates = pd.to_datetime(pd.read_csv(source_path, usecols=["Date"])["Date"], errors="coerce")
        source_latest = source_dates.max()
        if pd.isna(source_latest) or frame["Date"].iloc[-1] > source_latest:
            raise ValueError("feature data is newer than the cleaned source observations; rebuild features first")

    labeled = _match_future_observations(frame, "Current_Storage_TMC")
    warmup_rows = min(max(30, sequence_length), max(0, len(labeled) - sequence_length))
    features = _select_clean_features(labeled, warmup_rows)
    if len(labeled) < max(120, sequence_length + max(HORIZONS)):
        raise ValueError(f"only {len(labeled)} dated storage rows; at least 120 are required")
    return dam_id, labeled, features


# =============================================================================
# Origins / segments
# =============================================================================
def _label_complete(frame: pd.DataFrame, cutoff: pd.Timestamp) -> np.ndarray:
    """True where every horizon has a matched label dated on/before ``cutoff``."""
    ok = np.ones(len(frame), dtype=bool)
    cut = cutoff.to_datetime64()
    for horizon in HORIZONS:
        value = frame[f"_target_storage_t_plus_{horizon}"].to_numpy(dtype=float)
        date = frame[f"_target_date_t_plus_{horizon}"].to_numpy(dtype="datetime64[ns]")
        ok &= np.isfinite(value) & ~np.isnat(date) & (date <= cut)
    return ok


def _window_ok(frame: pd.DataFrame, sequence_length: int) -> np.ndarray:
    """False where the last ``sequence_length`` rows span more than MAX_WINDOW_SPAN_DAYS."""
    days = frame["Date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    span = np.full(len(days), 10 ** 9, dtype=np.int64)
    span[sequence_length - 1:] = days[sequence_length - 1:] - days[:len(days) - sequence_length + 1]
    return span <= MAX_WINDOW_SPAN_DAYS


def _build_segments(frame: pd.DataFrame, sequence_length: int, warmup_rows: int) -> dict[str, Any]:
    """CV folds + deployment + test origins, all purged against their own cutoffs."""
    n = len(frame)
    dates = frame["Date"]
    rows = np.arange(n)
    first_row = warmup_rows + sequence_length - 1
    dev_end = int(n * DEV_FRACTION)
    if not 0 < first_row < dev_end < n:
        raise ValueError("not enough dated rows for development + test segments")
    window_ok = _window_ok(frame, sequence_length)

    def pick(lo: int, hi: int, cutoff: pd.Timestamp, train: bool = False) -> np.ndarray:
        mask = _label_complete(frame, cutoff) & (rows >= max(lo, first_row)) & (rows < hi)
        origins = np.flatnonzero(mask)
        if train:
            filtered = origins[window_ok[origins]]
            if len(filtered) >= 0.5 * len(origins):
                origins = filtered
        return origins

    dev_cutoff = dates.iloc[dev_end - 1]
    folds: list[dict[str, Any]] = []
    for k in range(len(FOLD_EDGES) - 1):
        fit_end = int(n * FOLD_EDGES[k])
        val_end = int(n * FOLD_EDGES[k + 1])
        stop_start = int(fit_end * (1.0 - EARLY_STOP_TAIL))
        fold = {
            "stop_start": stop_start,
            "stop_cutoff": dates.iloc[stop_start - 1],
            "fit_end": fit_end,
            "fit_cutoff": dates.iloc[fit_end - 1],
            "fit": pick(0, stop_start, dates.iloc[stop_start - 1], train=True),
            "stop": pick(stop_start, fit_end, dates.iloc[fit_end - 1]),
            "val": pick(fit_end, val_end, dev_cutoff),
        }
        if (
            len(fold["fit"]) >= MIN_FIT_ORIGINS
            and len(fold["stop"]) >= MIN_STOP_ORIGINS
            and len(fold["val"]) >= MIN_VAL_ORIGINS
        ):
            folds.append(fold)

    deployment = pick(0, dev_end, dev_cutoff, train=True)
    test = pick(dev_end, n, dates.iloc[-1])
    if len(deployment) < MIN_DEPLOY_ORIGINS:
        raise ValueError(f"deployment_train={len(deployment)} origins (<{MIN_DEPLOY_ORIGINS})")
    if len(test) < MIN_TEST_ORIGINS:
        raise ValueError(f"test={len(test)} origins (<{MIN_TEST_ORIGINS})")
    return {
        "folds": folds,
        "deployment": deployment,
        "test": test,
        "dev_end": dev_end,
        "dev_cutoff": dev_cutoff,
    }


def _coverage(frame: pd.DataFrame, origins: np.ndarray) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    start, end = frame.loc[origins[0], "Date"], frame.loc[origins[-1], "Date"]
    return start, end, int((end - start).days + 1)


# =============================================================================
# Features / scaling / targets / baselines
# =============================================================================
def _make_sequences(values: np.ndarray, origins: np.ndarray, sequence_length: int) -> np.ndarray:
    return np.stack([values[i - sequence_length + 1:i + 1] for i in origins]).astype(np.float32)


def _target_matrix(frame: pd.DataFrame, origins: np.ndarray, target_kind: str) -> np.ndarray:
    prefix = "_target_storage_t_plus_" if target_kind == "storage" else "target_delta_t_plus_"
    return frame.loc[origins, [f"{prefix}{h}" for h in HORIZONS]].to_numpy(dtype=float)


def _fit_preprocessing(
    raw: np.ndarray,
    columns: list[str],
    warmup_rows: int,
    end_row: int,
    capacity: float,
) -> tuple[np.ndarray, Pipeline, np.ndarray]:
    """Median-impute + physics-preserving StandardScaler + clip Pipeline fitted on [warmup, end_row)."""
    sample = raw[warmup_rows:end_row]
    fills = np.array([
        float(np.median(col[np.isfinite(col)])) if np.isfinite(col).any() else 0.0
        for col in sample.T
    ])
    filled = np.where(np.isfinite(raw), raw, fills)
    fit_df = pd.DataFrame(filled[warmup_rows:end_row], columns=columns)

    scaler = StandardScaler().fit(fit_df)
    for i, col in enumerate(columns):
        if col in STORAGE_FRACTION_COLS:
            scaler.mean_[i] = 0.0
            scaler.scale_[i] = capacity
            scaler.var_[i] = capacity * capacity
        elif col in CALENDAR_IDENTITY_COLS:
            scaler.mean_[i] = 0.0
            scaler.scale_[i] = 1.0
            scaler.var_[i] = 1.0

    pipeline = Pipeline([
        ("scale", scaler),
        ("clip", FunctionTransformer(np.clip, kw_args={"a_min": -INPUT_CLIP_BOUND, "a_max": INPUT_CLIP_BOUND})),
    ])
    # Fit clip step via sklearn's Pipeline API (no-op fit on FunctionTransformer) while preserving feature_names_in_.
    pipeline.named_steps["clip"].fit(scaler.transform(fit_df))
    # Verify ForecastService contract: feature_names_in_ exists & matches columns.
    if list(pipeline.feature_names_in_) != list(columns):
        raise RuntimeError("scaler_x Pipeline feature_names_in_ mismatch")

    full_df = pd.DataFrame(filled, columns=columns)
    scaled = pipeline.transform(full_df).astype(np.float32)
    if scaled.shape[1] != len(columns) or not np.isfinite(scaled).all():
        raise RuntimeError("scaler_x Pipeline produced invalid output shape or non-finite values")
    return fills, pipeline, scaled


def _recent_trend_deltas(frame: pd.DataFrame, origins: np.ndarray) -> np.ndarray:
    """Mirror ForecastService's conservative 30-day storage trend baseline."""
    dates = frame["Date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)
    previous = np.searchsorted(dates, dates[origins] - TREND_LOOKBACK_DAYS, side="right") - 1
    elapsed = np.zeros(len(origins), dtype=float)
    valid = previous >= 0
    elapsed[valid] = dates[origins[valid]] - dates[previous[valid]]
    valid &= (elapsed >= 14) & (elapsed <= TREND_MAX_OBSERVATION_GAP_DAYS)
    valid &= np.isfinite(storage[np.maximum(previous, 0)])
    slope = np.zeros(len(origins), dtype=float)
    slope[valid] = (storage[origins[valid]] - storage[previous[valid]]) / elapsed[valid]
    return np.column_stack([slope * horizon * TREND_SHRINK for horizon in HORIZONS])


def _seasonal_storage(frame: pd.DataFrame, origins: np.ndarray) -> np.ndarray:
    """Median storage near the same calendar date in prior years, past data only."""
    dates = pd.DatetimeIndex(frame["Date"])
    storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)
    result = np.empty((len(origins), len(HORIZONS)), dtype=float)
    for row, origin in enumerate(origins):
        as_of = dates[origin]
        for col, horizon in enumerate(HORIZONS):
            target = as_of + pd.Timedelta(days=horizon)
            matches = []
            for years in SEASONAL_LAGS_YEARS:
                anchor = target - pd.DateOffset(years=years)
                left = dates.searchsorted(anchor - pd.Timedelta(days=SEASONAL_TOLERANCE_DAYS), side="left")
                right = dates.searchsorted(anchor + pd.Timedelta(days=SEASONAL_TOLERANCE_DAYS), side="right")
                candidates = np.arange(left, min(right, origin + 1), dtype=int)
                if len(candidates):
                    best = candidates[np.argmin(np.abs((dates[candidates] - anchor).days))]
                    if np.isfinite(storage[best]):
                        matches.append(storage[best])
            result[row, col] = float(np.median(matches)) if matches else storage[origin]
    return result


# =============================================================================
# Model helpers
# =============================================================================
def _predict_deltas(
    model: nn.Module,
    sequences: np.ndarray,
    scaler_y: StandardScaler,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        scaled = model(torch.as_tensor(sequences, dtype=torch.float32, device=device)).cpu().numpy()
    return scaler_y.inverse_transform(scaled)


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _mean_horizon_skill_pct(actual: np.ndarray, pred: np.ndarray, anchor: np.ndarray, capacity: float) -> float:
    persistence = np.clip(anchor, 0.0, capacity)
    skills = []
    for i in range(len(HORIZONS)):
        base = _mae(actual[:, i], persistence)
        if base <= 1e-9:
            continue
        skills.append((1.0 - _mae(actual[:, i], pred[:, i]) / base) * 100.0)
    return float(np.mean(skills)) if skills else 0.0


def _dam_scaler_y_from_global(sc_y_global: StandardScaler, capacity: float) -> StandardScaler:
    """Clone global fractional-delta scaler and scale to dam TMC delta units."""
    sc = copy.deepcopy(sc_y_global)
    sc.scale_ = sc_y_global.scale_ * capacity
    sc.mean_ = sc_y_global.mean_ * capacity
    sc.var_ = (sc.scale_) ** 2
    return sc


# =============================================================================
# Stage 1: Strictly causal calendar-bucketed Global Multi-Dam Pretraining
# =============================================================================
def _compute_global_buckets(dam_registry: dict[str, dict[str, Any]]) -> list[pd.Timestamp]:
    """Cluster all fold stop_cutoffs and dev_cutoffs into causal buckets.

    Each bucket is anchored at the earliest date in its cluster so every
    target cutoff ``c`` satisfies ``max(b for b in buckets if b <= c)``.
    """
    all_cuts = sorted({
        *(fold["stop_cutoff"] for info in dam_registry.values() for fold in info["seg"]["folds"]),
        *(info["seg"]["dev_cutoff"] for info in dam_registry.values()),
    })
    if not all_cuts:
        return []
    buckets: list[pd.Timestamp] = [all_cuts[0]]
    for cut in all_cuts[1:]:
        if (cut - buckets[-1]).days > GLOBAL_BUCKET_SPAN_DAYS:
            buckets.append(cut)
    return buckets


def _collect_causal_global_pool(
    dam_registry: dict[str, dict[str, Any]],
    bucket_cutoff: pd.Timestamp,
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, dict[str, int]]:
    """Build pooled global fit/stop datasets using strictly data <= min(bucket_cutoff, dev_cutoff)."""
    x_tr_list: list[np.ndarray] = []
    y_tr_list: list[np.ndarray] = []
    x_st_list: list[np.ndarray] = []
    y_st_list: list[np.ndarray] = []
    per_dam_counts: dict[str, int] = {}

    for dam_id, info in sorted(dam_registry.items()):
        frame = info["frame"]
        warmup = info["warmup_rows"]
        cols = info["feature_columns"]
        cap = info["capacity"]
        dev_cut = info["seg"]["dev_cutoff"]
        eff_cut = min(bucket_cutoff, dev_cut)

        dates = frame["Date"]
        end_idx = int(dates.searchsorted(eff_cut, side="right"))
        if end_idx <= warmup + sequence_length + 60:
            continue

        stop_idx = warmup + int((end_idx - warmup) * (1.0 - GLOBAL_STOP_FRACTION))
        stop_cut = dates.iloc[stop_idx - 1]
        raw = frame[cols].to_numpy(dtype=float)
        _, _, scaled = _fit_preprocessing(raw, cols, warmup, stop_idx, cap)

        first_row = warmup + sequence_length - 1
        rows = np.arange(len(frame))
        window_ok = _window_ok(frame, sequence_length)

        tr_orig = np.flatnonzero(_label_complete(frame, stop_cut) & (rows >= first_row) & (rows < stop_idx))
        tr_filtered = tr_orig[window_ok[tr_orig]]
        if len(tr_filtered) >= 0.5 * len(tr_orig):
            tr_orig = tr_filtered

        st_orig = np.flatnonzero(
            _label_complete(frame, eff_cut) & (rows >= max(stop_idx, first_row)) & (rows < end_idx)
        )
        if len(tr_orig) >= MIN_FIT_ORIGINS:
            x_tr_list.append(_make_sequences(scaled, tr_orig, sequence_length))
            y_tr_list.append((_target_matrix(frame, tr_orig, "delta") / cap).astype(np.float32))
            per_dam_counts[dam_id] = len(tr_orig)
        if len(st_orig) >= MIN_STOP_ORIGINS:
            x_st_list.append(_make_sequences(scaled, st_orig, sequence_length))
            y_st_list.append((_target_matrix(frame, st_orig, "delta") / cap).astype(np.float32))

    if not x_tr_list:
        raise RuntimeError(f"Global bucket <= {bucket_cutoff.strftime('%Y-%m-%d')} has no eligible training origins")

    x_tr = np.concatenate(x_tr_list, axis=0)
    y_tr_frac = np.vstack(y_tr_list)
    sc_y_global = StandardScaler().fit(y_tr_frac)
    y_tr_s = sc_y_global.transform(y_tr_frac).astype(np.float32)

    if x_st_list:
        x_st = np.concatenate(x_st_list, axis=0)
        y_st_s = sc_y_global.transform(np.vstack(y_st_list)).astype(np.float32)
    else:
        x_st = np.empty((0, sequence_length, x_tr.shape[-1]), dtype=np.float32)
        y_st_s = np.empty((0, len(HORIZONS)), dtype=np.float32)

    return x_tr, y_tr_s, x_st, y_st_s, sc_y_global, per_dam_counts


def _train_global_backbone(
    x_tr: np.ndarray,
    y_tr_s: np.ndarray,
    x_st: np.ndarray,
    y_st_s: np.ndarray,
    seed: int,
    device: torch.device,
    tag: str,
) -> tuple[dict[str, torch.Tensor], int, float]:
    """Train one global multi-horizon ReservoirLSTM on pooled capacity-normalized dams."""
    torch.manual_seed(seed)
    model = ReservoirLSTM(
        input_dim=x_tr.shape[-1],
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        output_dim=len(HORIZONS),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=GLOBAL_LR, weight_decay=GLOBAL_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=GLOBAL_MAX_EPOCHS, eta_min=GLOBAL_LR * 0.1
    )
    loss_fn = nn.L1Loss()

    x_gpu = torch.from_numpy(x_tr).to(device)
    y_gpu = torch.from_numpy(y_tr_s).to(device)
    has_stop = len(x_st) > 0
    xs_gpu = torch.from_numpy(x_st).to(device) if has_stop else None
    ys_gpu = torch.from_numpy(y_st_s).to(device) if has_stop else None

    n_samples = len(x_tr)
    batch_size = min(GLOBAL_BATCH_SIZE, n_samples)
    gen = torch.Generator(device=device).manual_seed(seed)

    best_loss, best_ep, stale = float("inf"), 0, 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for epoch in range(1, GLOBAL_MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device, generator=gen)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            bx = x_gpu[idx] + GLOBAL_NOISE_STD * torch.randn_like(x_gpu[idx])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), y_gpu[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"{tag}: non-finite training loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if not has_stop:
            best_ep = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            continue

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xs_gpu), ys_gpu).item())
        if not np.isfinite(val_loss):
            raise RuntimeError(f"{tag}: non-finite validation loss at epoch {epoch}")
        if val_loss < best_loss - 1e-5:
            best_loss, best_ep, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        if epoch == 1 or epoch % LOG_EVERY == 0:
            _log(f"    {tag} epoch {epoch:2d}/{GLOBAL_MAX_EPOCHS} | stop-L1 {val_loss:.4f} | best {best_loss:.4f} @ {best_ep} ({time.time() - t0:.1f}s)")
        if stale >= GLOBAL_PATIENCE:
            break

    return best_state, best_ep, best_loss


# =============================================================================
# Stage 2: Single-dam ReservoirLSTM fitting (global fine-tune or scratch)
# =============================================================================
def _fit_shared_lstm(
    x_fit: np.ndarray,
    y_fit_s: np.ndarray,
    scaler_y_dam: StandardScaler,
    seed: int,
    device: torch.device,
    capacity: float,
    *,
    init_state: dict[str, torch.Tensor] | None,
    lr: float,
    weight_decay: float,
    noise_std: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    stop: dict[str, np.ndarray] | None = None,
    fixed_epochs: int | None = None,
) -> tuple[nn.Module, int]:
    """Fit one shared 4-horizon ReservoirLSTM.

    When ``init_state`` is provided and ``stop`` is given, epoch 0 (zero-shot
    global backbone) is scored first so fine-tuning can keep 0 epochs if extra
    updates hurt the stop split.
    """
    torch.manual_seed(seed)
    model = ReservoirLSTM(
        input_dim=x_fit.shape[-1],
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        output_dim=len(HORIZONS),
    ).to(device)
    if init_state is not None:
        model.load_state_dict(copy.deepcopy(init_state))

    # Zero-shot deployment refit path (deploy_epochs == 0 with global init).
    if stop is None and fixed_epochs == 0:
        if init_state is None:
            raise ValueError("fixed_epochs=0 requires an init_state")
        return model, 0

    n_epochs = max_epochs if stop is not None else int(fixed_epochs)
    t_max = max_epochs  # Keep identical LR schedule between CV early-stop and deploy refit.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=lr * 0.1)
    loss_fn = nn.L1Loss()

    x_gpu = torch.from_numpy(x_fit).to(device)
    y_gpu = torch.from_numpy(y_fit_s).to(device)
    n_samples = len(x_fit)
    eff_bs = min(batch_size, n_samples)
    gen = torch.Generator(device=device).manual_seed(seed)

    best_score, best_ep, stale = -float("inf"), 0, 0
    best_state: dict[str, torch.Tensor] | None = None
    xs_gpu = None
    if stop is not None:
        xs_gpu = torch.as_tensor(stop["x"], dtype=torch.float32, device=device)
        if init_state is not None:
            model.eval()
            with torch.no_grad():
                delta0 = scaler_y_dam.inverse_transform(model(xs_gpu).cpu().numpy())
            pred0 = np.clip(stop["anchor"][:, None] + delta0, 0.0, capacity)
            best_score = _mean_horizon_skill_pct(stop["actual"], pred0, stop["anchor"], capacity)
            best_ep = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device, generator=gen)
        for start in range(0, n_samples, eff_bs):
            idx = perm[start:start + eff_bs]
            bx = x_gpu[idx] + noise_std * torch.randn_like(x_gpu[idx])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), y_gpu[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss during dam fit at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if stop is None:
            continue

        model.eval()
        with torch.no_grad():
            delta = scaler_y_dam.inverse_transform(model(xs_gpu).cpu().numpy())
        pred = np.clip(stop["anchor"][:, None] + delta, 0.0, capacity)
        score = _mean_horizon_skill_pct(stop["actual"], pred, stop["anchor"], capacity)
        if score > best_score + 1e-4:
            best_score, best_ep, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break

    if stop is not None and best_state is not None:
        model.load_state_dict(best_state)
        return model, best_ep
    return model, n_epochs


# =============================================================================
# Strategy selection & metrics
# =============================================================================
def _skill_pct(err_base: np.ndarray, err_cand: np.ndarray) -> float | None:
    base = float(np.mean(err_base))
    if base <= 1e-12:
        return None
    return (1.0 - float(np.mean(err_cand)) / base) * 100.0


def _bootstrap_skill_lower(
    err_base: np.ndarray,
    err_cand: np.ndarray,
    block_len: int,
    rng: np.random.Generator,
) -> float | None:
    """5th percentile of MAE skill under a moving-block bootstrap."""
    ids = np.arange(len(err_base)) // block_len
    n_blocks = int(ids[-1]) + 1
    if n_blocks < MIN_BOOT_BLOCKS:
        return None
    base_sum = np.bincount(ids, weights=err_base, minlength=n_blocks)
    cand_sum = np.bincount(ids, weights=err_cand, minlength=n_blocks)
    draw = rng.integers(0, n_blocks, size=(N_BOOT, n_blocks))
    denom = base_sum[draw].sum(axis=1)
    keep = denom > 1e-12
    if not keep.any():
        return None
    skills = (1.0 - cand_sum[draw].sum(axis=1)[keep] / denom[keep]) * 100.0
    return float(np.percentile(skills, 5))


def _select_strategy(
    horizon: int,
    actual: np.ndarray,
    preds: dict[str, np.ndarray | None],
    fold_ids: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Pick the lowest-MAE candidate among persistence + those passing the promotion gate."""
    err_base = np.abs(actual - preds["persistence"])
    raw_block = max(30, 2 * horizon)
    max_block = max(1, len(err_base) // MIN_BOOT_BLOCKS)
    if len(err_base) >= 14 * MIN_BOOT_BLOCKS:
        block_len = max(14, min(raw_block, max_block))
    else:
        block_len = max(1, min(raw_block, max_block))

    fold_masks = [fold_ids == f for f in np.unique(fold_ids)]
    need_wins = int(np.ceil(len(fold_masks) * FOLD_WIN_FRACTION))

    scores = {"persistence": round(float(err_base.mean()), 5)}
    details: dict[str, Any] = {}
    qualified: list[str] = []
    for name in ("model", "recent_trend", "seasonal_naive"):
        if preds.get(name) is None:
            continue
        err = np.abs(actual - preds[name])
        pooled = _skill_pct(err_base, err)
        fold_skills = [_skill_pct(err_base[m], err[m]) for m in fold_masks]
        wins = sum(1 for s in fold_skills if s is not None and s > 0)
        lower = _bootstrap_skill_lower(err_base, err, block_len, rng)
        ok = (
            pooled is not None
            and pooled >= MIN_SKILL_PCT
            and wins >= need_wins
            and lower is not None
            and lower > 0
        )
        scores[name] = round(float(err.mean()), 5)
        details[name] = {
            "pooled_mae_skill_pct": round(pooled, 3) if pooled is not None else None,
            "fold_mae_skill_pct": [round(s, 3) if s is not None else None for s in fold_skills],
            "folds_won": wins,
            "bootstrap_p5_skill_pct": round(lower, 3) if lower is not None else None,
            "bootstrap_block_len": int(block_len),
            "qualified": bool(ok),
        }
        if ok:
            qualified.append(name)

    pool = {name: scores[name] for name in ["persistence", *qualified]}
    return {
        "selected": min(pool, key=pool.get),
        "validation_mae_tmc": scores,
        "candidates": details,
        "folds_required_to_win": need_wins,
        "minimum_skill_required_pct": MIN_SKILL_PCT,
        "trend_lookback_days": TREND_LOOKBACK_DAYS,
        "trend_max_observation_gap_days": TREND_MAX_OBSERVATION_GAP_DAYS,
        "trend_shrink": TREND_SHRINK,
    }


def _oof_score_pct(horizon_strategy: dict[str, dict[str, Any]]) -> float:
    skills = []
    for horizon in HORIZONS:
        entry = horizon_strategy[f"t+{horizon}"]
        maes = entry.get("validation_mae_tmc")
        if not maes or maes["persistence"] <= 1e-12:
            continue
        skills.append((1.0 - maes[entry["selected"]] / maes["persistence"]) * 100.0)
    return float(np.mean(skills)) if skills else 0.0


def _storage_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, dict[str, float | None]]:
    metrics: dict[str, dict[str, float | None]] = {}
    for index, horizon in enumerate(HORIZONS):
        truth, estimate = actual[:, index], predicted[:, index]
        error = estimate - truth
        denominator = float(np.sum((truth - truth.mean()) ** 2))
        r2 = 1.0 - float(np.sum(error ** 2)) / denominator if denominator > 1e-12 else None
        metrics[f"t+{horizon}"] = {
            "r2": round(r2, 5) if r2 is not None else None,
            "mae_tmc": round(_mae(truth, estimate), 5),
            "rmse_tmc": round(float(np.sqrt(np.mean(error ** 2))), 5),
        }
    return metrics


def _skill_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
) -> dict[str, dict[str, float | None]]:
    result: dict[str, dict[str, float | None]] = {}
    for index, horizon in enumerate(HORIZONS):
        model_error = predicted[:, index] - actual[:, index]
        baseline_error = baseline[:, index] - actual[:, index]
        model_mae, baseline_mae = float(np.mean(np.abs(model_error))), float(np.mean(np.abs(baseline_error)))
        model_rmse = float(np.sqrt(np.mean(model_error ** 2)))
        baseline_rmse = float(np.sqrt(np.mean(baseline_error ** 2)))
        result[f"t+{horizon}"] = {
            "model_mae_tmc": round(model_mae, 5),
            "persistence_mae_tmc": round(baseline_mae, 5),
            "mae_skill_pct": round((1.0 - model_mae / baseline_mae) * 100.0, 3) if baseline_mae > 1e-12 else None,
            "model_rmse_tmc": round(model_rmse, 5),
            "persistence_rmse_tmc": round(baseline_rmse, 5),
            "rmse_skill_pct": round((1.0 - model_rmse / baseline_rmse) * 100.0, 3) if baseline_rmse > 1e-12 else None,
        }
    return result


def write_evaluation_csv(summary: dict[str, Any]) -> Path:
    output_path = ROOT / "evaluation" / "evaluation_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=EVALUATION_FIELDS)
        writer.writeheader()
        for result in summary.get("results", []):
            for horizon in HORIZONS:
                key = f"t+{horizon}"
                model = result["test_storage_metrics"][key]
                persistence = result["persistence_baseline"][key]
                skill = result["test_skill_vs_persistence"][key]
                writer.writerow({
                    "dam_name": result["dam_name"],
                    "horizon_days": key,
                    "rmse_tmc": model["rmse_tmc"],
                    "mae_tmc": model["mae_tmc"],
                    "nse": model["r2"],
                    "r2": model["r2"],
                    "persistence_rmse_tmc": persistence["rmse_tmc"],
                    "persistence_mae_tmc": persistence["mae_tmc"],
                    "selected_strategy": result["horizon_strategy"][key]["selected"],
                    "mae_skill_pct": skill["mae_skill_pct"],
                    "rmse_skill_pct": skill["rmse_skill_pct"],
                    "n_test_origins": result["test_origins"],
                    "validation_coverage_days": result["validation_coverage_days"],
                    "validation_start": result["validation_start"],
                    "validation_end": result["validation_end"],
                    "test_coverage_days": result["test_coverage_days"],
                    "test_start": result["test_start"],
                    "test_end": result["test_end"],
                    "test_diagnostics": "; ".join(result.get("test_diagnostics", [])),
                })
    return output_path


# =============================================================================
# Per-dam CV evaluation & deployment
# =============================================================================
def _pick_bucket(buckets: list[pd.Timestamp], cutoff: pd.Timestamp) -> pd.Timestamp:
    eligible = [b for b in buckets if b <= cutoff]
    if not eligible:
        raise RuntimeError(f"No causal global backbone bucket <= {cutoff.strftime('%Y-%m-%d')}")
    return eligible[-1]


def _run_cv_for_mode(
    dam_id: str,
    info: dict[str, Any],
    mode: str,
    seed: int,
    buckets: list[pd.Timestamp],
    global_cache: dict[pd.Timestamp, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Run expanding-window CV + strategy selection for ONE mode and ONE seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    frame = info["frame"]
    feature_columns = info["feature_columns"]
    warmup_rows = info["warmup_rows"]
    seg = info["seg"]
    folds = seg["folds"]
    capacity = info["capacity"]
    raw = frame[feature_columns].to_numpy(dtype=float)
    storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)

    is_global = mode == "global_pretrained_ft"
    min_oof_days = MIN_GLOBAL_MODEL_OOF_DAYS if is_global else MIN_SCRATCH_MODEL_OOF_DAYS

    oof_origins: list[np.ndarray] = []
    oof_delta: list[np.ndarray] = []
    oof_fold: list[np.ndarray] = []
    fold_best_epochs: list[int] = []
    fold_reports: list[dict[str, Any]] = []

    for fold_idx, fold in enumerate(folds):
        _, _, scaled = _fit_preprocessing(raw, feature_columns, warmup_rows, fold["stop_start"], capacity)
        x_fit = _make_sequences(scaled, fold["fit"], SEQUENCE_LENGTH)
        x_stop = _make_sequences(scaled, fold["stop"], SEQUENCE_LENGTH)
        x_val = _make_sequences(scaled, fold["val"], SEQUENCE_LENGTH)
        delta_fit = _target_matrix(frame, fold["fit"], "delta")
        stop = {
            "x": x_stop,
            "anchor": storage[fold["stop"]],
            "actual": np.clip(_target_matrix(frame, fold["stop"], "storage"), 0.0, capacity),
        }

        if is_global:
            bucket = _pick_bucket(buckets, fold["stop_cutoff"])
            entry = global_cache[bucket]
            sc_y_dam = _dam_scaler_y_from_global(entry["scaler_y_global"], capacity)
            y_fit_s = entry["scaler_y_global"].transform(delta_fit / capacity).astype(np.float32)
            model, best_ep = _fit_shared_lstm(
                x_fit, y_fit_s, sc_y_dam, seed + 100 * (fold_idx + 1), device, capacity,
                init_state=entry["state_dict"],
                lr=FT_LR, weight_decay=FT_WEIGHT_DECAY, noise_std=FT_NOISE_STD,
                batch_size=FT_BATCH_SIZE, max_epochs=FT_MAX_EPOCHS, patience=FT_PATIENCE,
                stop=stop,
            )
            bucket_label = bucket.strftime("%Y-%m-%d")
        else:
            sc_y_dam = StandardScaler().fit(delta_fit)
            y_fit_s = sc_y_dam.transform(delta_fit).astype(np.float32)
            model, best_ep = _fit_shared_lstm(
                x_fit, y_fit_s, sc_y_dam, seed + 100 * (fold_idx + 1), device, capacity,
                init_state=None,
                lr=SCRATCH_LR, weight_decay=SCRATCH_WEIGHT_DECAY, noise_std=SCRATCH_NOISE_STD,
                batch_size=SCRATCH_BATCH_SIZE, max_epochs=SCRATCH_MAX_EPOCHS, patience=SCRATCH_PATIENCE,
                stop=stop,
            )
            bucket_label = None

        oof_origins.append(fold["val"])
        oof_delta.append(_predict_deltas(model, x_val, sc_y_dam, device))
        oof_fold.append(np.full(len(fold["val"]), fold_idx))
        fold_best_epochs.append(best_ep)
        start, end, days = _coverage(frame, fold["val"])
        fold_reports.append({
            "fit_origins": len(fold["fit"]),
            "early_stop_origins": len(fold["stop"]),
            "val_origins": len(fold["val"]),
            "val_start": start.strftime("%Y-%m-%d"),
            "val_end": end.strftime("%Y-%m-%d"),
            "val_coverage_days": days,
            "best_epochs": {f"t+{h}": best_ep for h in HORIZONS},
            **({"global_backbone_cutoff": bucket_label} if bucket_label is not None else {}),
        })

    horizon_strategy: dict[str, dict[str, Any]] = {}
    shrink = np.ones(len(HORIZONS))
    if folds:
        origins = np.concatenate(oof_origins)
        fold_ids = np.concatenate(oof_fold)
        model_delta = np.vstack(oof_delta)
        actual = np.clip(_target_matrix(frame, origins, "storage"), 0.0, capacity)
        anchor = storage[origins]
        persistence = np.clip(np.repeat(anchor[:, None], len(HORIZONS), axis=1), 0.0, capacity)
        cache = seg.setdefault("_cache", {})
        if "oof" not in cache:
            cache["oof"] = (
                np.clip(anchor[:, None] + _recent_trend_deltas(frame, origins), 0.0, capacity),
                np.clip(_seasonal_storage(frame, origins), 0.0, capacity),
            )
        trend, seasonal = cache["oof"]
        val_start, val_end, val_days = _coverage(frame, origins)
        for index, horizon in enumerate(HORIZONS):
            best_mae = float("inf")
            for alpha in SHRINK_GRID:
                mae = _mae(actual[:, index], np.clip(anchor + alpha * model_delta[:, index], 0.0, capacity))
                if mae < best_mae - 1e-9:
                    best_mae, shrink[index] = mae, alpha
            model_pred = np.clip(anchor + shrink[index] * model_delta[:, index], 0.0, capacity)
            horizon_strategy[f"t+{horizon}"] = _select_strategy(
                horizon,
                actual[:, index],
                {
                    "persistence": persistence[:, index],
                    "model": model_pred if val_days >= min_oof_days else None,
                    "recent_trend": trend[:, index],
                    "seasonal_naive": seasonal[:, index],
                },
                fold_ids,
                rng,
            )
            horizon_strategy[f"t+{horizon}"]["model_shrink"] = float(shrink[index])
        val_origin_count = len(origins)
    else:
        for horizon in HORIZONS:
            horizon_strategy[f"t+{horizon}"] = {
                "selected": "persistence",
                "note": "no usable CV fold; persistence retained",
                "model_shrink": 1.0,
                "trend_lookback_days": TREND_LOOKBACK_DAYS,
                "trend_max_observation_gap_days": TREND_MAX_OBSERVATION_GAP_DAYS,
                "trend_shrink": TREND_SHRINK,
            }
        val_start = val_end = frame["Date"].iloc[0]
        val_days, val_origin_count = 0, 0

    oof_score = _oof_score_pct(horizon_strategy)
    return {
        "mode": mode,
        "seed": seed,
        "oof_score_pct": oof_score,
        "fold_best_epochs": fold_best_epochs,
        "fold_reports": fold_reports,
        "horizon_strategy": horizon_strategy,
        "shrink": shrink,
        "val_start": val_start,
        "val_end": val_end,
        "val_days": val_days,
        "val_origin_count": val_origin_count,
    }


def _deploy_and_report_dam(
    dam_id: str,
    info: dict[str, Any],
    best_cv: dict[str, Any],
    mode_comparisons: list[dict[str, Any]],
    buckets: list[pd.Timestamp],
    global_cache: dict[pd.Timestamp, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Refit winning mode on full dev window, evaluate once on untouched test, save artifacts."""
    frame = info["frame"]
    feature_columns = info["feature_columns"]
    warmup_rows = info["warmup_rows"]
    seg = info["seg"]
    deploy_origins, test_origins = seg["deployment"], seg["test"]
    dev_end, dev_cutoff = seg["dev_end"], seg["dev_cutoff"]
    capacity = info["capacity"]
    raw = frame[feature_columns].to_numpy(dtype=float)
    storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)

    mode = best_cv["mode"]
    seed = best_cv["seed"]
    is_global = mode == "global_pretrained_ft"
    fold_best_epochs = best_cv["fold_best_epochs"]
    if fold_best_epochs:
        med_ep = int(round(float(np.median(fold_best_epochs))))
        deploy_ep = max(0, med_ep) if is_global else max(1, med_ep)
    else:
        deploy_ep = 0 if is_global else DEFAULT_EPOCHS_NO_CV

    fill_values, scaler_x, scaled = _fit_preprocessing(raw, feature_columns, warmup_rows, dev_end, capacity)
    delta_deploy = _target_matrix(frame, deploy_origins, "delta")
    x_deploy = _make_sequences(scaled, deploy_origins, SEQUENCE_LENGTH)

    if is_global:
        bucket = _pick_bucket(buckets, dev_cutoff)
        entry = global_cache[bucket]
        scaler_y = _dam_scaler_y_from_global(entry["scaler_y_global"], capacity)
        y_deploy_s = entry["scaler_y_global"].transform(delta_deploy / capacity).astype(np.float32)
        model, used_ep = _fit_shared_lstm(
            x_deploy, y_deploy_s, scaler_y, seed + 1000, device, capacity,
            init_state=entry["state_dict"],
            lr=FT_LR, weight_decay=FT_WEIGHT_DECAY, noise_std=FT_NOISE_STD,
            batch_size=FT_BATCH_SIZE, max_epochs=FT_MAX_EPOCHS, patience=FT_PATIENCE,
            fixed_epochs=deploy_ep,
        )
        global_cutoff_str = bucket.strftime("%Y-%m-%d")
    else:
        scaler_y = StandardScaler().fit(delta_deploy)
        y_deploy_s = scaler_y.transform(delta_deploy).astype(np.float32)
        model, used_ep = _fit_shared_lstm(
            x_deploy, y_deploy_s, scaler_y, seed + 1000, device, capacity,
            init_state=None,
            lr=SCRATCH_LR, weight_decay=SCRATCH_WEIGHT_DECAY, noise_std=SCRATCH_NOISE_STD,
            batch_size=SCRATCH_BATCH_SIZE, max_epochs=SCRATCH_MAX_EPOCHS, patience=SCRATCH_PATIENCE,
            fixed_epochs=deploy_ep,
        )
        global_cutoff_str = None

    # Bake per-horizon shrink into a cloned scaler_y (never mutates global cache).
    shrink = best_cv["shrink"]
    scaler_y_deploy = copy.deepcopy(scaler_y)
    scaler_y_deploy.scale_ = scaler_y.scale_ * shrink
    scaler_y_deploy.mean_ = scaler_y.mean_ * shrink
    scaler_y_deploy.var_ = (scaler_y_deploy.scale_) ** 2

    # --- Untouched chronological 15% test evaluation (reporting only) ---
    test_actual = np.clip(_target_matrix(frame, test_origins, "storage"), 0.0, capacity)
    test_anchor = storage[test_origins]
    test_persistence = np.clip(np.repeat(test_anchor[:, None], len(HORIZONS), axis=1), 0.0, capacity)
    test_model_delta = _predict_deltas(
        model, _make_sequences(scaled, test_origins, SEQUENCE_LENGTH), scaler_y_deploy, device
    )
    test_trend_delta = _recent_trend_deltas(frame, test_origins)
    test_cache = seg.setdefault("_cache", {})
    if "test" not in test_cache:
        test_cache["test"] = np.clip(_seasonal_storage(frame, test_origins), 0.0, capacity)
    test_seasonal = test_cache["test"]

    candidate_preds = {
        "persistence": test_persistence,
        "model": np.clip(test_anchor[:, None] + test_model_delta, 0.0, capacity),
        "recent_trend": np.clip(test_anchor[:, None] + test_trend_delta, 0.0, capacity),
        "seasonal_naive": test_seasonal,
    }
    horizon_strategy = best_cv["horizon_strategy"]
    test_predicted = np.empty_like(test_persistence)
    for index, horizon in enumerate(HORIZONS):
        test_predicted[:, index] = candidate_preds[horizon_strategy[f"t+{horizon}"]["selected"]][:, index]

    test_storage_metrics = _storage_metrics(test_actual, test_predicted)
    persistence_metrics = _storage_metrics(test_actual, test_persistence)
    test_skill = _skill_metrics(test_actual, test_predicted, test_persistence)
    test_candidate_mae = {
        f"t+{h}": {name: round(_mae(test_actual[:, i], pred[:, i]), 5) for name, pred in candidate_preds.items()}
        for i, h in enumerate(HORIZONS)
    }

    test_start, test_end, test_coverage_days = _coverage(frame, test_origins)
    test_diagnostics: list[str] = []
    if test_coverage_days < 365:
        test_diagnostics.append("test coverage is under one year; R2 may be unstable for low-variation series")
    if not seg["folds"]:
        test_diagnostics.append("history too short for CV; all horizons fell back to persistence")
    for horizon in HORIZONS:
        key = f"t+{horizon}"
        r2 = test_storage_metrics[key]["r2"]
        mae_skill, rmse_skill = test_skill[key]["mae_skill_pct"], test_skill[key]["rmse_skill_pct"]
        if r2 is not None and r2 < 0:
            test_diagnostics.append(f"{key}: negative test R2")
        if mae_skill is not None and rmse_skill is not None and mae_skill > 0 >= rmse_skill:
            test_diagnostics.append(f"{key}: MAE improves while RMSE does not; inspect large misses")

    deploy_epochs_map = {f"t+{h}": used_ep for h in HORIZONS}
    report = {
        "dam_name": dam_id,
        "rows_labeled": int(frame[[f"_target_storage_t_plus_{h}" for h in HORIZONS]].notna().all(axis=1).sum()),
        "feature_count": len(feature_columns),
        "sequence_length": SEQUENCE_LENGTH,
        "best_epoch_by_horizon": deploy_epochs_map,
        "final_fit_epochs_by_horizon": deploy_epochs_map,
        "cv_folds": best_cv["fold_reports"],
        "deployment_train_origins": len(deploy_origins),
        "model_shrink_by_horizon": {f"t+{h}": float(shrink[i]) for i, h in enumerate(HORIZONS)},
        "test_origins": len(test_origins),
        "validation_origins": best_cv["val_origin_count"],
        "validation_start": best_cv["val_start"].strftime("%Y-%m-%d"),
        "validation_end": best_cv["val_end"].strftime("%Y-%m-%d"),
        "validation_coverage_days": best_cv["val_days"],
        "test_start": test_start.strftime("%Y-%m-%d"),
        "test_end": test_end.strftime("%Y-%m-%d"),
        "test_coverage_days": test_coverage_days,
        "test_diagnostics": test_diagnostics,
        "horizon_strategy": horizon_strategy,
        "model_architecture": MODEL_ARCH_NAME,
        "training_mode": mode,
        "global_backbone_cutoff": global_cutoff_str,
        "mode_selection_runs": mode_comparisons,
        "seasonal_naive": {"lags_years": list(SEASONAL_LAGS_YEARS), "tolerance_days": SEASONAL_TOLERANCE_DAYS},
        "test_storage_metrics": test_storage_metrics,
        "persistence_baseline": persistence_metrics,
        "test_skill_vs_persistence": test_skill,
        "test_candidate_mae_tmc": test_candidate_mae,
    }

    # --- Save exact backend-compatible artifacts ---
    models_dir = Path(MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{dam_id}_lstm.pth"
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, model_path)
    joblib.dump(scaler_x, models_dir / f"{dam_id}_scaler_x.pkl")
    joblib.dump(scaler_y_deploy, models_dir / f"{dam_id}_scaler_y.pkl")
    manifest = {
        **report,
        "feature_columns": feature_columns,
        "horizons_days": list(HORIZONS),
        "missing_feature_fill_values": dict(zip(feature_columns, fill_values.tolist())),
        "capacity_tmc": capacity,
        "model_file": model_path.name,
    }
    (models_dir / f"{dam_id}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"{dam_id}: mode={mode}"
        + (f" (backbone<={global_cutoff_str})" if global_cutoff_str else "")
        + f" | deploy_ep={used_ep} | OOF={best_cv['oof_score_pct']:.2f}% | "
        f"{len(best_cv['fold_reports'])} CV folds ({best_cv['val_origin_count']} OOF origins), "
        f"{len(test_origins)} test origins",
        flush=True,
    )
    for horizon in HORIZONS:
        key = f"t+{horizon}"
        print(
            f"  {key}: {horizon_strategy[key]['selected']:12s} (shrink {shrink[HORIZONS.index(horizon)]:.2f}); "
            f"test MAE {test_storage_metrics[key]['mae_tmc']:.3f} vs pers {persistence_metrics[key]['mae_tmc']:.3f} "
            f"(skill {test_skill[key]['mae_skill_pct']}%) | model {test_candidate_mae[key]['model']:.3f}",
            flush=True,
        )
    for diag in test_diagnostics:
        print(f"  REVIEW: {diag}", flush=True)
    return report


# =============================================================================
# Driver
# =============================================================================
def _missing_feature_reason(dam_id: str) -> str:
    source_path = Path(IMD_DIR) / f"{dam_id}_dam_ready.csv"
    if not source_path.exists():
        return "missing feature file; build or restore this reservoir's feature data"
    storage_columns = ("Current_Storage_TMC", "Live Capacity (TMC)", "Percentage Full", "Gross Capacity (TMC)")
    header = pd.read_csv(source_path, nrows=0).columns
    available = [c for c in storage_columns if c in header]
    populated = []
    if available:
        values = pd.read_csv(source_path, usecols=available)
        populated = [c for c in available if pd.to_numeric(values[c], errors="coerce").notna().any()]
    if not populated:
        return (
            f"no feature file; {source_path.name} has no populated storage field "
            "(a reservoir level-to-storage curve or storage observations are required)"
        )
    return "missing feature file; build or restore this reservoir's feature data"


def main() -> None:
    _start_heartbeat(HEARTBEAT_SEC)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(
        f"device={device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
        + f" | arch={MODEL_ARCH_NAME} | N_SEEDS={N_SEEDS} | SEED={SEED}"
    )

    feature_files = sorted(glob.glob(os.path.join(FEATURES_DIR, "*_features.csv")))
    _log(f"found {len(feature_files)} feature files in {FEATURES_DIR}")
    if not feature_files:
        raise SystemExit(f"No feature CSVs found under {FEATURES_DIR}; run build_features.py first.")

    feature_by_dam = {Path(p).name.removesuffix("_features.csv"): p for p in feature_files}
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    dam_registry: dict[str, dict[str, Any]] = {}

    # ---- Step 1: Load & validate all dams ----
    _stage("preparing all reservoir datasets")
    for dam_id in sorted(DAM_METADATA):
        feature_file = feature_by_dam.get(dam_id)
        if feature_file is None:
            reason = _missing_feature_reason(dam_id)
            failures.append({"file": f"{dam_id}_features.csv", "error": reason})
            print(f"SKIP {dam_id}: {reason}", flush=True)
            continue
        try:
            _, frame, feat_cols = _prepare_dam(feature_file, SEQUENCE_LENGTH)
            warmup_rows = min(max(30, SEQUENCE_LENGTH), max(0, len(frame) - SEQUENCE_LENGTH))
            seg = _build_segments(frame, SEQUENCE_LENGTH, warmup_rows)
            dam_registry[dam_id] = {
                "frame": frame,
                "feature_columns": feat_cols,
                "warmup_rows": warmup_rows,
                "seg": seg,
                "capacity": float(DAM_METADATA[dam_id]["live_capacity_tmc"]),
            }
            _log(
                f"  loaded {dam_id:18s}: rows={len(frame):5d} feats={len(feat_cols):2d} "
                f"folds={len(seg['folds'])} deploy={len(seg['deployment']):4d} test={len(seg['test']):4d} "
                f"dev_cut={seg['dev_cutoff'].strftime('%Y-%m-%d')}"
            )
        except Exception as error:
            failures.append({"file": os.path.basename(feature_file), "error": str(error)})
            print(f"SKIP {os.path.basename(feature_file)}: {error}", flush=True)

    for dam_id, feature_file in feature_by_dam.items():
        if dam_id not in DAM_METADATA:
            failures.append({
                "file": os.path.basename(feature_file),
                "error": "feature file has no matching reservoir in backend.models.DAM_METADATA",
            })

    if not dam_registry:
        raise SystemExit("No valid reservoir datasets could be prepared; see errors above.")

    # Verify all prepared dams share the same clean feature schema for global pretraining.
    schema_sets = {tuple(info["feature_columns"]) for info in dam_registry.values()}
    if len(schema_sets) != 1:
        common = [c for c in CORE_HYDRO_FEATURES if all(c in info["feature_columns"] for info in dam_registry.values())]
        _log(f"  aligning all dams to {len(common)} common clean features for global pretraining")
        for info in dam_registry.values():
            info["feature_columns"] = common

    # ---- Step 2: Strictly causal calendar-bucketed Global Pretraining ----
    buckets = _compute_global_buckets(dam_registry)
    _stage(f"pretraining {len(buckets)} causal global multi-dam backbone(s)")
    global_cache: dict[pd.Timestamp, dict[str, Any]] = {}
    for idx, bucket in enumerate(buckets, start=1):
        b_str = bucket.strftime("%Y-%m-%d")
        _STATE["dam"] = f"global<={b_str}"
        tb = time.time()
        x_tr, y_tr_s, x_st, y_st_s, sc_y_g, dam_counts = _collect_causal_global_pool(
            dam_registry, bucket, SEQUENCE_LENGTH
        )
        if len(x_tr) < 200:
            _log(f"  WARN: global bucket <= {b_str} has only {len(x_tr)} training origins (<200)")
        state_dict, best_ep, best_loss = _train_global_backbone(
            x_tr, y_tr_s, x_st, y_st_s, seed=SEED + idx * 31, device=device,
            tag=f"[global {idx}/{len(buckets)} <= {b_str}]",
        )
        global_cache[bucket] = {
            "state_dict": state_dict,
            "scaler_y_global": sc_y_g,
            "n_train": int(len(x_tr)),
            "n_stop": int(len(x_st)),
            "best_epoch": best_ep,
            "best_stop_l1": round(best_loss, 5),
            "dam_counts": dam_counts,
        }
        _log(
            f"  global {idx}/{len(buckets)} <= {b_str}: n_tr={len(x_tr):5d} n_st={len(x_st):4d} "
            f"dams={len(dam_counts)} best_ep={best_ep:2d} stop-L1={best_loss:.4f} ({time.time() - tb:.1f}s)"
        )

    # Save latest global backbone for inspection/reuse.
    models_dir = Path(MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    if buckets:
        latest_bucket = max(buckets)
        torch.save(global_cache[latest_bucket]["state_dict"], models_dir / "global_backbone_lstm.pth")
        _log(f"  saved latest global backbone (<= {latest_bucket.strftime('%Y-%m-%d')}) to train/models/global_backbone_lstm.pth")

    # ---- Step 3: Per-dam adaptive CV selection & deployment refit ----
    for pos, (dam_id, info) in enumerate(sorted(dam_registry.items()), start=1):
        _STATE["dam"] = dam_id
        _stage(f"[{pos}/{len(dam_registry)}] evaluating {dam_id} (global_pretrained_ft vs per_dam_shared)")
        td = time.time()
        base_seed = _seed_for_dam(dam_id)
        seg = info["seg"]

        # Estimate val coverage days to gate per_dam_shared on short-history dams.
        if seg["folds"]:
            all_val = np.concatenate([f["val"] for f in seg["folds"]])
            _, _, est_val_days = _coverage(info["frame"], all_val)
        else:
            est_val_days = 0

        candidate_modes = ["global_pretrained_ft"]
        if est_val_days >= MIN_SCRATCH_MODEL_OOF_DAYS:
            candidate_modes.append("per_dam_shared")

        all_cv_runs: list[dict[str, Any]] = []
        for mode in candidate_modes:
            for run in range(N_SEEDS):
                run_seed = base_seed + SEED_STRIDE * run + (0 if mode == "global_pretrained_ft" else 503)
                cv = _run_cv_for_mode(dam_id, info, mode, run_seed, buckets, global_cache, device)
                all_cv_runs.append(cv)
                _log(
                    f"  [{dam_id}] {mode:20s} seed={run + 1}/{N_SEEDS} | "
                    f"OOF={cv['oof_score_pct']:+6.2f}% | fold_eps={cv['fold_best_epochs']}"
                )
                if not seg["folds"]:
                    break

        best_idx = max(range(len(all_cv_runs)), key=lambda i: (all_cv_runs[i]["oof_score_pct"], -i))
        best_cv = all_cv_runs[best_idx]
        mode_comparisons = [
            {
                "mode": r["mode"],
                "seed": r["seed"],
                "oof_score_pct": round(r["oof_score_pct"], 3),
                "fold_best_epochs": r["fold_best_epochs"],
                "selected": i == best_idx,
            }
            for i, r in enumerate(all_cv_runs)
        ]

        report = _deploy_and_report_dam(dam_id, info, best_cv, mode_comparisons, buckets, global_cache, device)
        results.append(report)
        _log(f"  [{dam_id}] done in {time.time() - td:.1f}s")

    # ---- Step 4: Write summary & CSV ----
    _STATE["stage"] = "writing summary"
    elapsed_sec = round(time.time() - _T0, 1)
    summary = {
        "run_id": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "run_status": "complete" if not failures else "partial",
        "elapsed_seconds": elapsed_sec,
        "model_architecture": MODEL_ARCH_NAME,
        "feature_set": list(next(iter(dam_registry.values()))["feature_columns"]),
        "global_buckets": [
            {
                "cutoff": b.strftime("%Y-%m-%d"),
                "n_train": global_cache[b]["n_train"],
                "n_stop": global_cache[b]["n_stop"],
                "best_epoch": global_cache[b]["best_epoch"],
                "best_stop_l1": global_cache[b]["best_stop_l1"],
                "dams_included": sorted(global_cache[b]["dam_counts"].keys()),
            }
            for b in buckets
        ],
        "selection_metric": (
            "strictly causal calendar-bucketed global multi-dam ReservoirLSTM pretraining + "
            "per-dam rolling-origin CV (3 expanding folds over first 85% of rows) comparing "
            "global_pretrained_ft (epoch-0 eligible) vs per_dam_shared (scratch, >=365d OOF); "
            "pooled OOF promotion gate requires >=2.0% MAE skill, >=2/3 folds won, and "
            "moving-block bootstrap p5 skill > 0. Final 15% is reporting-only."
        ),
        "label_policy": (
            f"Calendar-day targets use the first observed storage on or after t+h, "
            f"within {MAX_LABEL_DATE_TOLERANCE_DAYS} day(s); origins without a match are omitted"
        ),
        "test_policy": "final chronological 15% holdout; reporting only, never model or strategy selection",
        "expected_dams": sorted(DAM_METADATA),
        "trained_dams": sorted(r["dam_name"] for r in results),
        "results": results,
        "failures": failures,
    }
    summary_path = models_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_path = write_evaluation_csv(summary)
    _log(f"Wrote benchmark results to {csv_path}")
    _log(f"DONE in {elapsed_sec:.1f}s: trained {len(results)} / {len(DAM_METADATA)} dams, {len(failures)} failed/skipped")

    if not results:
        raise SystemExit("No reservoir model was trained successfully; see the errors above.")
    if failures:
        raise SystemExit(
            f"Partial training run: trained {len(results)} of {len(DAM_METADATA)} reservoirs; "
            f"{len(failures)} missing or failed. See {summary_path} before using the CSV."
        )


if __name__ == "__main__":
    main()
