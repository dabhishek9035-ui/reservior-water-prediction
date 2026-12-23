"""Targeted upgrade for the 6 reservoirs rated below 8.55 (hybrid LSTM + GBDT).

Run from the repository root: ``python train/improve_underperforming.py``.

Leaves high-performing v4 reservoirs (``bhadra``, ``malaprabha``, ``tungabhadra``)
and the ``krsagara`` failure entry untouched in ``train/models/training_summary.json``.

Two diagnosed tracks:
  * Track A (short-history / corrupted-flow dams: ``linganamakki``, ``supa``):
      Strictly causal Universal No-Flow Global Ensemble — zero-shot Global
      ``NO_FLOW_14`` ``ReservoirLSTM`` (hybrid L1 + SmoothL1 loss) blended with
      zero-shot Global No-Flow LightGBM (``MAE + Huber`` 50/50) trained across
      all 9 dams without noisy/corrupted flow gauges. No dry-season fine-tuning.
  * Track B (long-history target dams: ``almatti``, ``hemavathy``, ``kabini``,
    ``vanivilasa_sagar``):
      Training-only storage glitch filter + dev-verified stable water-year
      cumulative/evap extras + hybrid L1/SmoothL1 ``ReservoirLSTM`` (adaptive
      ``global_pretrained_ft`` vs ``per_dam_shared``) + physics-engineered
      LightGBM (``MAE + Huber`` 50/50), blended per horizon on pooled OOF CV.

Artifacts remain 100% compatible with unmodified ``evaluate.py`` and
``backend/services/forecast_service.py`` (which applies the optional
``{dam}_gbdt.pkl`` blend when ``hybrid_blend_weights`` is present).
"""

from __future__ import annotations

import copy
import glob
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.models import (
    DAM_METADATA,
    FEATURES_DIR,
    MODELS_DIR,
    ReservoirLSTM,
    build_tabular_batch_features,
    build_tabular_window_features,
)
from train.train_models import (
    CORE_HYDRO_FEATURES,
    HIDDEN_DIM,
    HORIZONS,
    MIN_GLOBAL_MODEL_OOF_DAYS,
    MIN_SCRATCH_MODEL_OOF_DAYS,
    NUM_LAYERS,
    SEASONAL_LAGS_YEARS,
    SEASONAL_TOLERANCE_DAYS,
    SEQUENCE_LENGTH,
    _build_segments,
    _coverage,
    _dam_scaler_y_from_global,
    _fit_preprocessing,
    _label_complete,
    _mae,
    _make_sequences,
    _pick_bucket,
    _predict_deltas,
    _prepare_dam,
    _recent_trend_deltas,
    _seasonal_storage,
    _seed_for_dam,
    _select_strategy,
    _skill_metrics,
    _storage_metrics,
    _target_matrix,
    _window_ok,
    write_evaluation_csv,
)

_T0 = time.time()


def _log(msg: str) -> None:
    elapsed = int(time.time() - _T0)
    print(f"[{elapsed // 60:02d}:{elapsed % 60:02d}] {msg}", flush=True)


# --- Scope ------------------------------------------------------------------
TRACK_A_DAMS = ("linganamakki", "supa")
TRACK_B_DAMS = ("almatti", "hemavathy", "kabini", "vanivilasa_sagar")
TARGET_DAMS = TRACK_A_DAMS + TRACK_B_DAMS

NO_FLOW_14 = (
    "Current_Storage_TMC",
    "RAINFALL",
    "sin_doy",
    "cos_doy",
    "is_monsoon",
    "storage_lag_1",
    "storage_lag_2",
    "storage_lag_7",
    "storage_lag_14",
    "storage_lag_30",
    "rain_roll_mean_3d",
    "rain_roll_mean_7d",
    "rain_roll_mean_14d",
    "rain_roll_mean_30d",
)
EXTRA_CANDIDATES = (
    "Cumulative Inflow (TMC)",
    "Cumulative Outflow (TMC)",
    "Cumulative Withdrawal (TMC)",
    "Cumulative Evaporation (TMC)",
    "Evaporation (Cusecs)",
)

# --- Hyperparameters --------------------------------------------------------
HYBRID_HUBER_WEIGHT = 0.25  # 0.75 * L1 + 0.25 * SmoothL1(beta=1.0)
GBDT_HUBER_MIX = 0.5        # 50/50 LGBM(MAE) + LGBM(Huber)
MAX_GLITCH_JUMP_FRAC = 0.15
GLOBAL_BUCKET_SPAN_DAYS = 365
GLOBAL_STOP_FRACTION = 0.12

GLOBAL_MAX_EPOCHS = 55
GLOBAL_PATIENCE = 12
GLOBAL_BATCH_SIZE = 256
GLOBAL_LR = 1.2e-3
GLOBAL_WD = 2e-3
GLOBAL_NOISE = 0.05

FT_MAX_EPOCHS = 40
FT_PATIENCE = 10
FT_BATCH_SIZE = 128
FT_LR = 4e-4
FT_WD = 2e-3
FT_NOISE = 0.06

SCRATCH_MAX_EPOCHS = 70
SCRATCH_PATIENCE = 14
SCRATCH_BATCH_SIZE = 128
SCRATCH_LR = 1e-3
SCRATCH_WD = 2e-3
SCRATCH_NOISE = 0.07

BLEND_GRID_TRACK_A = (0.0, 0.25, 0.5, 0.75, 1.0)
BLEND_GRID_TRACK_B = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
SHRINK_GRID = (1.0, 0.9, 0.8, 0.7)

SEED = int(os.environ.get("SEED", 42))
MODEL_ARCH_NAME = "hybrid_lstm_gbdt_v1"


# =============================================================================
# Helpers
# =============================================================================
def _rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def _hybrid_loss(pred: torch.Tensor, target: torch.Tensor, huber_w: float = HYBRID_HUBER_WEIGHT) -> torch.Tensor:
    l1 = nn.functional.l1_loss(pred, target)
    if huber_w <= 0.0:
        return l1
    hb = nn.functional.smooth_l1_loss(pred, target, beta=1.0)
    return (1.0 - huber_w) * l1 + huber_w * hb


def _composite_stop_score(actual: np.ndarray, pred: np.ndarray, anchor: np.ndarray, capacity: float) -> float:
    """0.75 * mean MAE skill (%) + 0.25 * mean RMSE skill (%) across all 4 horizons."""
    pers = np.clip(anchor, 0.0, capacity)
    scores = []
    for i in range(len(HORIZONS)):
        base_mae = _mae(actual[:, i], pers)
        base_rmse = _rmse(actual[:, i], pers)
        if base_mae <= 1e-9 or base_rmse <= 1e-9:
            continue
        mae_sk = (1.0 - _mae(actual[:, i], pred[:, i]) / base_mae) * 100.0
        rmse_sk = (1.0 - _rmse(actual[:, i], pred[:, i]) / base_rmse) * 100.0
        scores.append(0.75 * mae_sk + 0.25 * rmse_sk)
    return float(np.mean(scores)) if scores else 0.0


def _oof_mae_skill_mean(horizon_strategy: dict[str, dict[str, Any]]) -> float:
    vals = []
    for h in HORIZONS:
        entry = horizon_strategy[f"t+{h}"]
        maes = entry.get("validation_mae_tmc")
        if not maes or maes["persistence"] <= 1e-12:
            continue
        vals.append((1.0 - maes[entry["selected"]] / maes["persistence"]) * 100.0)
    return float(np.mean(vals)) if vals else 0.0


def _filter_glitch_origins(
    frame: pd.DataFrame,
    origins: np.ndarray,
    capacity: float,
    max_jump_frac: float = MAX_GLITCH_JUMP_FRAC,
) -> np.ndarray:
    """Drop extreme 1-day storage jumps from TRAINING origins only."""
    if len(origins) == 0:
        return origins
    storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)
    d_prev = np.abs(np.diff(storage, prepend=storage[0]))
    d_next = np.abs(np.diff(storage, append=storage[-1]))
    thresh = max_jump_frac * capacity
    good = (d_prev[origins] <= thresh) & (d_next[origins] <= thresh)
    filtered = origins[good]
    # Safety cap: never drop more than 10% of training origins.
    if len(filtered) >= 0.90 * len(origins):
        return filtered
    return origins


def _discover_clean_extras(frame: pd.DataFrame, warmup: int, dev_end: int) -> list[str]:
    """Select water-year cumulative/evap extras that are strictly stable on the dev split."""
    dev_f = frame.iloc[warmup:dev_end]
    half = len(dev_f) // 2
    if half < 30:
        return []
    clean: list[str] = []
    for col in EXTRA_CANDIDATES:
        if col not in frame.columns:
            continue
        full_vals = pd.to_numeric(frame[col], errors="coerce").iloc[warmup:].to_numpy(dtype=float)
        if not np.isfinite(full_vals).all():
            continue
        va = pd.to_numeric(dev_f[col].iloc[:half], errors="coerce")
        vb = pd.to_numeric(dev_f[col].iloc[half:], errors="coerce")
        sa, sb = float(va.std()), float(vb.std())
        if sa > 1e-4 and sb > 1e-4 and max(sa, sb) / min(sa, sb) < 3.0:
            clean.append(col)
    return clean


def _verify_tabular_parity(all_dams: dict[str, dict[str, Any]]) -> None:
    """Assert single-window inference helper matches batch training helper exactly."""
    for dam_id in ("almatti", "hemavathy", "linganamakki"):
        info = all_dams[dam_id]
        frame = info["frame"]
        cap = info["capacity"]
        idx = len(frame) - 10
        for use_flows in (True, False):
            extras = ("Cumulative Inflow (TMC)",) if use_flows else ()
            w_feat = build_tabular_window_features(
                frame.iloc[idx - SEQUENCE_LENGTH + 1:idx + 1],
                cap,
                clean_extras=extras,
                use_flows=use_flows,
            )[0]
            b_feat = build_tabular_batch_features(
                frame,
                np.array([idx]),
                cap,
                clean_extras=extras,
                use_flows=use_flows,
                window_len=SEQUENCE_LENGTH,
            )[0]
            if not np.allclose(w_feat, b_feat, atol=1e-6):
                max_diff = float(np.max(np.abs(w_feat - b_feat)))
                raise RuntimeError(f"Tabular feature parity mismatch on {dam_id} (use_flows={use_flows}): max_diff={max_diff}")
    _log("tabular feature parity check passed (window vs batch max_diff < 1e-6)")


def _compute_needed_buckets(cutoffs: list[pd.Timestamp]) -> list[pd.Timestamp]:
    all_cuts = sorted(set(cutoffs))
    if not all_cuts:
        return []
    buckets = [all_cuts[0]]
    for cut in all_cuts[1:]:
        if (cut - buckets[-1]).days > GLOBAL_BUCKET_SPAN_DAYS:
            buckets.append(cut)
    return buckets


def _collect_causal_pool(
    all_dams: dict[str, dict[str, Any]],
    bucket_cutoff: pd.Timestamp,
    cols: tuple[str, ...],
    use_flows: bool,
    collect_tabular: bool = False,
) -> dict[str, Any]:
    """Collect strictly causal pooled sequences (and optionally no-flow tabular features)."""
    x_tr_seq, y_tr_frac, x_st_seq, y_st_frac = [], [], [], []
    x_tr_tab, x_st_tab = [], []
    col_list = list(cols)
    dam_counts: dict[str, int] = {}

    for dam_id, info in sorted(all_dams.items()):
        frame = info["frame"]
        warmup = info["warmup_rows"]
        cap = info["capacity"]
        dev_cut = info["seg"]["dev_cutoff"]
        eff_cut = min(bucket_cutoff, dev_cut)
        dates = frame["Date"]
        end_idx = int(dates.searchsorted(eff_cut, side="right"))
        if end_idx <= warmup + SEQUENCE_LENGTH + 60:
            continue

        stop_idx = warmup + int((end_idx - warmup) * (1.0 - GLOBAL_STOP_FRACTION))
        stop_cut = dates.iloc[stop_idx - 1]
        raw = frame[col_list].to_numpy(dtype=float)
        _, _, scaled = _fit_preprocessing(raw, col_list, warmup, stop_idx, cap)

        first_row = warmup + SEQUENCE_LENGTH - 1
        rows = np.arange(len(frame))
        window_ok = _window_ok(frame, SEQUENCE_LENGTH)

        tr_orig = np.flatnonzero(_label_complete(frame, stop_cut) & (rows >= first_row) & (rows < stop_idx))
        tr_filtered = tr_orig[window_ok[tr_orig]]
        if len(tr_filtered) >= 0.5 * len(tr_orig):
            tr_orig = tr_filtered
        tr_orig = _filter_glitch_origins(frame, tr_orig, cap)

        st_orig = np.flatnonzero(
            _label_complete(frame, eff_cut) & (rows >= max(stop_idx, first_row)) & (rows < end_idx)
        )
        if len(tr_orig) >= 40:
            x_tr_seq.append(_make_sequences(scaled, tr_orig, SEQUENCE_LENGTH))
            y_tr_frac.append((_target_matrix(frame, tr_orig, "delta") / cap).astype(np.float32))
            if collect_tabular:
                x_tr_tab.append(build_tabular_batch_features(frame, tr_orig, cap, clean_extras=(), use_flows=use_flows))
            dam_counts[dam_id] = len(tr_orig)
        if len(st_orig) >= 10:
            x_st_seq.append(_make_sequences(scaled, st_orig, SEQUENCE_LENGTH))
            y_st_frac.append((_target_matrix(frame, st_orig, "delta") / cap).astype(np.float32))
            if collect_tabular:
                x_st_tab.append(build_tabular_batch_features(frame, st_orig, cap, clean_extras=(), use_flows=use_flows))

    x_tr = np.concatenate(x_tr_seq, axis=0)
    y_tr = np.vstack(y_tr_frac)
    sc_y = StandardScaler().fit(y_tr)
    y_tr_s = sc_y.transform(y_tr).astype(np.float32)

    x_st = np.concatenate(x_st_seq, axis=0) if x_st_seq else np.empty((0, SEQUENCE_LENGTH, x_tr.shape[-1]), dtype=np.float32)
    y_st = np.vstack(y_st_frac) if y_st_frac else np.empty((0, len(HORIZONS)), dtype=np.float32)
    y_st_s = sc_y.transform(y_st).astype(np.float32) if len(x_st) else np.empty((0, len(HORIZONS)), dtype=np.float32)

    out: dict[str, Any] = {
        "x_tr": x_tr, "y_tr_frac": y_tr, "y_tr_s": y_tr_s,
        "x_st": x_st, "y_st_frac": y_st, "y_st_s": y_st_s,
        "scaler_y_global": sc_y, "dam_counts": dam_counts,
    }
    if collect_tabular:
        out["x_tr_tab"] = np.vstack(x_tr_tab)
        out["x_st_tab"] = np.vstack(x_st_tab) if x_st_tab else np.empty((0, out["x_tr_tab"].shape[1]), dtype=np.float32)
    return out


def _train_global_hybrid_lstm(
    x_tr: np.ndarray,
    y_tr_s: np.ndarray,
    x_st: np.ndarray,
    y_st_s: np.ndarray,
    seed: int,
    device: torch.device,
    tag: str,
) -> tuple[dict[str, torch.Tensor], int, float]:
    torch.manual_seed(seed)
    model = ReservoirLSTM(input_dim=x_tr.shape[-1], hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=len(HORIZONS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=GLOBAL_LR, weight_decay=GLOBAL_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GLOBAL_MAX_EPOCHS, eta_min=GLOBAL_LR * 0.1)

    xg = torch.from_numpy(x_tr).to(device)
    yg = torch.from_numpy(y_tr_s).to(device)
    has_stop = len(x_st) > 0
    xsg = torch.from_numpy(x_st).to(device) if has_stop else None
    ysg = torch.from_numpy(y_st_s).to(device) if has_stop else None

    n = len(x_tr)
    bs = min(GLOBAL_BATCH_SIZE, n)
    gen = torch.Generator(device=device).manual_seed(seed)
    best_loss, best_ep, stale = float("inf"), 0, 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for ep in range(1, GLOBAL_MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, device=device, generator=gen)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            bx = xg[idx] + GLOBAL_NOISE * torch.randn_like(xg[idx])
            opt.zero_grad(set_to_none=True)
            loss = _hybrid_loss(model(bx), yg[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"{tag}: non-finite loss at epoch {ep}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if has_stop:
            model.eval()
            with torch.no_grad():
                vl = float(_hybrid_loss(model(xsg), ysg).item())
            if vl < best_loss - 1e-5:
                best_loss, best_ep, stale = vl, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= GLOBAL_PATIENCE:
                break
        else:
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    _log(f"  {tag}: n_tr={n:5d} n_st={len(x_st):4d} best_ep={best_ep:2d} stop_loss={best_loss:.4f} ({time.time() - t0:.1f}s)")
    return best_state, best_ep, best_loss


def _train_lgbm_pair(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_st: np.ndarray | None,
    y_st: np.ndarray | None,
    seed: int,
    num_leaves: int,
    min_child_samples: int,
    n_estimators: list[int] | None = None,
) -> tuple[list[lgb.LGBMRegressor], list[lgb.LGBMRegressor], list[int]]:
    """Train per-horizon MAE + Huber LightGBM pair using LightGBM 4.7 eval_X/eval_y API."""
    models_mae: list[lgb.LGBMRegressor] = []
    models_huber: list[lgb.LGBMRegressor] = []
    best_iters: list[int] = []

    for hi in range(len(HORIZONS)):
        est = 500 if n_estimators is None else int(n_estimators[hi])
        common = dict(
            n_estimators=est,
            learning_rate=0.03,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=6,
            verbose=-1,
        )
        m_mae = lgb.LGBMRegressor(objective="mae", random_state=seed + hi, **common)
        alpha_h = float(max(np.percentile(np.abs(y_tr[:, hi]), 85), 1e-4))
        m_hub = lgb.LGBMRegressor(objective="huber", alpha=alpha_h, random_state=seed + 100 + hi, **common)

        if x_st is not None and y_st is not None and len(x_st) > 0:
            cb = [lgb.early_stopping(35, verbose=False)]
            m_mae.fit(x_tr, y_tr[:, hi], eval_X=x_st, eval_y=y_st[:, hi], callbacks=cb)
            m_hub.fit(x_tr, y_tr[:, hi], eval_X=x_st, eval_y=y_st[:, hi], callbacks=cb)
            it = int(round(0.5 * ((m_mae.best_iteration_ or 50) + (m_hub.best_iteration_ or 50))))
            best_iters.append(max(25, it))
        else:
            m_mae.fit(x_tr, y_tr[:, hi])
            m_hub.fit(x_tr, y_tr[:, hi])
            best_iters.append(est)

        models_mae.append(m_mae)
        models_huber.append(m_hub)

    return models_mae, models_huber, best_iters


def _predict_lgbm_pair(
    models_mae: list[lgb.LGBMRegressor],
    models_huber: list[lgb.LGBMRegressor],
    x_tab: np.ndarray,
    scale_cap: float = 1.0,
    huber_mix: float = GBDT_HUBER_MIX,
) -> np.ndarray:
    cols = []
    for hi in range(len(HORIZONS)):
        p_mae = models_mae[hi].predict(x_tab)
        p_hub = models_huber[hi].predict(x_tab)
        cols.append(((1.0 - huber_mix) * p_mae + huber_mix * p_hub) * scale_cap)
    return np.column_stack(cols)


def _fit_hybrid_dam_lstm(
    x_fit: np.ndarray,
    y_fit_s: np.ndarray,
    scaler_y_dam: StandardScaler,
    seed: int,
    device: torch.device,
    capacity: float,
    *,
    init_state: dict[str, torch.Tensor] | None,
    lr: float,
    wd: float,
    noise: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    stop: dict[str, np.ndarray] | None = None,
    fixed_epochs: int | None = None,
) -> tuple[nn.Module, int]:
    torch.manual_seed(seed)
    model = ReservoirLSTM(input_dim=x_fit.shape[-1], hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=len(HORIZONS)).to(device)
    if init_state is not None:
        model.load_state_dict(copy.deepcopy(init_state))
    if stop is None and fixed_epochs == 0:
        return model, 0

    n_epochs = max_epochs if stop is not None else int(fixed_epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.1)

    xg = torch.from_numpy(x_fit).to(device)
    yg = torch.from_numpy(y_fit_s).to(device)
    n = len(x_fit)
    bs = min(batch_size, n)
    gen = torch.Generator(device=device).manual_seed(seed)

    best_score, best_ep, stale = -float("inf"), 0, 0
    best_state: dict[str, torch.Tensor] | None = None
    xs_gpu = None
    if stop is not None:
        xs_gpu = torch.as_tensor(stop["x"], dtype=torch.float32, device=device)
        if init_state is not None:
            model.eval()
            with torch.no_grad():
                d0 = scaler_y_dam.inverse_transform(model(xs_gpu).cpu().numpy())
            p0 = np.clip(stop["anchor"][:, None] + d0, 0.0, capacity)
            best_score = _composite_stop_score(stop["actual"], p0, stop["anchor"], capacity)
            best_ep = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device, generator=gen)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            bx = xg[idx] + noise * torch.randn_like(xg[idx])
            opt.zero_grad(set_to_none=True)
            loss = _hybrid_loss(model(bx), yg[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite dam loss at epoch {ep}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if stop is None:
            continue
        model.eval()
        with torch.no_grad():
            dh = scaler_y_dam.inverse_transform(model(xs_gpu).cpu().numpy())
        ph = np.clip(stop["anchor"][:, None] + dh, 0.0, capacity)
        sc = _composite_stop_score(stop["actual"], ph, stop["anchor"], capacity)
        if sc > best_score + 1e-4:
            best_score, best_ep, stale = sc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience:
            break

    if stop is not None and best_state is not None:
        model.load_state_dict(best_state)
        return model, best_ep
    return model, n_epochs


def _optimize_blend_and_select(
    dam_id: str,
    info: dict[str, Any],
    origins: np.ndarray,
    fold_ids: np.ndarray,
    lstm_delta_oof: np.ndarray,
    gbdt_delta_oof: np.ndarray,
    blend_grid: tuple[float, ...],
    rng: np.random.Generator,
) -> tuple[dict[str, dict[str, Any]], dict[str, float], dict[str, float]]:
    """Optimize per-horizon (w_lstm, alpha_shrink) on pooled OOF CV and apply promotion gate."""
    frame = info["frame"]
    cap = info["capacity"]
    storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)
    actual = np.clip(_target_matrix(frame, origins, "storage"), 0.0, cap)
    anchor = storage[origins]
    persistence = np.clip(np.repeat(anchor[:, None], len(HORIZONS), axis=1), 0.0, cap)
    trend = np.clip(anchor[:, None] + _recent_trend_deltas(frame, origins), 0.0, cap)
    seasonal = np.clip(_seasonal_storage(frame, origins), 0.0, cap)

    horizon_strategy: dict[str, dict[str, Any]] = {}
    blend_weights: dict[str, float] = {}
    hybrid_shrink: dict[str, float] = {}

    for i, h in enumerate(HORIZONS):
        key = f"t+{h}"
        p_mae = max(_mae(actual[:, i], persistence[:, i]), 1e-9)
        p_rmse = max(_rmse(actual[:, i], persistence[:, i]), 1e-9)
        best_obj, best_w, best_a = float("inf"), 1.0, 1.0
        for w in blend_grid:
            raw_d = w * lstm_delta_oof[:, i] + (1.0 - w) * gbdt_delta_oof[:, i]
            for alpha in SHRINK_GRID:
                pred = np.clip(anchor + alpha * raw_d, 0.0, cap)
                obj = 0.75 * (_mae(actual[:, i], pred) / p_mae) + 0.25 * (_rmse(actual[:, i], pred) / p_rmse)
                if obj < best_obj - 1e-9:
                    best_obj, best_w, best_a = obj, float(w), float(alpha)

        blend_weights[key] = best_w
        hybrid_shrink[key] = best_a
        blended_delta = best_a * (best_w * lstm_delta_oof[:, i] + (1.0 - best_w) * gbdt_delta_oof[:, i])
        model_pred = np.clip(anchor + blended_delta, 0.0, cap)
        horizon_strategy[key] = _select_strategy(
            h,
            actual[:, i],
            {
                "persistence": persistence[:, i],
                "model": model_pred,
                "recent_trend": trend[:, i],
                "seasonal_naive": seasonal[:, i],
            },
            fold_ids,
            rng,
        )
        horizon_strategy[key]["model_shrink"] = best_a
        horizon_strategy[key]["blend_weight_lstm"] = best_w

    return horizon_strategy, blend_weights, hybrid_shrink


def _evaluate_and_save_dam(
    dam_id: str,
    info: dict[str, Any],
    v4_report: dict[str, Any],
    *,
    training_mode: str,
    lstm_feature_cols: list[str],
    model: nn.Module,
    scaler_x: Any,
    scaler_y_raw: StandardScaler,
    fill_values: np.ndarray,
    gbdt_bundle: dict[str, Any],
    blend_weights: dict[str, float],
    hybrid_shrink: dict[str, float],
    horizon_strategy: dict[str, dict[str, Any]],
    fold_reports: list[dict[str, Any]],
    val_origins_arr: np.ndarray,
    deploy_ep: int,
    global_cutoff_str: str | None,
    extra_cols: list[str],
    device: torch.device,
) -> tuple[bool, dict[str, Any]]:
    """Apply strict OOF guard, report untouched test metrics, and save compatible artifacts."""
    frame = info["frame"]
    cap = info["capacity"]
    seg = info["seg"]
    test_origins = seg["test"]
    storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)

    v4_oof = _oof_mae_skill_mean(v4_report["horizon_strategy"])
    new_oof = _oof_mae_skill_mean(horizon_strategy)
    val_start, val_end, val_days = _coverage(frame, val_origins_arr)

    improved = (new_oof > v4_oof + 0.05)
    _log(f"  [{dam_id}] OOF guard: v4={v4_oof:+.2f}% -> v4.1={new_oof:+.2f}% ({new_oof - v4_oof:+.2f} pp) | keep={'YES' if improved else 'NO'}")
    if not improved:
        return False, v4_report

    # --- Untouched chronological 15% test evaluation (reporting only) ---
    raw_test_lstm = frame[lstm_feature_cols].to_numpy(dtype=float)
    filled_test = np.where(np.isfinite(raw_test_lstm), raw_test_lstm, fill_values)
    scaled_test = scaler_x.transform(pd.DataFrame(filled_test, columns=lstm_feature_cols)).astype(np.float32)
    test_lstm_delta = _predict_deltas(model, _make_sequences(scaled_test, test_origins, SEQUENCE_LENGTH), scaler_y_raw, device)

    x_tab_test = build_tabular_batch_features(
        frame, test_origins, cap,
        clean_extras=gbdt_bundle["clean_extras"],
        use_flows=gbdt_bundle["use_flows"],
    )
    scale_cap = cap if gbdt_bundle["scale_by_capacity"] else 1.0
    test_gbdt_delta = _predict_lgbm_pair(
        gbdt_bundle["models_mae"], gbdt_bundle["models_huber"], x_tab_test,
        scale_cap=scale_cap, huber_mix=gbdt_bundle["huber_mix"],
    )

    test_model_delta = np.empty_like(test_lstm_delta)
    for i, h in enumerate(HORIZONS):
        key = f"t+{h}"
        w = blend_weights[key]
        alpha = hybrid_shrink[key]
        test_model_delta[:, i] = alpha * (w * test_lstm_delta[:, i] + (1.0 - w) * test_gbdt_delta[:, i])

    test_actual = np.clip(_target_matrix(frame, test_origins, "storage"), 0.0, cap)
    test_anchor = storage[test_origins]
    test_persistence = np.clip(np.repeat(test_anchor[:, None], len(HORIZONS), axis=1), 0.0, cap)
    test_trend = np.clip(test_anchor[:, None] + _recent_trend_deltas(frame, test_origins), 0.0, cap)
    test_seasonal = np.clip(_seasonal_storage(frame, test_origins), 0.0, cap)

    candidate_preds = {
        "persistence": test_persistence,
        "model": np.clip(test_anchor[:, None] + test_model_delta, 0.0, cap),
        "recent_trend": test_trend,
        "seasonal_naive": test_seasonal,
    }
    test_predicted = np.empty_like(test_persistence)
    for i, h in enumerate(HORIZONS):
        test_predicted[:, i] = candidate_preds[horizon_strategy[f"t+{h}"]["selected"]][:, i]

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
    for h in HORIZONS:
        key = f"t+{h}"
        r2 = test_storage_metrics[key]["r2"]
        mae_sk, rmse_sk = test_skill[key]["mae_skill_pct"], test_skill[key]["rmse_skill_pct"]
        if r2 is not None and r2 < 0:
            test_diagnostics.append(f"{key}: negative test R2")
        if mae_sk is not None and rmse_sk is not None and mae_sk > 0 >= rmse_sk:
            test_diagnostics.append(f"{key}: MAE improves while RMSE does not; inspect large misses")

    deploy_ep_map = {f"t+{h}": deploy_ep for h in HORIZONS}
    report = {
        "dam_name": dam_id,
        "rows_labeled": int(frame[[f"_target_storage_t_plus_{h}" for h in HORIZONS]].notna().all(axis=1).sum()),
        "feature_count": len(lstm_feature_cols),
        "sequence_length": SEQUENCE_LENGTH,
        "best_epoch_by_horizon": deploy_ep_map,
        "final_fit_epochs_by_horizon": deploy_ep_map,
        "cv_folds": fold_reports,
        "deployment_train_origins": len(seg["deployment"]),
        "model_shrink_by_horizon": hybrid_shrink,
        "hybrid_blend_weights": blend_weights,
        "hybrid_shrink_by_horizon": hybrid_shrink,
        "gbdt_file": f"{dam_id}_gbdt.pkl",
        "gbdt_clean_extras": extra_cols,
        "gbdt_use_flows": bool(gbdt_bundle["use_flows"]),
        "test_origins": len(test_origins),
        "validation_origins": len(val_origins_arr),
        "validation_start": val_start.strftime("%Y-%m-%d"),
        "validation_end": val_end.strftime("%Y-%m-%d"),
        "validation_coverage_days": val_days,
        "test_start": test_start.strftime("%Y-%m-%d"),
        "test_end": test_end.strftime("%Y-%m-%d"),
        "test_coverage_days": test_coverage_days,
        "test_diagnostics": test_diagnostics,
        "horizon_strategy": horizon_strategy,
        "model_architecture": MODEL_ARCH_NAME,
        "training_mode": training_mode,
        "global_backbone_cutoff": global_cutoff_str,
        "seasonal_naive": {"lags_years": list(SEASONAL_LAGS_YEARS), "tolerance_days": SEASONAL_TOLERANCE_DAYS},
        "test_storage_metrics": test_storage_metrics,
        "persistence_baseline": persistence_metrics,
        "test_skill_vs_persistence": test_skill,
        "test_candidate_mae_tmc": test_candidate_mae,
    }

    # --- Save artifacts (unshrunk scaler_y; shrink applied once after blend!) ---
    models_dir = Path(MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{dam_id}_lstm.pth"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, model_path)
    joblib.dump(scaler_x, models_dir / f"{dam_id}_scaler_x.pkl")
    joblib.dump(scaler_y_raw, models_dir / f"{dam_id}_scaler_y.pkl")
    joblib.dump(gbdt_bundle, models_dir / f"{dam_id}_gbdt.pkl")
    manifest = {
        **report,
        "feature_columns": lstm_feature_cols,
        "horizons_days": list(HORIZONS),
        "missing_feature_fill_values": dict(zip(lstm_feature_cols, fill_values.tolist())),
        "capacity_tmc": cap,
        "model_file": model_path.name,
    }
    (models_dir / f"{dam_id}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nUPGRADED {dam_id} [{training_mode}] (blend w_lstm={blend_weights}, shrink={hybrid_shrink}):", flush=True)
    for h in HORIZONS:
        k = f"t+{h}"
        v4_sk = v4_report["test_skill_vs_persistence"][k]
        nw_sk = test_skill[k]
        print(
            f"  {k:4s}: TEST MAE skill {v4_sk['mae_skill_pct']:6.2f}% -> {nw_sk['mae_skill_pct']:6.2f}% | "
            f"RMSE skill {v4_sk['rmse_skill_pct']:6.2f}% -> {nw_sk['rmse_skill_pct']:6.2f}% | "
            f"R2 {v4_report['test_storage_metrics'][k]['r2']:.4f} -> {test_storage_metrics[k]['r2']:.4f}",
            flush=True,
        )
    return True, report


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device={device} | targets={TARGET_DAMS}")

    summary_path = Path(MODELS_DIR) / "training_summary.json"
    if not summary_path.exists():
        raise SystemExit("training_summary.json not found; run python train/train_models.py first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    results_by_dam = {r["dam_name"]: r for r in summary["results"]}

    # Load all 9 storage dams (read-only context for strictly causal global pools).
    all_dams: dict[str, dict[str, Any]] = {}
    for dam_id in sorted(DAM_METADATA):
        fpath = Path(FEATURES_DIR) / f"{dam_id}_features.csv"
        if not fpath.exists():
            continue
        try:
            _, frame, feat_cols = _prepare_dam(fpath, SEQUENCE_LENGTH)
            warmup = min(max(30, SEQUENCE_LENGTH), max(0, len(frame) - SEQUENCE_LENGTH))
            seg = _build_segments(frame, SEQUENCE_LENGTH, warmup)
            all_dams[dam_id] = {
                "frame": frame,
                "feature_columns": feat_cols,
                "warmup_rows": warmup,
                "seg": seg,
                "capacity": float(DAM_METADATA[dam_id]["live_capacity_tmc"]),
            }
        except Exception as err:
            _log(f"  skipping non-storage dam {dam_id}: {err}")

    _verify_tabular_parity(all_dams)

    upgraded: list[str] = []
    kept_v4: list[str] = []

    # -------------------------------------------------------------------------
    # Track A: Short-history / corrupted-flow dams (linganamakki, supa)
    # -------------------------------------------------------------------------
    _log("=== Track A: Universal No-Flow Global Ensemble (linganamakki, supa) ===")
    ta_cuts = [
        *(f["stop_cutoff"] for d in TRACK_A_DAMS for f in all_dams[d]["seg"]["folds"]),
        *(all_dams[d]["seg"]["dev_cutoff"] for d in TRACK_A_DAMS),
    ]
    ta_buckets = _compute_needed_buckets(ta_cuts)
    ta_cache: dict[pd.Timestamp, dict[str, Any]] = {}
    for idx, b in enumerate(ta_buckets, start=1):
        b_str = b.strftime("%Y-%m-%d")
        pool = _collect_causal_pool(all_dams, b, NO_FLOW_14, use_flows=False, collect_tabular=True)
        lstm_state, best_ep, _ = _train_global_hybrid_lstm(
            pool["x_tr"], pool["y_tr_s"], pool["x_st"], pool["y_st_s"],
            seed=SEED + 1000 + idx * 17, device=device, tag=f"[no-flow global {idx}/{len(ta_buckets)} <= {b_str}]",
        )
        m_mae, m_hub, b_iters = _train_lgbm_pair(
            pool["x_tr_tab"], pool["y_tr_frac"], pool["x_st_tab"], pool["y_st_frac"],
            seed=SEED + 2000 + idx * 17, num_leaves=31, min_child_samples=50,
        )
        ta_cache[b] = {
            "lstm_state": lstm_state,
            "scaler_y_global": pool["scaler_y_global"],
            "models_mae": m_mae,
            "models_huber": m_hub,
            "best_ep": best_ep,
            "lgbm_iters": b_iters,
        }
        _log(f"  [no-flow lgbm {idx}/{len(ta_buckets)} <= {b_str}]: best_iters={b_iters}")

    no_flow_cols = list(NO_FLOW_14)
    for dam_id in TRACK_A_DAMS:
        info = all_dams[dam_id]
        frame, wu, seg, cap = info["frame"], info["warmup_rows"], info["seg"], info["capacity"]
        raw = frame[no_flow_cols].to_numpy(dtype=float)
        rng = np.random.default_rng(_seed_for_dam(dam_id))

        oof_orig, oof_fold, oof_lstm, oof_gbdt, fold_reports = [], [], [], [], []
        for f_idx, fold in enumerate(seg["folds"]):
            bucket = _pick_bucket(ta_buckets, fold["stop_cutoff"])
            entry = ta_cache[bucket]
            _, _, scaled = _fit_preprocessing(raw, no_flow_cols, wu, fold["stop_start"], cap)
            xv = _make_sequences(scaled, fold["val"], SEQUENCE_LENGTH)
            gm = ReservoirLSTM(input_dim=len(no_flow_cols), hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=len(HORIZONS)).to(device)
            gm.load_state_dict(entry["lstm_state"])
            sc_y_d = _dam_scaler_y_from_global(entry["scaler_y_global"], cap)
            oof_lstm.append(_predict_deltas(gm, xv, sc_y_d, device))

            x_tab_v = build_tabular_batch_features(frame, fold["val"], cap, clean_extras=(), use_flows=False)
            oof_gbdt.append(_predict_lgbm_pair(entry["models_mae"], entry["models_huber"], x_tab_v, scale_cap=cap))
            oof_orig.append(fold["val"])
            oof_fold.append(np.full(len(fold["val"]), f_idx))
            st, en, dy = _coverage(frame, fold["val"])
            fold_reports.append({
                "fit_origins": len(fold["fit"]), "early_stop_origins": len(fold["stop"]),
                "val_origins": len(fold["val"]), "val_start": st.strftime("%Y-%m-%d"),
                "val_end": en.strftime("%Y-%m-%d"), "val_coverage_days": dy,
                "best_epochs": {f"t+{h}": entry["best_ep"] for h in HORIZONS},
                "global_backbone_cutoff": bucket.strftime("%Y-%m-%d"),
            })

        origins = np.concatenate(oof_orig)
        fold_ids = np.concatenate(oof_fold)
        horizon_strategy, blend_weights, hybrid_shrink = _optimize_blend_and_select(
            dam_id, info, origins, fold_ids, np.vstack(oof_lstm), np.vstack(oof_gbdt),
            BLEND_GRID_TRACK_A, rng,
        )

        # Deploy zero-shot from latest causal bucket <= dev_cutoff
        dep_bucket = _pick_bucket(ta_buckets, seg["dev_cutoff"])
        dep_entry = ta_cache[dep_bucket]
        fill_vals, sc_x, _ = _fit_preprocessing(raw, no_flow_cols, wu, seg["dev_end"], cap)
        dep_lstm = ReservoirLSTM(input_dim=len(no_flow_cols), hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=len(HORIZONS)).to(device)
        dep_lstm.load_state_dict(dep_entry["lstm_state"])
        dep_sc_y_raw = _dam_scaler_y_from_global(dep_entry["scaler_y_global"], cap)
        gbdt_bundle = {
            "models_mae": dep_entry["models_mae"],
            "models_huber": dep_entry["models_huber"],
            "huber_mix": GBDT_HUBER_MIX,
            "use_flows": False,
            "clean_extras": [],
            "scale_by_capacity": True,
        }
        kept, new_rep = _evaluate_and_save_dam(
            dam_id, info, results_by_dam[dam_id],
            training_mode="global_noflow_hybrid_zs",
            lstm_feature_cols=no_flow_cols,
            model=dep_lstm, scaler_x=sc_x, scaler_y_raw=dep_sc_y_raw, fill_values=fill_vals,
            gbdt_bundle=gbdt_bundle, blend_weights=blend_weights, hybrid_shrink=hybrid_shrink,
            horizon_strategy=horizon_strategy, fold_reports=fold_reports, val_origins_arr=origins,
            deploy_ep=0, global_cutoff_str=dep_bucket.strftime("%Y-%m-%d"), extra_cols=[], device=device,
        )
        if kept:
            results_by_dam[dam_id] = new_rep
            upgraded.append(dam_id)
        else:
            kept_v4.append(dam_id)

    # -------------------------------------------------------------------------
    # Track B: Long-history underperforming dams
    # -------------------------------------------------------------------------
    _log("\n=== Track B: Glitch-Filtered Hybrid LSTM + Physics-Engineered GBDT ===")
    tb_cuts = [
        *(f["stop_cutoff"] for d in TRACK_B_DAMS for f in all_dams[d]["seg"]["folds"]),
        *(all_dams[d]["seg"]["dev_cutoff"] for d in TRACK_B_DAMS),
    ]
    tb_buckets = _compute_needed_buckets(tb_cuts)
    tb_cache: dict[pd.Timestamp, dict[str, Any]] = {}
    for idx, b in enumerate(tb_buckets, start=1):
        b_str = b.strftime("%Y-%m-%d")
        pool = _collect_causal_pool(all_dams, b, CORE_HYDRO_FEATURES, use_flows=True, collect_tabular=False)
        lstm_state, best_ep, _ = _train_global_hybrid_lstm(
            pool["x_tr"], pool["y_tr_s"], pool["x_st"], pool["y_st_s"],
            seed=SEED + 3000 + idx * 17, device=device, tag=f"[core global {idx}/{len(tb_buckets)} <= {b_str}]",
        )
        tb_cache[b] = {"lstm_state": lstm_state, "scaler_y_global": pool["scaler_y_global"], "best_ep": best_ep}

    core_cols = list(CORE_HYDRO_FEATURES)
    for dam_id in TRACK_B_DAMS:
        info = all_dams[dam_id]
        frame, wu, seg, cap = info["frame"], info["warmup_rows"], info["seg"], info["capacity"]
        storage = frame["Current_Storage_TMC"].to_numpy(dtype=float)
        raw = frame[core_cols].to_numpy(dtype=float)
        base_seed = _seed_for_dam(dam_id)
        extras = _discover_clean_extras(frame, wu, seg["dev_end"])
        _log(f"\n--- [{dam_id}] clean_extras={extras} ---")

        # 1) Compare hybrid-loss LSTM modes: global_pretrained_ft vs per_dam_shared
        best_lstm_mode, best_lstm_oof, best_lstm_deltas, best_fold_eps, best_lstm_reports = None, -1e9, None, None, None
        for mode in ("global_pretrained_ft", "per_dam_shared"):
            is_g = mode == "global_pretrained_ft"
            oof_d, f_eps, f_reps, o_list, f_ids = [], [], [], [], []
            for f_idx, fold in enumerate(seg["folds"]):
                fit_o = _filter_glitch_origins(frame, fold["fit"], cap)
                _, _, scaled = _fit_preprocessing(raw, core_cols, wu, fold["stop_start"], cap)
                xf = _make_sequences(scaled, fit_o, SEQUENCE_LENGTH)
                xs = _make_sequences(scaled, fold["stop"], SEQUENCE_LENGTH)
                xv = _make_sequences(scaled, fold["val"], SEQUENCE_LENGTH)
                dfit = _target_matrix(frame, fit_o, "delta")
                stop = {"x": xs, "anchor": storage[fold["stop"]], "actual": np.clip(_target_matrix(frame, fold["stop"], "storage"), 0.0, cap)}

                if is_g:
                    bucket = _pick_bucket(tb_buckets, fold["stop_cutoff"])
                    entry = tb_cache[bucket]
                    scy_d = _dam_scaler_y_from_global(entry["scaler_y_global"], cap)
                    y_fs = entry["scaler_y_global"].transform(dfit / cap).astype(np.float32)
                    m, ep = _fit_hybrid_dam_lstm(
                        xf, y_fs, scy_d, base_seed + f_idx * 100, device, cap,
                        init_state=entry["lstm_state"], lr=FT_LR, wd=FT_WD, noise=FT_NOISE,
                        batch_size=FT_BATCH_SIZE, max_epochs=FT_MAX_EPOCHS, patience=FT_PATIENCE, stop=stop,
                    )
                    b_lbl = bucket.strftime("%Y-%m-%d")
                else:
                    scy_d = StandardScaler().fit(dfit)
                    y_fs = scy_d.transform(dfit).astype(np.float32)
                    m, ep = _fit_hybrid_dam_lstm(
                        xf, y_fs, scy_d, base_seed + 503 + f_idx * 100, device, cap,
                        init_state=None, lr=SCRATCH_LR, wd=SCRATCH_WD, noise=SCRATCH_NOISE,
                        batch_size=SCRATCH_BATCH_SIZE, max_epochs=SCRATCH_MAX_EPOCHS, patience=SCRATCH_PATIENCE, stop=stop,
                    )
                    b_lbl = None

                oof_d.append(_predict_deltas(m, xv, scy_d, device))
                f_eps.append(ep)
                o_list.append(fold["val"])
                f_ids.append(np.full(len(fold["val"]), f_idx))
                st, en, dy = _coverage(frame, fold["val"])
                f_reps.append({
                    "fit_origins": len(fit_o), "early_stop_origins": len(fold["stop"]),
                    "val_origins": len(fold["val"]), "val_start": st.strftime("%Y-%m-%d"),
                    "val_end": en.strftime("%Y-%m-%d"), "val_coverage_days": dy,
                    "best_epochs": {f"t+{h}": ep for h in HORIZONS},
                    **({"global_backbone_cutoff": b_lbl} if b_lbl is not None else {}),
                })
            d_mat = np.vstack(oof_d)
            origins = np.concatenate(o_list)
            act = np.clip(_target_matrix(frame, origins, "storage"), 0.0, cap)
            anc = storage[origins]
            sc_val = _composite_stop_score(act, np.clip(anc[:, None] + d_mat, 0.0, cap), anc, cap)
            _log(f"  [{dam_id}] LSTM {mode:20s} OOF composite={sc_val:+.2f}% fold_eps={f_eps}")
            if sc_val > best_lstm_oof:
                best_lstm_oof, best_lstm_mode, best_lstm_deltas, best_fold_eps, best_lstm_reports = sc_val, mode, d_mat, f_eps, f_reps

        # 2) Physics-engineered LightGBM (MAE + Huber 50/50) on exact same CV folds
        oof_gbdt, all_iters, o_list, f_ids = [], [], [], []
        for f_idx, fold in enumerate(seg["folds"]):
            fit_o = _filter_glitch_origins(frame, fold["fit"], cap)
            x_tr_t = build_tabular_batch_features(frame, fit_o, cap, clean_extras=extras, use_flows=True)
            x_st_t = build_tabular_batch_features(frame, fold["stop"], cap, clean_extras=extras, use_flows=True)
            x_va_t = build_tabular_batch_features(frame, fold["val"], cap, clean_extras=extras, use_flows=True)
            y_tr_t = _target_matrix(frame, fit_o, "delta")
            y_st_t = _target_matrix(frame, fold["stop"], "delta")
            m_mae, m_hub, b_iters = _train_lgbm_pair(
                x_tr_t, y_tr_t, x_st_t, y_st_t,
                seed=base_seed + f_idx * 37, num_leaves=15,
                min_child_samples=max(20, len(fit_o) // 80),
            )
            all_iters.append(b_iters)
            oof_gbdt.append(_predict_lgbm_pair(m_mae, m_hub, x_va_t, scale_cap=1.0))
            o_list.append(fold["val"])
            f_ids.append(np.full(len(fold["val"]), f_idx))

        gbdt_oof_mat = np.vstack(oof_gbdt)
        origins = np.concatenate(o_list)
        fold_ids = np.concatenate(f_ids)
        act_o = np.clip(_target_matrix(frame, origins, "storage"), 0.0, cap)
        anc_o = storage[origins]
        gbdt_sc = _composite_stop_score(act_o, np.clip(anc_o[:, None] + gbdt_oof_mat, 0.0, cap), anc_o, cap)
        _log(f"  [{dam_id}] GBDT (MAE+Huber)       OOF composite={gbdt_sc:+.2f}% iters={all_iters}")

        # 3) Optimize per-horizon blend & shrink strictly on OOF CV
        rng = np.random.default_rng(base_seed)
        horizon_strategy, blend_weights, hybrid_shrink = _optimize_blend_and_select(
            dam_id, info, origins, fold_ids, best_lstm_deltas, gbdt_oof_mat, BLEND_GRID_TRACK_B, rng,
        )

        # 4) Deployment refit on full glitch-filtered dev origins
        dep_origins = _filter_glitch_origins(frame, seg["deployment"], cap)
        fill_vals, sc_x, scaled_dep = _fit_preprocessing(raw, core_cols, wu, seg["dev_end"], cap)
        x_dep_seq = _make_sequences(scaled_dep, dep_origins, SEQUENCE_LENGTH)
        y_dep_raw = _target_matrix(frame, dep_origins, "delta")

        med_ep = int(round(float(np.median(best_fold_eps))))
        if best_lstm_mode == "global_pretrained_ft":
            dep_ep = max(0, med_ep)
            dep_bucket = _pick_bucket(tb_buckets, seg["dev_cutoff"])
            dep_entry = tb_cache[dep_bucket]
            dep_sc_y_raw = _dam_scaler_y_from_global(dep_entry["scaler_y_global"], cap)
            y_dep_s = dep_entry["scaler_y_global"].transform(y_dep_raw / cap).astype(np.float32)
            dep_lstm, used_ep = _fit_hybrid_dam_lstm(
                x_dep_seq, y_dep_s, dep_sc_y_raw, base_seed + 1000, device, cap,
                init_state=dep_entry["lstm_state"], lr=FT_LR, wd=FT_WD, noise=FT_NOISE,
                batch_size=FT_BATCH_SIZE, max_epochs=FT_MAX_EPOCHS, patience=FT_PATIENCE, fixed_epochs=dep_ep,
            )
            g_cut_str = dep_bucket.strftime("%Y-%m-%d")
        else:
            dep_ep = max(1, med_ep)
            dep_sc_y_raw = StandardScaler().fit(y_dep_raw)
            y_dep_s = dep_sc_y_raw.transform(y_dep_raw).astype(np.float32)
            dep_lstm, used_ep = _fit_hybrid_dam_lstm(
                x_dep_seq, y_dep_s, dep_sc_y_raw, base_seed + 1000, device, cap,
                init_state=None, lr=SCRATCH_LR, wd=SCRATCH_WD, noise=SCRATCH_NOISE,
                batch_size=SCRATCH_BATCH_SIZE, max_epochs=SCRATCH_MAX_EPOCHS, patience=SCRATCH_PATIENCE, fixed_epochs=dep_ep,
            )
            g_cut_str = None

        dep_iters = [max(30, int(round(float(np.median([it[i] for it in all_iters])) * 1.1))) for i in range(len(HORIZONS))]
        x_dep_tab = build_tabular_batch_features(frame, dep_origins, cap, clean_extras=extras, use_flows=True)
        m_mae_dep, m_hub_dep, _ = _train_lgbm_pair(
            x_dep_tab, y_dep_raw, None, None,
            seed=base_seed + 2000, num_leaves=15,
            min_child_samples=max(20, len(dep_origins) // 80),
            n_estimators=dep_iters,
        )
        gbdt_bundle = {
            "models_mae": m_mae_dep,
            "models_huber": m_hub_dep,
            "huber_mix": GBDT_HUBER_MIX,
            "use_flows": True,
            "clean_extras": extras,
            "scale_by_capacity": False,
        }

        kept, new_rep = _evaluate_and_save_dam(
            dam_id, info, results_by_dam[dam_id],
            training_mode=f"hybrid_{best_lstm_mode}_gbdt",
            lstm_feature_cols=core_cols,
            model=dep_lstm, scaler_x=sc_x, scaler_y_raw=dep_sc_y_raw, fill_values=fill_vals,
            gbdt_bundle=gbdt_bundle, blend_weights=blend_weights, hybrid_shrink=hybrid_shrink,
            horizon_strategy=horizon_strategy, fold_reports=best_lstm_reports, val_origins_arr=origins,
            deploy_ep=used_ep, global_cutoff_str=g_cut_str, extra_cols=extras, device=device,
        )
        if kept:
            results_by_dam[dam_id] = new_rep
            upgraded.append(dam_id)
        else:
            kept_v4.append(dam_id)

    # -------------------------------------------------------------------------
    # Merge updated results into training_summary.json & republish CSV
    # -------------------------------------------------------------------------
    merged_results = [results_by_dam[d] for d in sorted(results_by_dam)]
    summary["run_id"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    summary["results"] = merged_results
    summary["last_targeted_upgrade"] = {
        "script": "train/improve_underperforming.py",
        "elapsed_seconds": round(time.time() - _T0, 1),
        "target_dams": list(TARGET_DAMS),
        "upgraded_dams": upgraded,
        "kept_v4_dams": kept_v4,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_path = write_evaluation_csv(summary)
    _log(f"DONE in {time.time() - _T0:.1f}s | upgraded={upgraded} | kept_v4={kept_v4} | csv={csv_path}")


if __name__ == "__main__":
    main()
