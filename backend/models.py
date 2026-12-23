import os
import glob
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Sequence

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "train", "models")
FEATURES_DIR = os.path.join(PROJECT_ROOT, "data", "features")
IMD_DIR = os.path.join(PROJECT_ROOT, "data", "imd_data")
EVAL_RESULTS_PATH = os.path.join(PROJECT_ROOT, "evaluation", "evaluation_results.csv")

# Reservoir structural metadata
DAM_METADATA: Dict[str, Dict[str, Any]] = {
    "almatti": {
        "id": "almatti",
        "name": "Almatti Dam (Lal Bahadur Shastri Sagar)",
        "short_name": "Almatti",
        "basin": "Krishna",
        "sub_basin": "Middle Krishna",
        "river": "Krishna River",
        "district": "Vijayapura / Bagalkote",
        "full_reservoir_level_ft": 1708.0,
        "gross_capacity_tmc": 123.08,
        "live_capacity_tmc": 123.08,
        "purpose": "Irrigation, Hydropower (290 MW), Drinking Water",
        "coordinates": {"lat": 16.331, "lon": 75.888}
    },
    "bhadra": {
        "id": "bhadra",
        "name": "Bhadra Dam (Lakkavalli)",
        "short_name": "Bhadra",
        "basin": "Krishna",
        "sub_basin": "Tungabhadra",
        "river": "Bhadra River",
        "district": "Chikkamagaluru",
        "full_reservoir_level_ft": 2158.0,
        "gross_capacity_tmc": 71.50,
        "live_capacity_tmc": 71.50,
        "purpose": "Irrigation & Hydropower",
        "coordinates": {"lat": 13.702, "lon": 75.642}
    },
    "hemavathy": {
        "id": "hemavathy",
        "name": "Hemavathy Reservoir (Gorur)",
        "short_name": "Hemavathy",
        "basin": "Cauvery",
        "sub_basin": "Upper Cauvery",
        "river": "Hemavathi River",
        "district": "Hassan",
        "full_reservoir_level_ft": 2922.0,
        "gross_capacity_tmc": 37.10,
        "live_capacity_tmc": 37.10,
        "purpose": "Irrigation & Drinking Water",
        "coordinates": {"lat": 12.909, "lon": 76.053}
    },
    "kabini": {
        "id": "kabini",
        "name": "Kabini Reservoir (Beechanahalli)",
        "short_name": "Kabini",
        "basin": "Cauvery",
        "sub_basin": "Kabini Sub-basin",
        "river": "Kabini River",
        "district": "Mysuru",
        "full_reservoir_level_ft": 2284.0,
        "gross_capacity_tmc": 19.50,
        "live_capacity_tmc": 19.50,
        "purpose": "Cauvery Basin Irrigation & Bengaluru Water",
        "coordinates": {"lat": 11.973, "lon": 76.353}
    },
    "krsagara": {
        "id": "krsagara",
        "name": "Krishna Raja Sagara Dam (KRS)",
        "short_name": "KRS Dam",
        "basin": "Cauvery",
        "sub_basin": "Upper Cauvery",
        "river": "Cauvery River",
        "district": "Mandya",
        "full_reservoir_level_ft": 124.8, # Gauge height in ft above bed level (RL 752m)
        "gross_capacity_tmc": 105.79,
        "live_capacity_tmc": 105.79,
        "purpose": "Bengaluru Drinking Water & Cauvery Delta Irrigation",
        "coordinates": {"lat": 12.424, "lon": 76.572}
    },
    "linganamakki": {
        "id": "linganamakki",
        "name": "Linganamakki Dam",
        "short_name": "Linganamakki",
        "basin": "Sharavathi (West Flowing)",
        "sub_basin": "Sharavathi Basin",
        "river": "Sharavathi River",
        "district": "Shivamogga",
        "full_reservoir_level_ft": 1819.0,
        "gross_capacity_tmc": 156.61,
        "live_capacity_tmc": 156.61,
        "purpose": "Sharavathi Hydroelectric Project (Jog Falls)",
        "coordinates": {"lat": 14.197, "lon": 74.843}
    },
    "malaprabha": {
        "id": "malaprabha",
        "name": "Malaprabha Reservoir (Renuka Sagar / Saundatti)",
        "short_name": "Malaprabha",
        "basin": "Krishna",
        "sub_basin": "Malaprabha Sub-basin",
        "river": "Malaprabha River",
        "district": "Belagavi",
        "full_reservoir_level_ft": 2079.5,
        "gross_capacity_tmc": 37.73,
        "live_capacity_tmc": 37.73,
        "purpose": "Irrigation for North Karnataka",
        "coordinates": {"lat": 15.823, "lon": 75.118}
    },
    "supa": {
        "id": "supa",
        "name": "Supa Dam (Kalinadi Hydro)",
        "short_name": "Supa",
        "basin": "Kali (West Flowing)",
        "sub_basin": "Kalinadi",
        "river": "Kali River",
        "district": "Uttara Kannada",
        "full_reservoir_level_ft": 1850.0,
        "gross_capacity_tmc": 147.53,
        "live_capacity_tmc": 147.53,
        "purpose": "Kalinadi Hydroelectric Project (100 MW)",
        "coordinates": {"lat": 15.275, "lon": 74.526}
    },
    "tungabhadra": {
        "id": "tungabhadra",
        "name": "Tungabhadra Dam (Pampa Sagar)",
        "short_name": "Tungabhadra",
        "basin": "Krishna",
        "sub_basin": "Tungabhadra",
        "river": "Tungabhadra River",
        "district": "Vijayanagara / Hosapete",
        "full_reservoir_level_ft": 1633.0,
        "gross_capacity_tmc": 100.80,
        "live_capacity_tmc": 100.80,
        "purpose": "Inter-state Irrigation (Karnataka & Andhra)",
        "coordinates": {"lat": 15.263, "lon": 76.335}
    },
    "vanivilasa_sagar": {
        "id": "vanivilasa_sagar",
        "name": "Vani Vilasa Sagara (Mari Kanive)",
        "short_name": "Vani Vilasa",
        "basin": "Krishna (Vedavathi)",
        "sub_basin": "Vedavathi Basin",
        "river": "Vedavathi River",
        "district": "Chitradurga",
        "full_reservoir_level_ft": 130.0, # Gauge height in ft
        "gross_capacity_tmc": 30.40,
        "live_capacity_tmc": 30.40,
        "purpose": "Drought-prone Chitradurga Irrigation & Heritage Dam",
        "coordinates": {"lat": 13.987, "lon": 76.489}
    }
}

class ReservoirLSTM(nn.Module):
    """Deep PyTorch Delta-LSTM Architecture matching checkpoints."""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, output_dim: int = 4):
        super(ReservoirLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return out


class IndependentHorizonLSTM(nn.Module):
    """Four separately parameterized LSTMs with the legacy Nx4 output shape."""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.horizons = (1, 7, 14, 30)
        self.models = nn.ModuleDict({
            f"h{horizon}": ReservoirLSTM(input_dim, hidden_dim, num_layers, output_dim=1)
            for horizon in self.horizons
        })

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.models[f"h{horizon}"](x) for horizon in self.horizons], dim=-1)


def _col_array(df: pd.DataFrame, col: str) -> np.ndarray:
    """Safely extract a numeric column as a float64 numpy array."""
    if col not in df.columns:
        return np.zeros(len(df), dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)


def build_tabular_batch_features(
    frame: pd.DataFrame,
    origins: np.ndarray,
    capacity: float,
    clean_extras: Sequence[str] = (),
    use_flows: bool = True,
    window_len: int = 14,
) -> np.ndarray:
    """Compute strictly causal window-aggregated tabular features for a batch of origins.

    Uses only the ``window_len`` rows ending at each origin ``i`` (``[i-window_len+1..i]``)
    so training and ``ForecastService`` inference share identical feature math.
    """
    cap = max(float(capacity), 1e-6)
    idx = np.asarray(origins, dtype=np.int64)

    s = _col_array(frame, "Current_Storage_TMC") / cap
    s1 = _col_array(frame, "storage_lag_1") / cap
    s2 = _col_array(frame, "storage_lag_2") / cap
    s7 = _col_array(frame, "storage_lag_7") / cap
    s14 = _col_array(frame, "storage_lag_14") / cap
    s30 = _col_array(frame, "storage_lag_30") / cap
    rain = _col_array(frame, "RAINFALL")
    r3 = _col_array(frame, "rain_roll_mean_3d")
    r7 = _col_array(frame, "rain_roll_mean_7d")
    r14 = _col_array(frame, "rain_roll_mean_14d")
    r30 = _col_array(frame, "rain_roll_mean_30d")
    sin_d = _col_array(frame, "sin_doy")
    cos_d = _col_array(frame, "cos_doy")
    mon = _col_array(frame, "is_monsoon")

    sin2 = 2.0 * sin_d * cos_d
    cos2 = cos_d * cos_d - sin_d * sin_d

    d1 = s - s1
    d2 = (s - s2) / 2.0
    d7 = (s - s7) / 7.0
    d14 = (s - s14) / 14.0
    d30 = (s - s30) / 30.0
    accel_7 = d1 - d7
    accel_30 = d7 - d30
    headroom = 1.0 - s

    w_s_std = np.array([np.std(s[max(0, i - window_len + 1):i + 1]) for i in idx], dtype=np.float64)
    w_s_max = np.array([np.max(s[max(0, i - window_len + 1):i + 1]) for i in idx], dtype=np.float64)
    w_s_min = np.array([np.min(s[max(0, i - window_len + 1):i + 1]) for i in idx], dtype=np.float64)
    w_r_max = np.array([np.max(rain[max(0, i - window_len + 1):i + 1]) for i in idx], dtype=np.float64)

    cols: List[np.ndarray] = [
        s[idx], headroom[idx], s1[idx], s7[idx], s14[idx], s30[idx],
        d1[idx], d2[idx], d7[idx], d14[idx], d30[idx],
        accel_7[idx], accel_30[idx],
        w_s_std, w_s_max, w_s_min,
        rain[idx], r3[idx], r7[idx], r14[idx], r30[idx], w_r_max,
        sin_d[idx], cos_d[idx], sin2[idx], cos2[idx], mon[idx],
    ]

    if use_flows:
        c_to_frac = 8.64e-5 / cap  # 1 cusec = 86,400 ft^3/s = 8.64e-5 TMC/day
        inf = _col_array(frame, "Inflow (Cusecs)")
        outf = _col_array(frame, "Outflow to River (Cusecs)")
        cw = _col_array(frame, "Canal Withdrawal (Cusecs)")
        net_flow = (inf - outf - cw) * c_to_frac
        w_net_3d = np.array([np.mean(net_flow[max(0, i - 2):i + 1]) for i in idx], dtype=np.float64)
        w_net_mean = np.array([np.mean(net_flow[max(0, i - window_len + 1):i + 1]) for i in idx], dtype=np.float64)
        w_inf_max = np.array([np.max(inf[max(0, i - window_len + 1):i + 1]) * c_to_frac for i in idx], dtype=np.float64)
        cols.extend([
            inf[idx] * c_to_frac,
            outf[idx] * c_to_frac,
            cw[idx] * c_to_frac,
            net_flow[idx],
            w_net_3d,
            w_net_mean,
            w_inf_max,
            _col_array(frame, "inflow_roll_mean_3d")[idx] * c_to_frac,
            _col_array(frame, "inflow_roll_mean_7d")[idx] * c_to_frac,
            _col_array(frame, "inflow_roll_mean_14d")[idx] * c_to_frac,
        ])

    for extra_col in clean_extras:
        cols.append(_col_array(frame, extra_col)[idx])

    mat = np.column_stack(cols)
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_tabular_window_features(
    window_df: pd.DataFrame,
    capacity: float,
    clean_extras: Sequence[str] = (),
    use_flows: bool = True,
) -> np.ndarray:
    """Compute the ``(1, F)`` tabular feature vector for a single forecast window."""
    if window_df.empty:
        raise ValueError("window_df must contain at least one row")
    last_idx = np.array([len(window_df) - 1], dtype=np.int64)
    return build_tabular_batch_features(
        window_df,
        last_idx,
        capacity=capacity,
        clean_extras=clean_extras,
        use_flows=use_flows,
        window_len=len(window_df),
    )
