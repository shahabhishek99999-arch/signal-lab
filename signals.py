from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd

@dataclass
class VolSignalConfig:
    vol_window: int = 20
    vol_min_periods: int = 10
    vol_percentile: float = 0.2


@dataclass
class ExitConfig:
    max_holding_days: int = 20
    exit_vol_percentile: float = 0.5
    trailing_stop_pct: float = None


def compute_rolling_vol(returns: pd.Series, config: VolSignalConfig) -> pd.Series:
    daily_vol = returns.rolling(window=config.vol_window, min_periods=config.vol_min_periods).std()
    ann_vol = daily_vol * np.sqrt(252)
    ann_vol.name = "ann_vol"
    return ann_vol


def compute_vol_thresholds(vol: pd.Series, config: VolSignalConfig) -> Dict[str, float]:
    low_vol_threshold = np.nanpercentile(vol.dropna(), config.vol_percentile * 100)
    median_vol = np.nanpercentile(vol.dropna(), 50)
    return {"low_vol_threshold": low_vol_threshold, "median_vol": median_vol}


def generate_entry_exit_signals(vol: pd.Series, config: VolSignalConfig, exit_config: ExitConfig) -> Tuple[pd.Series, pd.Series]:
    thresholds = compute_vol_thresholds(vol, config)
    low_th = thresholds["low_vol_threshold"]
    exit_vol_th = np.nanpercentile(vol.dropna(), exit_config.exit_vol_percentile * 100)
    low_vol_regime = (vol <= low_th).astype(int)
    high_vol_regime = (vol >= exit_vol_th).astype(int)
    entry_signal = (low_vol_regime.diff() == 1).astype(int)
    entry_signal.iloc[0] = 0
    position = 0
    holding_days = 0
    exit_signal = pd.Series(0, index=vol.index, name="exit_signal")
    for i, date in enumerate(vol.index):
        e = entry_signal.iloc[i]
        hv = high_vol_regime.iloc[i]
        if position == 0:
            holding_days = 0
            if e == 1:
                position = 1
        else:
            holding_days += 1
            if hv == 1 or holding_days >= exit_config.max_holding_days:
                exit_signal.iloc[i] = 1
                position = 0
                holding_days = 0
    exit_signal.name = "exit_signal"
    entry_signal.name = "entry_signal"
    return entry_signal, exit_signal
