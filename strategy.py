from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd
import vectorbt as vbt

@dataclass
class StrategyConfig:
    initial_capital: float = 100000.0
    vol_window: int = 20
    vol_percentile: float = 0.2
    max_holding_days: int = 20
    exit_vol_percentile: float = 0.5
    position_size_pct: float = 0.25
    fee_per_trade_pct: float = 0.0005
    slippage_pct: float = 0.0005
    premium_scaler: float = 0.5


def proxy_straddle_return(returns: pd.Series, entry_signal: pd.Series, exit_signal: pd.Series, vol: pd.Series, config: StrategyConfig) -> pd.Series:
    idx = returns.index
    pnl = pd.Series(0.0, index=idx, name="straddle_pnl_proxy")
    in_position = False
    remaining_theta = 0.0
    daily_theta = 0.0
    for i, date in enumerate(idx):
        r = returns.iloc[i]
        e = entry_signal.iloc[i]
        x = exit_signal.iloc[i]
        sigma = vol.iloc[i]
        if not in_position and e == 1:
            premium = config.premium_scaler * sigma / np.sqrt(252)
            remaining_theta = premium
            daily_theta = premium / max(config.max_holding_days, 1)
            pnl.iloc[i] -= premium
            in_position = True
            continue
        if in_position:
            day_pnl = abs(r) - daily_theta
            remaining_theta = max(remaining_theta - daily_theta, 0.0)
            pnl.iloc[i] += day_pnl
            if x == 1:
                in_position = False
                remaining_theta = 0.0
                daily_theta = 0.0
    return pnl


def build_vectorbt_portfolio(straddle_pnl_proxy: pd.Series, entry_signal: pd.Series, exit_signal: pd.Series, config: StrategyConfig) -> vbt.Portfolio:
    idx = straddle_pnl_proxy.index
    price = pd.Series(1.0, index=idx, name="dummy_price")
    entries = entry_signal.astype(bool)
    exits = exit_signal.astype(bool)
    allocation = config.position_size_pct
    returns = pd.Series(0.0, index=idx, name="proxy_ret")
    in_trade = False
    for i, date in enumerate(idx):
        e = entries.iloc[i]
        x = exits.iloc[i]
        if e and not in_trade:
            in_trade = True
            returns.iloc[i] += straddle_pnl_proxy.iloc[i] * allocation
        elif in_trade:
            returns.iloc[i] += straddle_pnl_proxy.iloc[i] * allocation
            if x:
                in_trade = False
    returns = returns.fillna(0.0)
    close = price.copy()
    close.iloc[1:] = (1 + returns.iloc[1:]).cumprod()
    entries_vbt = entries
    exits_vbt = exits
    pf = vbt.Portfolio.from_signals(
        close=close,
        entries=entries_vbt,
        exits=exits_vbt,
        init_cash=config.initial_capital,
        fees=config.fee_per_trade_pct,
        slippage=config.slippage_pct,
        direction="longonly",
        freq="1D",
        upon_opposite_entry="close",
    )
    return pf


def run_strategy_pipeline(prices: pd.Series, returns: pd.Series, vol: pd.Series, entry_signal: pd.Series, exit_signal: pd.Series, config: StrategyConfig) -> Dict[str, object]:
    straddle_pnl_proxy = proxy_straddle_return(returns=returns, entry_signal=entry_signal, exit_signal=exit_signal, vol=vol, config=config)
    pf = build_vectorbt_portfolio(straddle_pnl_proxy=straddle_pnl_proxy, entry_signal=entry_signal, exit_signal=exit_signal, config=config)
    benchmark = vbt.Portfolio.from_holding(
        close=prices,
        init_cash=config.initial_capital,
        fees=config.fee_per_trade_pct,
        slippage=config.slippage_pct,
        freq="1D",
    )
    return {"straddle_pnl_proxy": straddle_pnl_proxy, "portfolio": pf, "benchmark": benchmark}
