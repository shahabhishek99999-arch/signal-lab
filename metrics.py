from typing import Dict
import numpy as np
import pandas as pd
import vectorbt as vbt


def compute_basic_metrics(equity_curve: pd.Series, benchmark_equity: pd.Series, risk_free_rate: float = 0.0, freq: str = "1D") -> Dict[str, float]:
    if equity_curve.empty:
        raise ValueError("Equity curve is empty.")
    ret = equity_curve.pct_change().dropna()
    bench_ret = benchmark_equity.pct_change().dropna()
    if freq == "1D":
        periods_per_year = 252
    elif freq == "1W":
        periods_per_year = 52
    elif freq == "1M":
        periods_per_year = 12
    else:
        periods_per_year = 252
    total_return = equity_curve.iloc[-1] / equity_curve.iloc[0] - 1
    ann_return = (1 + total_return) ** (periods_per_year / len(ret)) - 1
    excess_ret = ret - risk_free_rate / periods_per_year
    sharpe = np.sqrt(periods_per_year) * excess_ret.mean() / (excess_ret.std() + 1e-12)
    cum_max = equity_curve.cummax()
    drawdown = equity_curve / cum_max - 1
    max_dd = drawdown.min()
    bench_total_return = benchmark_equity.iloc[-1] / benchmark_equity.iloc[0] - 1
    return {
        "total_return": float(total_return),
        "annualized_return": float(ann_return),
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(max_dd),
        "benchmark_total_return": float(bench_total_return),
    }


def compute_trade_metrics(portfolio: vbt.Portfolio) -> Dict[str, float]:
    trades = portfolio.trades
    if trades.count() == 0:
        return {"num_trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "avg_trade_return": 0.0}
    trade_returns = trades.returns
    wins = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns < 0]
    win_rate = len(wins) / len(trade_returns) if len(trade_returns) > 0 else 0.0
    gross_profit = wins.sum() if len(wins) > 0 else 0.0
    gross_loss = -losses.sum() if len(losses) > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    avg_trade_return = trade_returns.mean()
    return {
        "num_trades": int(trades.count()),
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "avg_trade_return": float(avg_trade_return),
    }
