import os, textwrap, json
os.makedirs('volatility-options-strategy/src', exist_ok=True)
os.makedirs('volatility-options-strategy/notebooks', exist_ok=True)

files = {}

files['volatility-options-strategy/requirements.txt'] = """yfinance==0.2.52
pandas==2.2.1
numpy==1.26.4
vectorbt==0.25.3
matplotlib==3.8.4
seaborn==0.13.2
plotly==5.20.0
jupyter==1.0.0
"""

files['volatility-options-strategy/src/data_loader.py'] = """from typing import Tuple
import pandas as pd
import yfinance as yf

def download_ohlcv(ticker: str = "SPY", start: str = "2010-01-01", end: str = None, interval: str = "1d") -> pd.DataFrame:
    data = yf.download(ticker, start=start, end=end, interval=interval, auto_adjust=False)
    if data.empty:
        raise ValueError(f"No data returned for ticker {ticker}.")
    data = data.sort_index()
    return data


def get_adj_close_and_returns(ticker: str = "SPY", start: str = "2010-01-01", end: str = None, interval: str = "1d") -> Tuple[pd.Series, pd.Series]:
    df = download_ohlcv(ticker=ticker, start=start, end=end, interval=interval)
    if "Adj Close" in df.columns:
        adj_close = df["Adj Close"].copy()
    else:
        adj_close = df["Close"].copy()
    adj_close.name = ticker
    log_returns = (adj_close / adj_close.shift(1)).apply(lambda x: 0.0 if pd.isna(x) else pd.np.log(x))
    log_returns.name = f"{ticker}_log_ret"
    return adj_close, log_returns
"""

files['volatility-options-strategy/src/signals.py'] = """from dataclasses import dataclass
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
"""

files['volatility-options-strategy/src/strategy.py'] = """from dataclasses import dataclass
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
"""

files['volatility-options-strategy/src/metrics.py'] = """from typing import Dict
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
"""

files['volatility-options-strategy/src/visualization.py'] = """from typing import Optional, Dict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.style.use("seaborn-v0_8")


def plot_equity_vs_benchmark(equity: pd.Series, benchmark_equity: pd.Series, title: str = "Strategy vs Benchmark Equity Curve"):
    fig, ax = plt.subplots(figsize=(12, 6))
    equity.plot(ax=ax, label="Strategy")
    benchmark_equity.plot(ax=ax, label="Benchmark (Buy & Hold)", alpha=0.7)
    ax.set_title(title)
    ax.set_ylabel("Equity")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()


def plot_drawdown(equity: pd.Series, title: str = "Strategy Drawdown"):
    cum_max = equity.cummax()
    drawdown = equity / cum_max - 1
    fig, ax = plt.subplots(figsize=(12, 4))
    drawdown.plot(ax=ax, color="red")
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.grid(True)
    plt.tight_layout()


def plot_vol_and_signals(vol: pd.Series, entry_signal: pd.Series, exit_signal: pd.Series, thresholds: Optional[Dict[str, float]] = None, title: str = "Volatility and Entry/Exit Signals"):
    fig, ax = plt.subplots(figsize=(12, 6))
    vol.plot(ax=ax, label="Annualized Volatility", color="blue")
    ax.scatter(vol.index[entry_signal == 1], vol[entry_signal == 1], marker="^", color="green", label="Entry")
    ax.scatter(vol.index[exit_signal == 1], vol[exit_signal == 1], marker="v", color="red", label="Exit")
    if thresholds is not None:
        low_th = thresholds.get("low_vol_threshold", None)
        med_th = thresholds.get("median_vol", None)
        if low_th is not None:
            ax.axhline(low_th, color="gray", linestyle="--", alpha=0.7, label="Low Vol Threshold")
        if med_th is not None:
            ax.axhline(med_th, color="orange", linestyle="--", alpha=0.7, label="Median Vol")
    ax.set_title(title)
    ax.set_ylabel("Annualized Volatility")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()


def plot_return_distribution(returns: pd.Series, title: str = "Strategy Daily Returns Distribution"):
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(returns.dropna(), kde=True, ax=ax, bins=50)
    ax.set_title(title)
    ax.set_xlabel("Daily Return")
    plt.tight_layout()
"""

files['volatility-options-strategy/README.md'] = """# Volatility-Based Options Strategy using Straddles and Strangles (Proxy)

This repository implements a systematic, volatility-timing options strategy that enters long volatility using a straddle/strangle proxy when realized volatility is abnormally compressed and exits when volatility normalizes or after a predefined holding period.

The implementation is research-grade, modular, and suitable as a foundation for hedge-fund style systematic options research.

## Strategy Overview

The core idea is to exploit volatility mean reversion.

1. Identify low-volatility regimes using rolling realized volatility.
2. Enter a long volatility position when volatility is in a low percentile regime.
3. Exit when volatility expands back toward its median or higher, or a maximum holding period is reached.

Because this project focuses on signal design and portfolio behavior, it uses SPY daily data and an explicit straddle payoff proxy rather than full options surfaces.

## Methodology

### Data

- Underlying: SPDR S&P 500 ETF (SPY).
- Source: yfinance.
- Frequency: Daily.
- Price: Adjusted close.
- Returns: Log returns.

### Volatility Signal

We estimate realized volatility as rolling standard deviation of daily returns over a configurable window, annualized under a 252-day convention.

Low-vol regimes are defined via percentiles:

- Low volatility regime: bottom 20 percent of the realized volatility distribution.
- Exit threshold: median realized volatility.

### Strategy Logic

Entry: enter a position when annualized realized volatility transitions into the low-volatility regime.

Exit: exit when realized volatility exceeds the exit percentile or when the position has been held longer than a maximum holding period.

### Straddle/Strangle Proxy

We use a PnL proxy for long volatility. On entry day we pay a premium proportional to entry volatility scaled by a premium scaler and the square root of time. While in position, daily PnL approximates the absolute return minus a fixed daily theta. On exit, any remaining theta is extinguished.

This proxy captures key features of long straddle or strangle exposure: long gamma, negative theta, and sensitivity to entry volatility level.

### Portfolio Construction and Backtesting

We use vectorbt to construct a portfolio with configurable initial capital, position sizing, fees, and slippage. The benchmark is a buy-and-hold SPY portfolio with identical initial capital and cost assumptions.

## Project Structure

volatility-options-strategy/
│
├── README.md
├── requirements.txt
├── notebooks/
│   └── strategy_research.ipynb
└── src/
    ├── data_loader.py
    ├── signals.py
    ├── strategy.py
    ├── metrics.py
    └── visualization.py

## How to Run

Create a virtual environment and install dependencies.

```bash
pip install -r requirements.txt
```

Start Jupyter and open the research notebook.

```bash
jupyter notebook notebooks/strategy_research.ipynb
```

## Metrics

The following metrics are computed.

- Total Return
- Annualized Return
- Sharpe Ratio
- Max Drawdown
- Win Rate
- Profit Factor

## Disclaimer

This repository is for research and educational purposes only and does not constitute investment advice.
"""

nb_cells = []

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"import os\n",
"import sys\n",
"import numpy as np\n",
"import pandas as pd\n",
"import matplotlib.pyplot as plt\n",
"import seaborn as sns\n",
"import vectorbt as vbt\n",
"project_root = os.path.abspath(os.path.join('..'))\n",
"src_path = os.path.join(project_root, 'src')\n",
"if src_path not in sys.path:\n",
"    sys.path.append(src_path)\n",
"from data_loader import get_adj_close_and_returns\n",
"from signals import VolSignalConfig, ExitConfig, compute_rolling_vol, compute_vol_thresholds, generate_entry_exit_signals\n",
"from strategy import StrategyConfig, run_strategy_pipeline\n",
"from metrics import compute_basic_metrics, compute_trade_metrics\n",
"from visualization import plot_equity_vs_benchmark, plot_drawdown, plot_vol_and_signals, plot_return_distribution\n",
"plt.style.use('seaborn-v0_8')\n",
"sns.set()\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": [
"# Volatility-Based Options Strategy using Straddle Proxy\n",
"\n",
"This notebook documents a volatility-timing strategy that seeks to buy volatility when realized volatility is compressed and monetize subsequent expansions using a straddle-style proxy payoff.\n"
]})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"ticker = 'SPY'\n",
"start_date = '2010-01-01'\n",
"end_date = None\n",
"adj_close, log_returns = get_adj_close_and_returns(ticker=ticker, start=start_date, end=end_date, interval='1d')\n",
"data = pd.DataFrame({'price': adj_close, 'log_ret': log_returns}).dropna()\n",
"data.tail()\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"vol_cfg = VolSignalConfig(vol_window=20, vol_min_periods=10, vol_percentile=0.2)\n",
"data['ann_vol'] = compute_rolling_vol(returns=data['log_ret'], config=vol_cfg)\n",
"vol_thresholds = compute_vol_thresholds(vol=data['ann_vol'], config=vol_cfg)\n",
"vol_thresholds\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"exit_cfg = ExitConfig(max_holding_days=20, exit_vol_percentile=0.5)\n",
"entry_signal, exit_signal = generate_entry_exit_signals(vol=data['ann_vol'], config=vol_cfg, exit_config=exit_cfg)\n",
"data['entry'] = entry_signal\n",
"data['exit'] = exit_signal\n",
"data[['price', 'ann_vol', 'entry', 'exit']].tail(15)\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"strat_cfg = StrategyConfig(initial_capital=100000.0, vol_window=vol_cfg.vol_window, vol_percentile=vol_cfg.vol_percentile, max_holding_days=exit_cfg.max_holding_days, exit_vol_percentile=exit_cfg.exit_vol_percentile, position_size_pct=0.25, fee_per_trade_pct=0.0005, slippage_pct=0.0005, premium_scaler=0.5)\n",
"results = run_strategy_pipeline(prices=data['price'], returns=data['log_ret'], vol=data['ann_vol'], entry_signal=data['entry'], exit_signal=data['exit'], config=strat_cfg)\n",
"straddle_pnl_proxy = results['straddle_pnl_proxy']\n",
"pf = results['portfolio']\n",
"benchmark_pf = results['benchmark']\n",
"equity = pf.value()\n",
"benchmark_equity = benchmark_pf.value()\n",
"equity.tail()\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"perf_metrics = compute_basic_metrics(equity_curve=equity, benchmark_equity=benchmark_equity, risk_free_rate=0.0, freq='1D')\n",
"trade_metrics = compute_trade_metrics(pf)\n",
"perf_metrics, trade_metrics\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"plot_equity_vs_benchmark(equity=equity, benchmark_equity=benchmark_equity, title='Volatility Strategy vs SPY Buy & Hold')\n",
"plt.show()\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"plot_drawdown(equity=equity, title='Volatility Strategy Drawdowns')\n",
"plt.show()\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"plot_vol_and_signals(vol=data['ann_vol'], entry_signal=data['entry'], exit_signal=data['exit'], thresholds=vol_thresholds, title='Annualized Volatility and Long Vol Entry/Exit Signals')\n",
"plt.show()\n"
], "outputs": [], "execution_count": None})

nb_cells.append({"cell_type": "code", "metadata": {}, "source": [
"strategy_returns = equity.pct_change().dropna()\n",
"plot_return_distribution(returns=strategy_returns, title='Strategy Daily Returns Distribution')\n",
"plt.show()\n"
], "outputs": [], "execution_count": None})

nb = {"cells": nb_cells, "metadata": {"language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

import nbformat
nb_node = nbformat.from_dict(nb)
nb_path = 'volatility-options-strategy/notebooks/strategy_research.ipynb'
with open(nb_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb_node, f)

for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

import shutil
shutil.make_archive('volatility-options-strategy', 'zip', 'volatility-options-strategy')

'created'