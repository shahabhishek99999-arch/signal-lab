from typing import Optional, Dict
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
