# Options Straddle & Strangle Backtester with vectorbt & yfinance

This repo contains a Jupyter Notebook that backtests simple **straddle** and **strangle** strategies on equities or indices using `yfinance` for data and `vectorbt` for fast portfolio simulation.

## Features
- Download historical data from Yahoo Finance with `yfinance`.
- Generate ATM straddles and OTM strangles using Black–Scholes approximation.
- Backtest daily rebalanced positions with `vectorbt`.
- Compare performance vs underlying (returns, drawdowns, Sharpe ratio).
- Easy to extend with your own symbols, timeframes, and position sizing.

## Getting started

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Launch Jupyter Lab / Notebook:

```bash
jupyter lab
```

4. Open `straddle_strangle_backtest.ipynb`, edit the configuration cell (ticker, dates, strategy params), and run all cells.

## Files
- `straddle_strangle_backtest.ipynb` – main notebook with all code and explanations.
- `requirements.txt` – Python dependencies.

## LinkedIn/GitHub usage tips
- Add a short post describing what the project does and a plot of equity curves.
- Mention the tech stack: Python, pandas, yfinance, vectorbt, Jupyter.
- Highlight that the notebook is modular so recruiters/clients can see you write reusable research code.
