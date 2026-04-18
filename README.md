# lokus-research

Phase 1a of the Lokus v1 project: statistical validation of the Perfect
Confluence trading setup on historical MES/MNQ/MYM futures data.

See `../Lokus_v1_MasterPlan.md` and `../Lokus_Phase1a_Backtest_Spec.md`
for full context. This README only covers how to set up and run the code.

## Requirements

- macOS or Linux
- Python 3.11 or 3.12 (not 3.13 yet — some libs lag)
- ~2 GB of disk for historical data once downloaded

## Setup

```bash
# 1. Create virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Verify installation
python -c "import pandas, numpy, sklearn, hdbscan, shap, mplfinance; print('OK')"

# 4. Run unit tests (should pass even before data is available)
pytest tests/ -v
```

## Project layout

```
lokus-research/
├── data/
│   ├── raw/            # unmodified OHLCV exports from Rithmic
│   ├── calendars/      # skip calendar (FOMC, NFP, etc.)
│   └── processed/      # cleaned parquet files
├── src/
│   ├── utils/          # contracts specs, timezone helpers
│   ├── signals/        # swings, BoS, CHoCH, MSB, OB, confluence
│   ├── execution/      # trade simulator, session filter
│   ├── backtest/       # main engine, baselines, walk-forward
│   └── analysis/       # metrics, stats tests, failure mining, charts
├── tests/              # pytest unit tests
├── notebooks/          # Jupyter notebooks for exploration + final report
├── reports/            # generated markdown reports
└── charts/             # auto-generated per-trade charts
```

## Workflow

Construction is brick-by-brick with unit tests at each step:

1. `src/utils/contracts.py` — instrument specs (done)
2. `src/utils/time_utils.py` — timezone + session slots (done)
3. `src/signals/swings.py` + tests
4. `src/signals/structure.py` + tests (BoS, CHoCH, MSB)
5. `src/signals/order_block.py` + tests
6. `src/signals/confluence.py` + tests
7. `src/execution/trade_simulator.py` + tests
8. ...

Each brick must pass its unit tests before we move to the next.

## Notes

- Timezone convention: all internal logic runs in `America/New_York`.
  Data is stored in UTC and converted on read.
- All dollar amounts are USD.
- No optimization of strategy parameters in phase 1a. Parameters are frozen
  at the values Sola used in his manual trading, to measure the real edge
  rather than a curve-fitted ideal.
