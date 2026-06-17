# TimesFM Stock Chart Forecasting

```
price tape in
future tape out
all candles, all indicators, one weird little forecasting cockpit
```

This app exists for one reason: to see Google's TimesFM actually move on a
real trading chart.

![TimesFM stock chart forecasting dashboard](./public/timesfm-stock-chart-forecasting.png)

Not in a notebook. Not as one lonely future number. Not as a CSV hiding in a
terminal. This is a live charting lab where a ticker goes in, Yahoo Finance
history gets pulled, TimesFM forecasts the next bars, and the future path gets
drawn directly on top of the market tape.

The fun part: it is not just close price. The backend asks TimesFM for the
whole OHLCV stack, so the chart can project future candles, future volume, and
indicator paths that keep extending past the latest real bar.

## What It Does

- Pull any ticker supported by Yahoo Finance.
- Draw real OHLC candles with real volume.
- Forecast future open, high, low, close, and volume with TimesFM.
- Plot future candles instead of only a flat forecast line.
- Extend chart overlays into the future: SMA, EMA, Bollinger Bands, RSI, MACD,
  momentum, VWAP context, and volume.
- Keep the lower indicator panes time-synced with the main price chart.
- Replay the past: click an old bar, generate the forecast from that moment,
  and compare it against what really happened.
- Let you tweak horizon, context bars, interval, percent-input mode, refresh,
  replay, and visible layers without leaving the chart.

This is basically a small "what does the model think happens next?" cockpit for
watching TimesFM operate across the same pieces traders usually stare at:
price, candles, volume, trend, momentum, volatility, and oscillators.

## Why

TimesFM is a time-series foundation model. That sounds cool, but it is hard to
build intuition from a single printed prediction.

This repo turns it into something you can poke:

1. Choose a ticker.
2. Choose a timeframe.
3. Pull the freshest available market history.
4. Ask TimesFM for the next `h` bars.
5. Draw the future beside the real chart.
6. Replay old moments to see how close or weird the forecast was.

The goal is not to pretend the future is solved. The goal is to make the model
visible enough that you can build taste for when it looks useful, boring,
wrong, or surprisingly alive.

## Stack

- **Next.js** frontend
- **TradingView lightweight-charts** for the chart engine
- **FastAPI** backend in `backend/`
- **Google TimesFM 2.5 200M PyTorch** for forecasting
- **Yahoo Finance** for market history

## Run It

Start the TimesFM backend in one terminal:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

The first backend run may take a bit while TimesFM downloads/loads the model.

Start the chart in another terminal:

```bash
npm run dev
```

Open:

[http://localhost:3000](http://localhost:3000)

The app defaults to `http://127.0.0.1:8000` for the TimesFM backend. If the
backend lives somewhere else:

```bash
cp .env.example .env.local
# edit TIMESFM_API_BASE_URL
```

## Repo Layout

```text
backend/                FastAPI + TimesFM forecast API
src/app/api/            Next.js proxy routes to the backend
src/components/         chart workspace and TradingView lightweight chart
src/lib/indicators.ts   technical indicator math
src/lib/timesfm.ts      API types and response normalization
```

## Forecast Flow

```text
ticker + interval
      |
      v
Yahoo Finance history
      |
      v
latest context window
      |
      v
TimesFM OHLCV forecast
      |
      v
future candles + volume + projected indicators
      |
      v
live chart / replay comparison
```

The backend always refreshes market data for new forecasts so the chart is not
working from stale cached history. Intraday data still follows Yahoo Finance's
availability limits.

## Chart Layers

- **Candles**: real OHLC bars plus future TimesFM candles.
- **Volume**: real volume plus TimesFM future volume.
- **TimesFM**: forecast close path for the next bars.
- **SMA / EMA**: trend overlays extended through the forecast path.
- **Bollinger Bands**: volatility envelope projected from real plus forecast
  prices.
- **VWAP**: volume-weighted context from the returned chart window.
- **RSI**: lower pane, locked to the same time axis as the price chart.
- **MACD**: lower pane oscillator with forecast continuation.
- **Momentum**: quick direction/velocity read on the same synchronized time
  grid.

## Replay Mode

Replay mode is the lie detector.

Click a historical candle and the app asks:

> "If TimesFM only knew the world up to this bar, what would it have drawn next?"

The forecast appears from that old moment while the real future stays visible
behind it. That makes it easy to see whether the model tracked the move, missed
the turn, flattened out, or hallucinated a clean path into a messy market.

## Useful Knobs

- **Ticker**: any Yahoo Finance symbol.
- **Interval**: from intraday bars to daily-style charts.
- **Horizon `h`**: how many future bars to draw.
- **Context bars**: how much history TimesFM receives.
- **Percent mode**: optionally forecast percent changes, then rebuild price.
- **Layer toggles**: hide noisy overlays when the chart gets too loud.
- **Replay**: forecast from the past and compare against reality.

## API Shape

The frontend calls its own proxy route:

```http
POST /api/forecast
```

Which forwards to the FastAPI backend:

```http
POST /api/stocks
```

Example payload:

```json
{
  "name": "AAPL",
  "period": "max",
  "interval": "5m",
  "horizon_len": 60,
  "max_context_points": 1024,
  "forecast_input_mode": "price"
}
```

The useful forecast response fields are:

```json
{
  "ohlcv_dates": ["2026-06-16 10:00:00"],
  "open_values": [194.8],
  "high_values": [196.1],
  "low_values": [194.2],
  "close_values": [195.5],
  "volume_values": [1203400],
  "forecast_intervals": ["2026-06-16 10:05:00"],
  "forecast_open_values": [195.4],
  "forecast_high_values": [196.5],
  "forecast_low_values": [195.0],
  "forecast_close_values": [196.2],
  "forecast_volume_values": [1300000]
}
```

## Reality Check

This is a research toy, a model-visibility tool, and a charting experiment. It
is not a trading system and it is not financial advice.

Use it like a hacker bench: flip switches, replay old bars, inspect failure
modes, and see what TimesFM is actually drawing when the market gives it a
sequence.
