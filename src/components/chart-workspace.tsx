"use client";

import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Eye,
  EyeOff,
  Gauge,
  History,
  LineChart,
  Loader2,
  MousePointer2,
  Percent,
  Play,
  RefreshCcw,
  Search,
  Signal,
} from "lucide-react";
import {
  lastPoint,
  macd,
  momentum,
  percentChange,
  relativeStrengthIndex,
} from "@/lib/indicators";
import {
  fetchForecast,
  fetchReplay,
  normalizeTicker,
  type ChartDataset,
  type ChartPoint,
  type ReplayDataset,
} from "@/lib/timesfm";
import { type ChartLayers, TradingChart } from "@/components/trading-chart";

type LoadState = "idle" | "loading" | "ready" | "error";

const intervals = ["1m", "5m", "15m", "1h", "1d"] as const;
const watchlist = ["AAPL", "NVDA", "TSLA", "AMD", "SPY", "QQQ", "HOOD"];
const minContextBars = 32;
const maxContextBars = 4096;

const defaultDataset: ChartDataset = {
  real: [],
  candles: [],
  forecast: [],
  forecastCandles: [],
  message: "",
};

const initialLayers: ChartLayers = {
  candles: true,
  forecast: true,
  volume: true,
  labels: false,
  sma20: true,
  ema50: false,
  bollinger: false,
  vwap: false,
  rsi: true,
  macd: false,
  momentum: false,
};

function formatMoney(value?: number) {
  if (!Number.isFinite(value)) {
    return "--";
  }

  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: value && value > 1000 ? 2 : 4,
  }).format(value ?? 0);
}

function formatPercent(value?: number) {
  if (!Number.isFinite(value)) {
    return "--";
  }

  return `${(value ?? 0).toFixed(2)}%`;
}

function formatVolume(value?: number) {
  if (!Number.isFinite(value)) {
    return "--";
  }

  return new Intl.NumberFormat("en-US", {
    notation: "compact",
    maximumFractionDigits: 2,
  }).format(value ?? 0);
}

function ToggleButton({
  active,
  label,
  icon,
  onClick,
  disabled,
}: {
  active: boolean;
  label: string;
  icon: React.ReactNode;
  onClick: () => void;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      title={label}
      className={`flex h-10 items-center justify-center gap-2 rounded border px-3 text-sm font-medium transition ${
        active
          ? "border-[#f7c04a]/70 bg-[#f7c04a]/15 text-[#ffe19a]"
          : "border-white/10 bg-white/[0.03] text-zinc-300 hover:border-white/25 hover:bg-white/[0.06]"
      } disabled:cursor-not-allowed disabled:border-white/5 disabled:bg-white/[0.02] disabled:text-zinc-600`}
    >
      {icon}
      <span>{label}</span>
    </button>
  );
}

function MetricTile({
  label,
  value,
  tone = "neutral",
}: {
  label: string;
  value: string;
  tone?: "neutral" | "up" | "down" | "warn";
}) {
  const toneClass = {
    neutral: "text-zinc-100",
    up: "text-[#48d597]",
    down: "text-[#ff7a90]",
    warn: "text-[#f7c04a]",
  }[tone];

  return (
    <div className="min-w-0 rounded border border-white/10 bg-white/[0.035] px-3 py-2">
      <div className="text-[11px] font-medium uppercase tracking-normal text-zinc-500">{label}</div>
      <div className={`mt-1 truncate font-mono text-base font-semibold ${toneClass}`}>{value}</div>
    </div>
  );
}

function latestMetric(points: ChartPoint[]) {
  return lastPoint(points)?.value;
}

function normalizeContextBars(value: number) {
  return Math.max(minContextBars, Math.min(maxContextBars, Math.round(value || 0)));
}

export function ChartWorkspace() {
  const initialLoadRef = useRef(false);
  const [symbol, setSymbol] = useState("AAPL");
  const [interval, setIntervalValue] = useState<(typeof intervals)[number]>("5m");
  const [horizon, setHorizon] = useState(60);
  const [contextBars, setContextBars] = useState(1024);
  const [percentInput, setPercentInput] = useState(false);
  const [layers, setLayers] = useState<ChartLayers>(initialLayers);
  const [dataset, setDataset] = useState<ChartDataset>(defaultDataset);
  const [state, setState] = useState<LoadState>("idle");
  const [error, setError] = useState("");
  const [replayError, setReplayError] = useState("");
  const [lastUpdated, setLastUpdated] = useState("");
  const [autoRefresh, setAutoRefresh] = useState(false);
  const [replayMode, setReplayMode] = useState(false);
  const [replayState, setReplayState] = useState<LoadState>("idle");
  const [replayData, setReplayData] = useState<ReplayDataset | null>(null);

  const runForecast = useCallback(
    async (overrideSymbol?: string) => {
      const ticker = normalizeTicker(overrideSymbol ?? symbol);
      if (!ticker) {
        return;
      }

      setSymbol(ticker);
      setState("loading");
      setError("");

      try {
        const result = await fetchForecast({
          name: ticker,
          period: "max",
          interval,
          horizon_len: horizon,
          max_context_points: contextBars,
          forecast_input_mode: percentInput ? "percent" : "price",
        });
        setDataset(result.dataset);
        setReplayData(null);
        setReplayError("");
        setReplayState("idle");
        setLastUpdated(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }));
        setState("ready");
      } catch (forecastError) {
        setState("error");
        setError(forecastError instanceof Error ? forecastError.message : "Forecast request failed.");
      }
    },
    [
      contextBars,
      horizon,
      interval,
      percentInput,
      symbol,
    ],
  );

  const runReplay = useCallback(
    async (originDate: string) => {
      const ticker = normalizeTicker(symbol);
      if (!ticker || !originDate) {
        return;
      }

      setReplayState("loading");
      setReplayError("");

      try {
        const result = await fetchReplay({
          name: ticker,
          period: "max",
          interval,
          horizon_len: horizon,
          max_context_points: contextBars,
          forecast_input_mode: percentInput ? "percent" : "price",
          origin_date: originDate,
        });
        setReplayData(result.dataset);
        setReplayState("ready");
      } catch (forecastError) {
        setReplayState("error");
        setReplayData(null);
        setReplayError(forecastError instanceof Error ? forecastError.message : "Replay request failed.");
      }
    },
    [
      contextBars,
      horizon,
      interval,
      percentInput,
      symbol,
    ],
  );

  useEffect(() => {
    if (initialLoadRef.current) {
      return;
    }

    initialLoadRef.current = true;
    const handle = window.setTimeout(() => {
      void runForecast("AAPL");
    }, 0);

    return () => window.clearTimeout(handle);
  }, [runForecast]);

  useEffect(() => {
    if (!autoRefresh) {
      return;
    }

    const refreshMs = interval === "1m" || interval === "5m" ? 30000 : 60000;
    const handle = window.setInterval(() => {
      void runForecast();
    }, refreshMs);

    return () => window.clearInterval(handle);
  }, [autoRefresh, interval, runForecast]);

  const metrics = useMemo(() => {
    const current = latestMetric(dataset.real);
    const projected = latestMetric(dataset.forecast);
    const forecastReturn = current && projected ? percentChange(current, projected) : undefined;
    const rsiNow = latestMetric(relativeStrengthIndex(dataset.real, 14));
    const rsiProjected = latestMetric(relativeStrengthIndex([...dataset.real, ...dataset.forecast], 14));
    const momentumNow = latestMetric(momentum(dataset.real, 5));
    const macdNow = lastPoint(macd(dataset.real))?.histogram;
    const volumeNow = lastPoint(dataset.candles)?.volume;

    return {
      current,
      projected,
      forecastReturn,
      rsiNow,
      rsiProjected,
      momentumNow,
      macdNow,
      volumeNow,
    };
  }, [dataset.candles, dataset.forecast, dataset.real]);

  const statusText =
    state === "loading"
      ? "Forecasting"
      : state === "error"
        ? "Backend offline"
        : state === "ready"
          ? "Live"
          : "Idle";

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void runForecast();
  };

  const toggleLayer = (key: keyof ChartLayers) => {
    setLayers((current) => ({
      ...current,
      [key]: !current[key],
    }));
  };

  const replayStatus =
    replayState === "loading"
      ? "Replay forecasting..."
      : replayData
        ? `Replay from ${replayData.origin.sourceDate || "--"}`
        : replayMode
          ? "Replay mode: click a historical bar"
          : "";

  return (
    <main className="flex min-h-screen flex-col bg-[#0b0c0e] text-zinc-100">
      <header className="border-b border-white/10 bg-[#111214] px-4 py-3 sm:px-5">
        <div className="flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded border border-[#48d597]/30 bg-[#48d597]/10 text-[#48d597]">
              <BrainCircuit size={22} aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-xl font-semibold text-white">
                TimesFM Stock Chart Forecasting
              </h1>
              <div className="mt-0.5 flex items-center gap-2 text-xs text-zinc-500">
                <span className="font-mono">{symbol}</span>
                <span>{interval}</span>
                <span>max data</span>
                <span>{contextBars} bars</span>
                <span>{percentInput ? "returns" : "price"}</span>
                <span>{lastUpdated || "--:--"}</span>
              </div>
            </div>
          </div>

          <form onSubmit={submit} className="flex flex-col gap-2 lg:flex-row lg:items-center">
            <div className="flex items-center overflow-hidden rounded border border-white/10 bg-black/25">
              <Search className="ml-3 h-4 w-4 shrink-0 text-zinc-500" aria-hidden="true" />
              <input
                value={symbol}
                onChange={(event) => setSymbol(event.target.value.toUpperCase())}
                className="h-10 w-full min-w-0 bg-transparent px-3 font-mono text-sm text-white outline-none placeholder:text-zinc-600 sm:w-32"
                placeholder="AAPL"
                spellCheck={false}
              />
            </div>

            <div className="grid grid-cols-5 overflow-hidden rounded border border-white/10 bg-black/25">
              {intervals.map((value) => (
                <button
                  key={value}
                  type="button"
                  onClick={() => setIntervalValue(value)}
                  className={`h-10 px-3 text-sm font-medium transition ${
                    interval === value ? "bg-white text-black" : "text-zinc-400 hover:bg-white/10 hover:text-white"
                  }`}
                >
                  {value}
                </button>
              ))}
            </div>

            <label className="flex h-10 items-center gap-2 rounded border border-white/10 bg-black/25 px-3 text-sm text-zinc-400">
              <span>H</span>
              <input
                type="number"
                min={1}
                max={60}
                value={horizon}
                onChange={(event) => setHorizon(Math.max(1, Number(event.target.value) || 1))}
                className="w-14 bg-transparent font-mono text-white outline-none"
              />
            </label>

            <label
              className="flex h-10 items-center gap-2 rounded border border-white/10 bg-black/25 px-3 text-sm text-zinc-400"
              title="Forecast history bars"
            >
              <span>Bars</span>
              <input
                type="number"
                min={minContextBars}
                max={maxContextBars}
                step={32}
                value={contextBars}
                onChange={(event) => setContextBars(normalizeContextBars(Number(event.target.value) || minContextBars))}
                className="w-20 bg-transparent font-mono text-white outline-none"
              />
            </label>

            <button
              type="submit"
              disabled={state === "loading"}
              className="flex h-10 items-center justify-center gap-2 rounded bg-[#48d597] px-4 text-sm font-semibold text-black transition hover:bg-[#63ebb0] disabled:cursor-wait disabled:opacity-70"
              title="Run forecast"
            >
              {state === "loading" ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              <span>Forecast</span>
            </button>
          </form>
        </div>
      </header>

      <section className="grid min-h-0 flex-1 gap-4 p-4 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="flex min-h-[680px] min-w-0 flex-col gap-3">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-8">
            <MetricTile label="Last" value={formatMoney(metrics.current)} />
            <MetricTile label="TimesFM" value={formatMoney(metrics.projected)} tone={(metrics.forecastReturn ?? 0) >= 0 ? "up" : "down"} />
            <MetricTile
              label="Delta"
              value={formatPercent(metrics.forecastReturn)}
              tone={(metrics.forecastReturn ?? 0) >= 0 ? "up" : "down"}
            />
            <MetricTile label="Volume" value={formatVolume(metrics.volumeNow)} />
            <MetricTile label="RSI" value={metrics.rsiNow?.toFixed(1) ?? "--"} />
            <MetricTile
              label="RSI +TFM"
              value={metrics.rsiProjected?.toFixed(1) ?? "--"}
              tone={(metrics.rsiProjected ?? 50) > 70 ? "warn" : (metrics.rsiProjected ?? 50) < 30 ? "warn" : "neutral"}
            />
            <MetricTile
              label="MACD"
              value={formatPercent(metrics.macdNow)}
              tone={(metrics.macdNow ?? 0) >= 0 ? "up" : "down"}
            />
            <MetricTile
              label="Momo"
              value={formatPercent(metrics.momentumNow)}
              tone={(metrics.momentumNow ?? 0) >= 0 ? "up" : "down"}
            />
          </div>

          <div className="flex min-h-0 flex-1 flex-col">
            <TradingChart
              symbol={symbol}
              real={dataset.real}
              candles={dataset.candles}
              forecast={dataset.forecast}
              forecastCandles={dataset.forecastCandles}
              layers={layers}
              replayMode={replayMode}
              replay={replayData}
              onReplaySelect={(originDate) => void runReplay(originDate)}
            />
          </div>

          {(error || replayError || replayStatus || dataset.message) && (
            <div
              className={`rounded border px-3 py-2 font-mono text-xs ${
                error || replayError
                  ? "border-[#ff7a90]/30 bg-[#ff7a90]/10 text-[#ffb3c0]"
                  : replayStatus
                    ? "border-[#caa7ff]/30 bg-[#caa7ff]/10 text-[#dcc8ff]"
                  : "border-white/10 bg-white/[0.03] text-zinc-500"
              }`}
            >
              {error || replayError || replayStatus || dataset.message.split("\n")[0]}
            </div>
          )}
        </div>

        <aside className="flex min-h-0 flex-col gap-4">
          <section className="rounded border border-white/10 bg-[#111214] p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Signal className="h-4 w-4 text-[#48d597]" aria-hidden="true" />
                <span>{statusText}</span>
              </div>
              <button
                type="button"
                onClick={() => void runForecast()}
                className="flex h-8 w-8 items-center justify-center rounded border border-white/10 text-zinc-400 transition hover:border-white/25 hover:text-white"
                title="Refresh"
              >
                <RefreshCcw className={`h-4 w-4 ${state === "loading" ? "animate-spin" : ""}`} aria-hidden="true" />
              </button>
            </div>

            <p className="mb-3 rounded border border-white/10 bg-black/20 px-3 py-2 text-xs leading-5 text-zinc-500">
              Forecasts use the local FastAPI backend at <span className="font-mono text-zinc-300">127.0.0.1:8000</span>.
              Tune <span className="font-mono text-zinc-300">H</span> for future bars and
              <span className="font-mono text-zinc-300"> Bars</span> for TimesFM context.
            </p>

            <div className="grid grid-cols-2 gap-2">
              <ToggleButton
                active={autoRefresh}
                label="Auto"
                icon={<Activity className="h-4 w-4" aria-hidden="true" />}
                onClick={() => setAutoRefresh((value) => !value)}
              />
              <ToggleButton
                active={layers.forecast}
                label="TimesFM"
                icon={<BrainCircuit className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("forecast")}
              />
              <ToggleButton
                active={percentInput}
                label="Returns"
                icon={<Percent className="h-4 w-4" aria-hidden="true" />}
                onClick={() => setPercentInput((value) => !value)}
              />
              <ToggleButton
                active={layers.candles}
                label="Candles"
                icon={<BarChart3 className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("candles")}
              />
              <ToggleButton
                active={layers.volume}
                label="Volume"
                icon={<BarChart3 className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("volume")}
              />
              <ToggleButton
                active={layers.labels}
                label="Labels"
                icon={
                  layers.labels ? (
                    <Eye className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <EyeOff className="h-4 w-4" aria-hidden="true" />
                  )
                }
                onClick={() => toggleLayer("labels")}
              />
              <ToggleButton
                active={replayMode}
                label="Replay"
                icon={
                  replayState === "loading" ? (
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  ) : (
                    <History className="h-4 w-4" aria-hidden="true" />
                  )
                }
                onClick={() => {
                  setReplayMode((value) => !value);
                  setReplayError("");
                }}
              />
              <button
                type="button"
                disabled={!replayData && !replayError}
                onClick={() => {
                  setReplayData(null);
                  setReplayError("");
                  setReplayState("idle");
                }}
                title="Clear replay"
                className="flex h-10 items-center justify-center gap-2 rounded border border-white/10 bg-white/[0.03] px-3 text-sm font-medium text-zinc-300 transition hover:border-white/25 hover:bg-white/[0.06] disabled:cursor-not-allowed disabled:border-white/5 disabled:bg-white/[0.02] disabled:text-zinc-600"
              >
                <MousePointer2 className="h-4 w-4" aria-hidden="true" />
                <span>Clear</span>
              </button>
            </div>
          </section>

          <section className="rounded border border-white/10 bg-[#111214] p-4">
            <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
              <LineChart className="h-4 w-4 text-[#f7c04a]" aria-hidden="true" />
              <span>Overlays</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <ToggleButton
                active={layers.sma20}
                label="SMA 20"
                icon={<LineChart className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("sma20")}
              />
              <ToggleButton
                active={layers.ema50}
                label="EMA 50"
                icon={<LineChart className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("ema50")}
              />
              <ToggleButton
                active={layers.bollinger}
                label="BB 20"
                icon={<LineChart className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("bollinger")}
              />
              <ToggleButton
                active={layers.vwap}
                label="VWAP"
                icon={<LineChart className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("vwap")}
              />
              <ToggleButton
                active={layers.rsi}
                label="RSI 14"
                icon={<Gauge className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("rsi")}
              />
              <ToggleButton
                active={layers.macd}
                label="MACD"
                icon={<LineChart className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("macd")}
              />
              <ToggleButton
                active={layers.momentum}
                label="Momo 5"
                icon={<BarChart3 className="h-4 w-4" aria-hidden="true" />}
                onClick={() => toggleLayer("momentum")}
              />
            </div>
          </section>

          <section className="rounded border border-white/10 bg-[#111214] p-4">
            <div className="mb-3 text-sm font-semibold text-white">Watchlist</div>
            <div className="grid grid-cols-2 gap-2">
              {watchlist.map((ticker) => (
                <button
                  key={ticker}
                  type="button"
                  onClick={() => void runForecast(ticker)}
                  className={`h-10 rounded border px-3 font-mono text-sm font-semibold transition ${
                    ticker === symbol
                      ? "border-[#48d597]/60 bg-[#48d597]/10 text-[#74f0b8]"
                      : "border-white/10 bg-white/[0.03] text-zinc-300 hover:border-white/25 hover:bg-white/[0.06]"
                  }`}
                >
                  {ticker}
                </button>
              ))}
            </div>
          </section>
        </aside>
      </section>
    </main>
  );
}
