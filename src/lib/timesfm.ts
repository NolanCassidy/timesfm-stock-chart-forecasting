import type { Time, UTCTimestamp } from "lightweight-charts";

export type ForecastInputMode = "price" | "percent";

export type ForecastRequest = {
  name: string;
  period: string;
  interval: string;
  horizon_len?: number;
  max_context_points?: number;
  forecast_input_mode?: ForecastInputMode;
};

export type ReplayRequest = ForecastRequest & {
  origin_date: string;
};

export type ForecastResponse = {
  real_dates?: string[];
  real_values?: number[];
  ohlcv_dates?: string[];
  open_values?: number[];
  high_values?: number[];
  low_values?: number[];
  close_values?: number[];
  volume_values?: number[];
  forecast_intervals?: string[];
  forecast_values?: number[];
  forecast_open_values?: number[];
  forecast_high_values?: number[];
  forecast_low_values?: number[];
  forecast_close_values?: number[];
  forecast_volume_values?: number[];
  response_msg?: string;
  detail?: string;
};

export type ChartPoint = {
  time: Time;
  value: number;
  sourceDate?: string;
};

export type CandlePoint = {
  time: Time;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  sourceDate?: string;
};

export type ChartDataset = {
  real: ChartPoint[];
  candles: CandlePoint[];
  forecast: ChartPoint[];
  forecastCandles: CandlePoint[];
  message: string;
};

export type ReplayResponse = {
  origin_date?: string;
  origin_price?: number;
  replay_forecast_dates?: string[];
  replay_forecast_values?: number[];
  replay_forecast_open_values?: number[];
  replay_forecast_high_values?: number[];
  replay_forecast_low_values?: number[];
  replay_forecast_close_values?: number[];
  replay_forecast_volume_values?: number[];
  replay_actual_dates?: string[];
  replay_actual_values?: number[];
  response_msg?: string;
  detail?: string;
};

export type ReplayDataset = {
  origin: ChartPoint;
  forecast: ChartPoint[];
  forecastCandles: CandlePoint[];
  actual: ChartPoint[];
  message: string;
};

const datetimePattern = /^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}/;

export function normalizeTicker(value: string) {
  return value.trim().replace(/^\$/, "").toUpperCase();
}

export function toChartTime(value: string): Time {
  if (!datetimePattern.test(value)) {
    return value.slice(0, 10);
  }

  const normalized = value.replace(" ", "T");
  const hasTimezone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(normalized);
  const timestamp = Date.parse(hasTimezone ? normalized : `${normalized}Z`);

  if (!Number.isFinite(timestamp)) {
    return value;
  }

  return Math.floor(timestamp / 1000) as UTCTimestamp;
}

export function responseToDataset(response: ForecastResponse): ChartDataset {
  const realDates = response.real_dates ?? [];
  const realValues = response.real_values ?? [];
  const ohlcvDates = response.ohlcv_dates ?? realDates;
  const openValues = response.open_values ?? [];
  const highValues = response.high_values ?? [];
  const lowValues = response.low_values ?? [];
  const closeValues = response.close_values ?? realValues;
  const volumeValues = response.volume_values ?? [];
  const forecastDates = response.forecast_intervals ?? [];
  const forecastValues = response.forecast_values ?? [];
  const forecastOpenValues = response.forecast_open_values ?? [];
  const forecastHighValues = response.forecast_high_values ?? [];
  const forecastLowValues = response.forecast_low_values ?? [];
  const forecastCloseValues = response.forecast_close_values ?? forecastValues;
  const forecastVolumeValues = response.forecast_volume_values ?? [];

  const real = realDates
    .map((date, index) => ({
      time: toChartTime(date),
      value: Number(realValues[index]),
      sourceDate: date,
    }))
    .filter((point) => Number.isFinite(point.value));

  const candles = ohlcvDates
    .map((date, index) => ({
      time: toChartTime(date),
      open: Number(openValues[index]),
      high: Number(highValues[index]),
      low: Number(lowValues[index]),
      close: Number(closeValues[index]),
      volume: Number(volumeValues[index] ?? 0),
      sourceDate: date,
    }))
    .filter(
      (point) =>
        Number.isFinite(point.open) &&
        Number.isFinite(point.high) &&
        Number.isFinite(point.low) &&
        Number.isFinite(point.close),
    );

  const forecast = forecastDates
    .map((date, index) => ({
      time: toChartTime(date),
      value: Number(forecastValues[index] ?? forecastCloseValues[index]),
      sourceDate: date,
    }))
    .filter((point) => Number.isFinite(point.value));

  const forecastCandles = forecastDates
    .map((date, index) => ({
      time: toChartTime(date),
      open: Number(forecastOpenValues[index]),
      high: Number(forecastHighValues[index]),
      low: Number(forecastLowValues[index]),
      close: Number(forecastCloseValues[index]),
      volume: Number(forecastVolumeValues[index] ?? 0),
      sourceDate: date,
    }))
    .filter(
      (point) =>
        Number.isFinite(point.open) &&
        Number.isFinite(point.high) &&
        Number.isFinite(point.low) &&
        Number.isFinite(point.close),
    );

  return {
    real,
    candles,
    forecast,
    forecastCandles,
    message: response.response_msg ?? response.detail ?? "",
  };
}

export function replayResponseToDataset(response: ReplayResponse): ReplayDataset {
  const originDate = response.origin_date ?? "";
  const forecastDates = response.replay_forecast_dates ?? [];
  const rawForecastValues = response.replay_forecast_values ?? [];
  const forecastOpenValues = response.replay_forecast_open_values ?? [];
  const forecastHighValues = response.replay_forecast_high_values ?? [];
  const forecastLowValues = response.replay_forecast_low_values ?? [];
  const forecastCloseValues = response.replay_forecast_close_values ?? rawForecastValues;
  const forecastVolumeValues = response.replay_forecast_volume_values ?? [];
  const forecastValues = rawForecastValues.length > 0 ? rawForecastValues : forecastCloseValues;
  const actualDates = response.replay_actual_dates ?? [];
  const actualValues = response.replay_actual_values ?? [];

  const forecast = forecastDates
    .map((date, index) => ({
      time: toChartTime(date),
      value: Number(forecastValues[index]),
      sourceDate: date,
    }))
    .filter((point) => Number.isFinite(point.value));

  const forecastCandles = forecastDates
    .map((date, index) => ({
      time: toChartTime(date),
      open: Number(forecastOpenValues[index]),
      high: Number(forecastHighValues[index]),
      low: Number(forecastLowValues[index]),
      close: Number(forecastCloseValues[index]),
      volume: Number(forecastVolumeValues[index] ?? 0),
      sourceDate: date,
    }))
    .filter(
      (point) =>
        Number.isFinite(point.open) &&
        Number.isFinite(point.high) &&
        Number.isFinite(point.low) &&
        Number.isFinite(point.close),
    );

  const actual = actualDates
    .map((date, index) => ({
      time: toChartTime(date),
      value: Number(actualValues[index]),
      sourceDate: date,
    }))
    .filter((point) => Number.isFinite(point.value));

  return {
    origin: {
      time: toChartTime(originDate),
      value: Number(response.origin_price),
      sourceDate: originDate,
    },
    forecast,
    forecastCandles,
    actual,
    message: response.response_msg ?? response.detail ?? "",
  };
}

export async function fetchForecast(input: ForecastRequest) {
  const response = await fetch("/api/forecast", {
    method: "POST",
    headers: {
      "content-type": "application/json",
    },
    body: JSON.stringify(input),
  });

  const payload = (await response.json()) as ForecastResponse;

  if (!response.ok) {
    throw new Error(
      payload.response_msg || payload.detail || `Forecast request failed: ${response.status}`,
    );
  }

  const dataset = responseToDataset(payload);
  if (dataset.real.length === 0) {
    throw new Error(payload.response_msg || "Forecast returned no chartable price history.");
  }

  return {
    raw: payload,
    dataset,
  };
}

export async function fetchReplay(input: ReplayRequest) {
  const response = await fetch("/api/replay", {
    method: "POST",
    headers: {
      "content-type": "application/json",
    },
    body: JSON.stringify(input),
  });

  const payload = (await response.json()) as ReplayResponse;

  if (!response.ok) {
    throw new Error(
      payload.response_msg || payload.detail || `Replay request failed: ${response.status}`,
    );
  }

  const dataset = replayResponseToDataset(payload);
  if (!Number.isFinite(dataset.origin.value) || dataset.forecast.length === 0) {
    throw new Error(payload.response_msg || "Replay returned no chartable forecast.");
  }

  return {
    raw: payload,
    dataset,
  };
}
