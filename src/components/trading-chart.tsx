"use client";

import { useEffect, useMemo, useRef } from "react";
import {
  AreaSeries,
  CandlestickSeries,
  ColorType,
  createChart,
  HistogramSeries,
  LineSeries,
  LineStyle,
  type CandlestickData,
  type ChartOptions,
  type DeepPartial,
  type HistogramData,
  type IChartApi,
  type LineData,
  type LogicalRange,
} from "lightweight-charts";
import {
  bollingerBands,
  exponentialMovingAverage,
  forecastSegment,
  lastPoint,
  macd,
  momentum,
  relativeStrengthIndex,
  simpleMovingAverage,
  volumeWeightedAveragePrice,
} from "@/lib/indicators";
import type { CandlePoint, ChartPoint, ReplayDataset } from "@/lib/timesfm";

export type ChartLayers = {
  candles: boolean;
  forecast: boolean;
  volume: boolean;
  labels: boolean;
  sma20: boolean;
  ema50: boolean;
  bollinger: boolean;
  vwap: boolean;
  rsi: boolean;
  macd: boolean;
  momentum: boolean;
};

type TradingChartProps = {
  symbol: string;
  real: ChartPoint[];
  candles: CandlePoint[];
  forecast: ChartPoint[];
  forecastCandles: CandlePoint[];
  layers: ChartLayers;
  replayMode: boolean;
  replay?: ReplayDataset | null;
  onReplaySelect?: (sourceDate: string) => void;
};

const chartBaseOptions: DeepPartial<ChartOptions> = {
  layout: {
    background: { type: ColorType.Solid, color: "#101113" },
    textColor: "#d6d9df",
    fontFamily: "Geist, ui-sans-serif, system-ui",
    panes: {
      separatorColor: "rgba(255,255,255,0.12)",
      separatorHoverColor: "rgba(247,192,74,0.55)",
      enableResize: true,
    },
  },
  grid: {
    vertLines: { color: "rgba(255,255,255,0.06)" },
    horzLines: { color: "rgba(255,255,255,0.06)" },
  },
  crosshair: {
    mode: 1,
  },
  rightPriceScale: {
    borderColor: "rgba(255,255,255,0.12)",
  },
  timeScale: {
    borderColor: "rgba(255,255,255,0.12)",
    timeVisible: true,
    secondsVisible: false,
  },
};

function attachResizeObserver(container: HTMLDivElement, chart: IChartApi) {
  const resize = () => {
    chart.applyOptions({
      width: Math.max(320, Math.floor(container.clientWidth)),
      height: Math.max(460, Math.floor(container.clientHeight)),
    });
  };

  resize();

  const observer = new ResizeObserver(resize);
  observer.observe(container);

  return () => observer.disconnect();
}

function toLineData(points: ChartPoint[]): LineData[] {
  return points.map((point) => ({
    time: point.time,
    value: point.value,
  }));
}

function toCandlestickData(candles: CandlePoint[]): CandlestickData[] {
  return candles.map((candle) => ({
    time: candle.time,
    open: candle.open,
    high: candle.high,
    low: candle.low,
    close: candle.close,
  }));
}

function toVolumeData(candles: CandlePoint[]): HistogramData[] {
  return candles.map((candle) => ({
    time: candle.time,
    value: candle.volume,
    color:
      candle.close >= candle.open
        ? "rgba(72, 213, 151, 0.42)"
        : "rgba(255, 122, 144, 0.42)",
  }));
}

function toProjectedVolumeData(candles: CandlePoint[]): HistogramData[] {
  return candles.map((candle) => ({
    time: candle.time,
    value: candle.volume,
    color: candle.close >= candle.open ? "rgba(247, 192, 74, 0.54)" : "rgba(202, 167, 255, 0.54)",
  }));
}

function toReplayProjectedVolumeData(candles: CandlePoint[]): HistogramData[] {
  return candles.map((candle) => ({
    time: candle.time,
    value: candle.volume,
    color: "rgba(202, 167, 255, 0.48)",
  }));
}

function projectedSegment<T extends ChartPoint>(indicator: T[], historical: T[], forecast: ChartPoint[]) {
  const forecastTimes = new Set(forecast.map((point) => String(point.time)));
  const projected = indicator.filter((point) => forecastTimes.has(String(point.time)));
  const anchor = lastPoint(historical);

  return anchor && projected.length > 0 ? [anchor, ...projected] : projected;
}

function forecastOnlySegment<T extends ChartPoint>(indicator: T[], forecast: ChartPoint[]) {
  const forecastTimes = new Set(forecast.map((point) => String(point.time)));
  return indicator.filter((point) => forecastTimes.has(String(point.time)));
}

function seriesFromKey<T extends ChartPoint>(points: T[], key: keyof T): LineData[] {
  return points
    .map((point) => ({
      time: point.time,
      value: Number(point[key]),
    }))
    .filter((point) => Number.isFinite(point.value));
}

const percentPriceFormat = {
  type: "custom" as const,
  minMove: 0.01,
  formatter: (value: number) => `${value.toFixed(2)}%`,
};

function seriesLabelOptions(title: string, visible: boolean, priceLineVisible = visible) {
  return {
    title: visible ? title : "",
    lastValueVisible: visible,
    priceLineVisible,
  };
}

export function TradingChart({
  symbol,
  real,
  candles,
  forecast,
  forecastCandles,
  layers,
  replayMode,
  replay,
  onReplaySelect,
}: TradingChartProps) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  const visibleLogicalRangeRef = useRef<LogicalRange | null>(null);
  const combined = useMemo(() => [...real, ...forecast], [forecast, real]);
  const replayBase = useMemo(() => {
    if (!replay) {
      return undefined;
    }

    const originKey = String(replay.origin.time);
    const originIndex = real.findIndex((point) => String(point.time) === originKey);
    if (originIndex < 0) {
      return undefined;
    }

    const history = real.slice(0, originIndex + 1);
    const forecastPath = [...history, ...replay.forecast];

    return {
      originIndex,
      history,
      forecastPath,
    };
  }, [real, replay]);
  const hasCandles = candles.length > 0;
  const hasForecastCandles = forecastCandles.length > 0;
  const hasReplayForecastCandles = (replay?.forecastCandles.length ?? 0) > 0;
  const showSeriesLabels = layers.labels;

  useEffect(() => {
    const container = chartContainerRef.current;
    if (!container || real.length === 0) {
      return;
    }

    container.replaceChildren();

    const chart = createChart(container, {
      ...chartBaseOptions,
      height: Math.max(520, container.clientHeight),
      width: Math.max(320, container.clientWidth),
    });

    if (layers.candles && hasCandles) {
      const candleSeries = chart.addSeries(CandlestickSeries, {
        upColor: "#48d597",
        downColor: "#ff7a90",
        wickUpColor: "#48d597",
        wickDownColor: "#ff7a90",
        borderVisible: false,
        priceLineColor: "#d6d9df",
        ...seriesLabelOptions(`${symbol} candles`, showSeriesLabels),
      });
      candleSeries.setData(toCandlestickData(candles));

      if (layers.forecast && hasForecastCandles) {
        const forecastCandleSeries = chart.addSeries(CandlestickSeries, {
          upColor: "rgba(247, 192, 74, 0.86)",
          downColor: "rgba(202, 167, 255, 0.86)",
          wickUpColor: "rgba(247, 192, 74, 0.95)",
          wickDownColor: "rgba(202, 167, 255, 0.95)",
          borderVisible: false,
          priceLineColor: "#f7c04a",
          ...seriesLabelOptions("TimesFM candles", showSeriesLabels),
        });
        forecastCandleSeries.setData(toCandlestickData(forecastCandles));
      }
    } else {
      const priceSeries = chart.addSeries(AreaSeries, {
        lineColor: "#48d597",
        topColor: "rgba(72, 213, 151, 0.24)",
        bottomColor: "rgba(72, 213, 151, 0.02)",
        lineWidth: 2,
        priceLineColor: "#48d597",
        ...seriesLabelOptions(`${symbol} close`, showSeriesLabels),
      });
      priceSeries.setData(toLineData(real));
    }

    if (layers.volume && hasCandles) {
      const volumeSeries = chart.addSeries(HistogramSeries, {
        color: "rgba(128,128,128,0.35)",
        priceFormat: { type: "volume" },
        priceScaleId: "volume",
        ...seriesLabelOptions("Volume", showSeriesLabels),
      });
      volumeSeries.setData([
        ...toVolumeData(candles),
        ...(layers.forecast ? toProjectedVolumeData(forecastCandles) : []),
      ]);
      if (replay && hasReplayForecastCandles) {
        const replayVolumeSeries = chart.addSeries(HistogramSeries, {
          color: "rgba(202, 167, 255, 0.48)",
          priceFormat: { type: "volume" },
          priceScaleId: "volume",
          ...seriesLabelOptions("Replay volume", showSeriesLabels, false),
        });
        replayVolumeSeries.setData(toReplayProjectedVolumeData(replay.forecastCandles));
      }
      chart.priceScale("volume").applyOptions({
        scaleMargins: {
          top: 0.78,
          bottom: 0,
        },
      });
    }

    if (layers.forecast && forecast.length > 0 && (!layers.candles || !hasForecastCandles)) {
      const projectedPriceSeries = chart.addSeries(LineSeries, {
        color: "#f7c04a",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        priceLineColor: "#f7c04a",
        ...seriesLabelOptions("TimesFM", showSeriesLabels),
      });
      projectedPriceSeries.setData(toLineData([real[real.length - 1], ...forecast]));
    }

    if (replay && replayBase) {
      if (layers.candles && hasReplayForecastCandles) {
        const replayForecastCandleSeries = chart.addSeries(CandlestickSeries, {
          upColor: "rgba(202, 167, 255, 0.92)",
          downColor: "rgba(247, 192, 74, 0.82)",
          wickUpColor: "rgba(202, 167, 255, 0.95)",
          wickDownColor: "rgba(247, 192, 74, 0.9)",
          borderVisible: false,
          priceLineColor: "#caa7ff",
          ...seriesLabelOptions("Replay forecast candles", showSeriesLabels),
        });
        replayForecastCandleSeries.setData(toCandlestickData(replay.forecastCandles));
      } else if (replay.forecast.length > 0) {
        const replayForecastSeries = chart.addSeries(LineSeries, {
          color: "#caa7ff",
          lineWidth: 3,
          lineStyle: LineStyle.Dashed,
          priceLineColor: "#caa7ff",
          ...seriesLabelOptions("Replay forecast", showSeriesLabels),
        });
        replayForecastSeries.setData(toLineData([replay.origin, ...replay.forecast]));
      }
    }

    if (layers.sma20) {
      const historical = simpleMovingAverage(real, 20);
      const projected = forecastSegment(simpleMovingAverage(combined, 20), forecast, lastPoint(historical));
      const smaSeries = chart.addSeries(LineSeries, {
        color: "#61dafb",
        lineWidth: 1,
        ...seriesLabelOptions("SMA 20", showSeriesLabels),
      });
      smaSeries.setData(toLineData(historical));

      if (layers.forecast && projected.length > 1) {
        const smaProjectedSeries = chart.addSeries(LineSeries, {
          color: "#61dafb",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          ...seriesLabelOptions("SMA 20 projected", showSeriesLabels),
        });
        smaProjectedSeries.setData(toLineData(projected));
      }

      if (replay && replayBase) {
        const replayHistorical = simpleMovingAverage(replayBase.history, 20);
        const replayProjected = forecastSegment(
          simpleMovingAverage(replayBase.forecastPath, 20),
          replay.forecast,
          lastPoint(replayHistorical),
        );
        if (replayProjected.length > 1) {
          const replaySmaSeries = chart.addSeries(LineSeries, {
            color: "#caa7ff",
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            ...seriesLabelOptions("Replay SMA 20", showSeriesLabels),
          });
          replaySmaSeries.setData(toLineData(replayProjected));
        }
      }
    }

    if (layers.ema50) {
      const historical = exponentialMovingAverage(real, 50);
      const projected = forecastSegment(exponentialMovingAverage(combined, 50), forecast, lastPoint(historical));
      const emaSeries = chart.addSeries(LineSeries, {
        color: "#ff7a90",
        lineWidth: 1,
        ...seriesLabelOptions("EMA 50", showSeriesLabels),
      });
      emaSeries.setData(toLineData(historical));

      if (layers.forecast && projected.length > 1) {
        const emaProjectedSeries = chart.addSeries(LineSeries, {
          color: "#ff7a90",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          ...seriesLabelOptions("EMA 50 projected", showSeriesLabels),
        });
        emaProjectedSeries.setData(toLineData(projected));
      }

      if (replay && replayBase) {
        const replayHistorical = exponentialMovingAverage(replayBase.history, 50);
        const replayProjected = forecastSegment(
          exponentialMovingAverage(replayBase.forecastPath, 50),
          replay.forecast,
          lastPoint(replayHistorical),
        );
        if (replayProjected.length > 1) {
          const replayEmaSeries = chart.addSeries(LineSeries, {
            color: "#caa7ff",
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            ...seriesLabelOptions("Replay EMA 50", showSeriesLabels),
          });
          replayEmaSeries.setData(toLineData(replayProjected));
        }
      }
    }

    if (layers.bollinger) {
      const historical = bollingerBands(real, 20, 2);
      const allBands = bollingerBands(combined, 20, 2);
      const projected = projectedSegment(allBands, historical, forecast);
      const upperSeries = chart.addSeries(LineSeries, {
        color: "rgba(181, 244, 109, 0.82)",
        lineWidth: 1,
        ...seriesLabelOptions("BB upper", showSeriesLabels),
      });
      const lowerSeries = chart.addSeries(LineSeries, {
        color: "rgba(181, 244, 109, 0.82)",
        lineWidth: 1,
        ...seriesLabelOptions("BB lower", showSeriesLabels),
      });
      upperSeries.setData(seriesFromKey(historical, "upper"));
      lowerSeries.setData(seriesFromKey(historical, "lower"));

      if (layers.forecast && projected.length > 1) {
        const upperProjected = chart.addSeries(LineSeries, {
          color: "rgba(181, 244, 109, 0.72)",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          ...seriesLabelOptions("BB upper projected", showSeriesLabels),
        });
        const lowerProjected = chart.addSeries(LineSeries, {
          color: "rgba(181, 244, 109, 0.72)",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          ...seriesLabelOptions("BB lower projected", showSeriesLabels),
        });
        upperProjected.setData(seriesFromKey(projected, "upper"));
        lowerProjected.setData(seriesFromKey(projected, "lower"));
      }

      if (replay && replayBase) {
        const replayHistorical = bollingerBands(replayBase.history, 20, 2);
        const replayProjected = projectedSegment(
          bollingerBands(replayBase.forecastPath, 20, 2),
          replayHistorical,
          replay.forecast,
        );
        if (replayProjected.length > 1) {
          const replayUpper = chart.addSeries(LineSeries, {
            color: "rgba(202,167,255,0.9)",
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            ...seriesLabelOptions("Replay BB upper", showSeriesLabels),
          });
          const replayLower = chart.addSeries(LineSeries, {
            color: "rgba(202,167,255,0.9)",
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            ...seriesLabelOptions("Replay BB lower", showSeriesLabels),
          });
          replayUpper.setData(seriesFromKey(replayProjected, "upper"));
          replayLower.setData(seriesFromKey(replayProjected, "lower"));
        }
      }
    }

    if (layers.vwap && hasCandles) {
      const vwapCandles = layers.forecast && forecastCandles.length > 0 ? [...candles, ...forecastCandles] : candles;
      const vwapSeries = chart.addSeries(LineSeries, {
        color: "#caa7ff",
        lineWidth: 1,
        ...seriesLabelOptions("VWAP", showSeriesLabels),
      });
      vwapSeries.setData(toLineData(volumeWeightedAveragePrice(vwapCandles)));
    }

    let nextPaneIndex = 1;

    if (layers.rsi) {
      const rsiPaneIndex = nextPaneIndex;
      nextPaneIndex += 1;
      const historical = relativeStrengthIndex(real, 14);
      const projected = forecastSegment(relativeStrengthIndex(combined, 14), forecast, lastPoint(historical));
      const rsiSeries = chart.addSeries(
        LineSeries,
        {
          color: "#b5f46d",
          lineWidth: 2,
          priceFormat: { type: "price", precision: 1, minMove: 0.1 },
          ...seriesLabelOptions("RSI 14", showSeriesLabels),
        },
        rsiPaneIndex,
      );
      rsiSeries.setData(toLineData(historical));
      rsiSeries.createPriceLine({
        price: 70,
        color: "rgba(247, 192, 74, 0.58)",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: showSeriesLabels,
        title: showSeriesLabels ? "70" : "",
      });
      rsiSeries.createPriceLine({
        price: 30,
        color: "rgba(247, 192, 74, 0.58)",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: showSeriesLabels,
        title: showSeriesLabels ? "30" : "",
      });

      if (layers.forecast && projected.length > 1) {
        const rsiProjectedSeries = chart.addSeries(
          LineSeries,
          {
            color: "#f7c04a",
            lineWidth: 2,
            lineStyle: LineStyle.Dashed,
            priceFormat: { type: "price", precision: 1, minMove: 0.1 },
            ...seriesLabelOptions("RSI projected", showSeriesLabels),
          },
          rsiPaneIndex,
        );
        rsiProjectedSeries.setData(toLineData(projected));
      }

      if (replay && replayBase) {
        const replayHistorical = relativeStrengthIndex(replayBase.history, 14);
        const replayProjected = forecastSegment(
          relativeStrengthIndex(replayBase.forecastPath, 14),
          replay.forecast,
          lastPoint(replayHistorical),
        );
        if (replayProjected.length > 1) {
          const replayRsiSeries = chart.addSeries(
            LineSeries,
            {
              color: "#caa7ff",
              lineWidth: 2,
              lineStyle: LineStyle.Dashed,
              priceFormat: { type: "price", precision: 1, minMove: 0.1 },
              ...seriesLabelOptions("Replay RSI", showSeriesLabels),
            },
            rsiPaneIndex,
          );
          replayRsiSeries.setData(toLineData(replayProjected));
        }
      }
    }

    if (layers.macd || layers.momentum) {
      const oscillatorPaneIndex = nextPaneIndex;

      if (layers.macd) {
        const historical = macd(real);
        const projected = projectedSegment(macd(combined), historical, forecast);
        const macdLine = chart.addSeries(
          LineSeries,
          {
            color: "#61dafb",
            lineWidth: 2,
            priceFormat: percentPriceFormat,
            ...seriesLabelOptions("MACD %", showSeriesLabels),
          },
          oscillatorPaneIndex,
        );
        const signalLine = chart.addSeries(
          LineSeries,
          {
            color: "#ff7a90",
            lineWidth: 1,
            priceFormat: percentPriceFormat,
            ...seriesLabelOptions("Signal", showSeriesLabels),
          },
          oscillatorPaneIndex,
        );
        const histogram = chart.addSeries(
          HistogramSeries,
          {
            color: "rgba(72, 213, 151, 0.45)",
            priceFormat: percentPriceFormat,
            ...seriesLabelOptions("MACD hist", showSeriesLabels),
          },
          oscillatorPaneIndex,
        );

        macdLine.setData(seriesFromKey(historical, "macd"));
        signalLine.setData(seriesFromKey(historical, "signal"));
        histogram.setData(
          historical.map((point) => ({
            time: point.time,
            value: point.histogram,
            color:
              point.histogram >= 0
                ? "rgba(72, 213, 151, 0.45)"
                : "rgba(255, 122, 144, 0.45)",
          })),
        );

        if (layers.forecast && projected.length > 1) {
          const macdProjection = chart.addSeries(
            LineSeries,
            {
              color: "#f7c04a",
              lineWidth: 2,
              lineStyle: LineStyle.Dashed,
              priceFormat: percentPriceFormat,
              ...seriesLabelOptions("MACD projected", showSeriesLabels),
            },
            oscillatorPaneIndex,
          );
          macdProjection.setData(seriesFromKey(projected, "macd"));
        }

        if (replay && replayBase) {
          const replayHistorical = macd(replayBase.history);
          const replayProjected = projectedSegment(macd(replayBase.forecastPath), replayHistorical, replay.forecast);
          if (replayProjected.length > 1) {
            const replayMacdProjection = chart.addSeries(
              LineSeries,
              {
                color: "#caa7ff",
                lineWidth: 2,
                lineStyle: LineStyle.Dashed,
                priceFormat: percentPriceFormat,
                ...seriesLabelOptions("Replay MACD", showSeriesLabels),
              },
              oscillatorPaneIndex,
            );
            replayMacdProjection.setData(seriesFromKey(replayProjected, "macd"));
          }
        }
      }

      if (layers.momentum) {
        const historical = momentum(real, 5);
        const projected = forecastOnlySegment(momentum(combined, 5), forecast);
        const momentumSeries = chart.addSeries(
          HistogramSeries,
          {
            color: "rgba(181, 244, 109, 0.55)",
            priceFormat: percentPriceFormat,
            ...seriesLabelOptions("Momentum 5", showSeriesLabels),
          },
          oscillatorPaneIndex,
        );

        momentumSeries.setData([
          ...historical.map((point) => ({
            time: point.time,
            value: point.value,
            color:
              point.value >= 0
                ? "rgba(181, 244, 109, 0.5)"
                : "rgba(255, 122, 144, 0.5)",
          })),
          ...(layers.forecast
            ? projected.map((point) => ({
                time: point.time,
                value: point.value,
                color: "rgba(247, 192, 74, 0.62)",
              }))
            : []),
        ]);

        if (replay && replayBase) {
          const replayMomentum = forecastOnlySegment(momentum(replayBase.forecastPath, 5), replay.forecast);
          if (replayMomentum.length > 0) {
            const replayMomentumSeries = chart.addSeries(
              HistogramSeries,
                {
                  color: "rgba(202,167,255,0.62)",
                  priceFormat: percentPriceFormat,
                  ...seriesLabelOptions("Replay Momentum", showSeriesLabels),
                },
                oscillatorPaneIndex,
              );
            replayMomentumSeries.setData(
              replayMomentum.map((point) => ({
                time: point.time,
                value: point.value,
                color: "rgba(202,167,255,0.62)",
              })),
            );
          }
        }
      }
    }

    const handleReplayClick = (param: { time?: unknown }) => {
      if (!replayMode || !param.time || !onReplaySelect) {
        return;
      }

      const selectedKey = String(param.time);
      const selectedPoint =
        real.find((point) => String(point.time) === selectedKey) ??
        candles.find((candle) => String(candle.time) === selectedKey);

      if (selectedPoint?.sourceDate) {
        onReplaySelect(selectedPoint.sourceDate);
      }
    };

    if (replayMode) {
      chart.subscribeClick(handleReplayClick);
    }

    const savedVisibleRange = visibleLogicalRangeRef.current;
    if (savedVisibleRange) {
      chart.timeScale().setVisibleLogicalRange(savedVisibleRange);
    } else {
      chart.timeScale().fitContent();
      visibleLogicalRangeRef.current = chart.timeScale().getVisibleLogicalRange();
    }

    const handleVisibleLogicalRangeChange = (range: LogicalRange | null) => {
      if (range) {
        visibleLogicalRangeRef.current = range;
      }
    };

    chart.timeScale().subscribeVisibleLogicalRangeChange(handleVisibleLogicalRangeChange);
    const detachResize = attachResizeObserver(container, chart);

    return () => {
      const currentVisibleRange = chart.timeScale().getVisibleLogicalRange();
      if (currentVisibleRange) {
        visibleLogicalRangeRef.current = currentVisibleRange;
      }
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(handleVisibleLogicalRangeChange);
      if (replayMode) {
        chart.unsubscribeClick(handleReplayClick);
      }
      detachResize();
      chart.remove();
    };
  }, [
    candles,
    combined,
    forecast,
    forecastCandles,
    hasCandles,
    hasForecastCandles,
    hasReplayForecastCandles,
    layers.bollinger,
    layers.candles,
    layers.ema50,
    layers.forecast,
    layers.labels,
    layers.macd,
    layers.momentum,
    layers.rsi,
    layers.sma20,
    layers.volume,
    layers.vwap,
    onReplaySelect,
    real,
    replay,
    replayBase,
    replayMode,
    showSeriesLabels,
    symbol,
  ]);

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div
        data-testid="timesfm-chart-frame"
        data-replay-mode={replayMode ? "true" : "false"}
        className={`min-h-[560px] flex-1 overflow-hidden rounded border bg-[#101113] ${
          replayMode ? "border-[#caa7ff]/60" : "border-white/10"
        }`}
      >
        <div ref={chartContainerRef} data-testid="timesfm-chart-host" className="h-full min-h-[560px] w-full" />
      </div>
    </div>
  );
}
