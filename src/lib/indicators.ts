import type { CandlePoint, ChartPoint } from "@/lib/timesfm";

export type IndicatorPoint = ChartPoint;

function finite(value: number) {
  return Number.isFinite(value);
}

export function percentChange(start: number, end: number) {
  if (!finite(start) || !finite(end) || start === 0) {
    return 0;
  }

  return ((end - start) / start) * 100;
}

export function simpleMovingAverage(points: ChartPoint[], period: number): IndicatorPoint[] {
  if (period <= 1 || points.length < period) {
    return [];
  }

  const output: IndicatorPoint[] = [];
  let sum = 0;

  points.forEach((point, index) => {
    sum += point.value;
    if (index >= period) {
      sum -= points[index - period].value;
    }

    if (index >= period - 1) {
      output.push({
        time: point.time,
        value: sum / period,
      });
    }
  });

  return output;
}

export function exponentialMovingAverage(points: ChartPoint[], period: number): IndicatorPoint[] {
  if (period <= 1 || points.length < period) {
    return [];
  }

  const output: IndicatorPoint[] = [];
  const multiplier = 2 / (period + 1);
  let ema = points.slice(0, period).reduce((sum, point) => sum + point.value, 0) / period;

  output.push({
    time: points[period - 1].time,
    value: ema,
  });

  for (let index = period; index < points.length; index += 1) {
    ema = (points[index].value - ema) * multiplier + ema;
    output.push({
      time: points[index].time,
      value: ema,
    });
  }

  return output;
}

export function relativeStrengthIndex(points: ChartPoint[], period = 14): IndicatorPoint[] {
  if (points.length <= period) {
    return [];
  }

  let gainSum = 0;
  let lossSum = 0;

  for (let index = 1; index <= period; index += 1) {
    const delta = points[index].value - points[index - 1].value;
    gainSum += Math.max(delta, 0);
    lossSum += Math.max(-delta, 0);
  }

  let averageGain = gainSum / period;
  let averageLoss = lossSum / period;
  const output: IndicatorPoint[] = [];

  const pushRsi = (point: ChartPoint) => {
    const rs = averageLoss === 0 ? 100 : averageGain / averageLoss;
    const value = averageLoss === 0 ? 100 : 100 - 100 / (1 + rs);
    output.push({
      time: point.time,
      value: Math.max(0, Math.min(100, value)),
    });
  };

  pushRsi(points[period]);

  for (let index = period + 1; index < points.length; index += 1) {
    const delta = points[index].value - points[index - 1].value;
    averageGain = (averageGain * (period - 1) + Math.max(delta, 0)) / period;
    averageLoss = (averageLoss * (period - 1) + Math.max(-delta, 0)) / period;
    pushRsi(points[index]);
  }

  return output;
}

export function momentum(points: ChartPoint[], period = 5): IndicatorPoint[] {
  if (points.length <= period) {
    return [];
  }

  return points.slice(period).map((point, index) => {
    const previous = points[index].value;
    return {
      time: point.time,
      value: percentChange(previous, point.value),
    };
  });
}

export type BollingerPoint = ChartPoint & {
  upper: number;
  basis: number;
  lower: number;
};

export function bollingerBands(points: ChartPoint[], period = 20, multiplier = 2): BollingerPoint[] {
  if (points.length < period) {
    return [];
  }

  const output: BollingerPoint[] = [];
  let sum = 0;
  let sumSquares = 0;

  points.forEach((point, index) => {
    sum += point.value;
    sumSquares += point.value * point.value;

    if (index >= period) {
      const previous = points[index - period].value;
      sum -= previous;
      sumSquares -= previous * previous;
    }

    if (index >= period - 1) {
      const mean = sum / period;
      const variance = Math.max(0, sumSquares / period - mean * mean);
      const deviation = Math.sqrt(variance);
      output.push({
        time: point.time,
        value: mean,
        basis: mean,
        upper: mean + deviation * multiplier,
        lower: mean - deviation * multiplier,
      });
    }
  });

  return output;
}

export type MacdPoint = ChartPoint & {
  macd: number;
  signal: number;
  histogram: number;
};

export function macd(points: ChartPoint[], fast = 12, slow = 26, signalPeriod = 9): MacdPoint[] {
  const fastEma = exponentialMovingAverage(points, fast);
  const slowEma = exponentialMovingAverage(points, slow);
  const closeByTime = new Map(points.map((point) => [String(point.time), point.value]));
  const fastByTime = new Map(fastEma.map((point) => [String(point.time), point.value]));

  const macdLine = slowEma
    .map((slowPoint) => {
      const fastValue = fastByTime.get(String(slowPoint.time));
      const close = closeByTime.get(String(slowPoint.time));
      if (!finite(fastValue ?? Number.NaN) || !finite(close ?? Number.NaN) || close === 0) {
        return undefined;
      }

      return {
        time: slowPoint.time,
        value: (((fastValue ?? 0) - slowPoint.value) / (close ?? 1)) * 100,
      };
    })
    .filter((point): point is ChartPoint => Boolean(point));

  const signalLine = exponentialMovingAverage(macdLine, signalPeriod);
  const signalByTime = new Map(signalLine.map((point) => [String(point.time), point.value]));

  return macdLine
    .map((point) => {
      const signal = signalByTime.get(String(point.time));
      if (!finite(signal ?? Number.NaN)) {
        return undefined;
      }

      const macdValue = point.value;
      return {
        time: point.time,
        value: macdValue,
        macd: macdValue,
        signal: signal ?? 0,
        histogram: macdValue - (signal ?? 0),
      };
    })
    .filter((point): point is MacdPoint => Boolean(point));
}

export function volumeWeightedAveragePrice(candles: CandlePoint[]): IndicatorPoint[] {
  let cumulativeTypicalVolume = 0;
  let cumulativeVolume = 0;

  return candles
    .map((candle) => {
      const volume = Math.max(0, candle.volume || 0);
      if (volume === 0) {
        return undefined;
      }

      const typicalPrice = (candle.high + candle.low + candle.close) / 3;
      cumulativeTypicalVolume += typicalPrice * volume;
      cumulativeVolume += volume;

      return {
        time: candle.time,
        value: cumulativeTypicalVolume / cumulativeVolume,
      };
    })
    .filter((point): point is IndicatorPoint => Boolean(point));
}

export function forecastSegment(
  points: IndicatorPoint[],
  forecastPoints: ChartPoint[],
  includeAnchor?: IndicatorPoint,
) {
  const forecastTimes = new Set(forecastPoints.map((point) => String(point.time)));
  const projected = points.filter((point) => forecastTimes.has(String(point.time)));

  if (!includeAnchor || projected.length === 0) {
    return projected;
  }

  return [includeAnchor, ...projected];
}

export function lastPoint<T>(points: T[]) {
  return points.length ? points[points.length - 1] : undefined;
}
