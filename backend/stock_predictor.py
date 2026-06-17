import yfinance as yf
import pandas as pd
import timesfm
import numpy as np
from collections import OrderedDict
from dateutil.relativedelta import relativedelta
import math
import re

# Loading the model
tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')
_compiled_config = None
_download_cache = {}
_forecast_records_cache = OrderedDict()
MAX_CONTEXT_POINTS = 1024
MIN_CONTEXT_POINTS = 32
MAX_CONFIGURABLE_CONTEXT_POINTS = 4096
MAX_FORECAST_CACHE_ITEMS = 512
MAX_INTERACTIVE_SCANNER_TICKERS = 75
FORECAST_INPUT_MODES = {"price", "percent"}
PRICE_FIELDS = {"open", "high", "low", "close"}
CREATIVE_TFM_STRATEGIES = {
    "adaptive_timesfm",
    "tfm_path_momentum",
    "tfm_deviation_revert",
    "tfm_vol_squeeze",
    "tfm_residual_corrected",
    "tfm_meta_vote",
    "tfm_adaptive_ensemble",
}
SUPPORTED_STRATEGIES = {"long_cash", "long_short"} | CREATIVE_TFM_STRATEGIES
INTRADAY_LIMIT_PERIODS = {
    "1m": ("7d", 7),
    "2m": ("60d", 60),
    "5m": ("60d", 60),
    "15m": ("60d", 60),
    "30m": ("60d", 60),
    "90m": ("60d", 60),
    "1h": ("730d", 730),
}
PERIOD_DAYS = {
    "1d": 1,
    "5d": 5,
    "7d": 7,
    "1mo": 31,
    "3mo": 93,
    "6mo": 186,
    "1y": 366,
    "2y": 732,
    "5y": 1825,
    "10y": 3650,
    "ytd": 366,
}


def _bounded_context_points(value, default=MAX_CONTEXT_POINTS):
    try:
        context_points = int(value or default)
    except (TypeError, ValueError):
        context_points = int(default)
    return max(MIN_CONTEXT_POINTS, min(context_points, MAX_CONFIGURABLE_CONTEXT_POINTS))


def _forecast_input_mode(value):
    value = str(value or "price").strip().lower()
    aliases = {
        "pct": "percent",
        "return": "percent",
        "returns": "percent",
        "percent_returns": "percent",
    }
    value = aliases.get(value, value)
    return value if value in FORECAST_INPUT_MODES else "price"


def _normalize_inputs_enabled(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _period_days(period: str):
    period = str(period).lower()
    if period in PERIOD_DAYS:
        return PERIOD_DAYS[period]
    match = re.match(r'^(\d+)(d|wk|mo|y)$', period)
    if not match:
        return None
    value, unit = int(match.group(1)), match.group(2)
    if unit == "d":
        return value
    if unit == "wk":
        return value * 7
    if unit == "mo":
        return value * 31
    if unit == "y":
        return value * 366
    return None


def _period_multiple(period: str, multiple: int):
    match = re.match(r'^(\d+)([a-zA-Z]+)$', str(period).lower())
    if not match:
        return None
    value, unit = int(match.group(1)), match.group(2)
    return f"{value * multiple}{unit}"


def _timestamp_shift_back(timestamp, period: str, multiple: int = 1):
    if multiple <= 0:
        return pd.Timestamp(timestamp)
    shifted_period = _period_multiple(period, multiple)
    if not shifted_period:
        return pd.Timestamp(timestamp)
    _, shifted, _ = get_time_delta(timestamp, shifted_period, back=True)
    return shifted


def _date_format_for_interval(interval: str):
    if interval[-1] in {'m', 'h'}:
        return "%Y-%m-%d %H:%M:%S"
    return "%Y-%m-%d"


def _close_series(close_data):
    if isinstance(close_data, pd.DataFrame):
        close_data = close_data.iloc[:, 0]
    return close_data.dropna().astype(float)


def _download_period_for_interval(interval: str, requested_period: str):
    requested_period = requested_period.lower()
    if interval not in INTRADAY_LIMIT_PERIODS:
        return "max"
    limit_period, limit_days = INTRADAY_LIMIT_PERIODS[interval]
    requested_days = _period_days(requested_period)
    if requested_days and requested_days <= limit_days:
        return requested_period
    return limit_period


def _data_limit_note(interval: str, requested_period: str):
    download_period = _download_period_for_interval(interval, requested_period)
    if interval in INTRADAY_LIMIT_PERIODS and download_period != requested_period.lower():
        return (
            f"Note: {interval} data is limited by the data source, "
            f"so this uses available {download_period} intraday history."
        )
    return None


def _series_cache_token(series):
    if series.empty:
        return None
    return (
        len(series),
        str(series.index[0]),
        str(series.index[-1]),
        round(float(series.iloc[-1]), 8),
    )


def _forecast_cache_key(
        ticker,
        period,
        interval,
        horizon_len,
        max_context_points,
        max_windows,
        signal_every,
        window_mode,
        origin_positions,
        full_close):
    return (
        ticker.upper(),
        period,
        interval,
        int(horizon_len),
        int(max_context_points),
        int(max_windows),
        int(signal_every),
        window_mode,
        tuple(origin_positions),
        _series_cache_token(full_close),
    )


def _forecast_cache_get(key):
    if key not in _forecast_records_cache:
        return None
    _forecast_records_cache.move_to_end(key)
    return _forecast_records_cache[key]


def _forecast_cache_set(key, forecast_records):
    _forecast_records_cache[key] = forecast_records
    _forecast_records_cache.move_to_end(key)
    while len(_forecast_records_cache) > MAX_FORECAST_CACHE_ITEMS:
        _forecast_records_cache.popitem(last=False)


def get_time_delta(time_date, freq:str, back:bool=False):
    """
    Compute a time delta from a reference date.
        
    Returns
    -------

    last_dt : pd.Timestamp
        The reference date as a Pandas Timestamp.
    beginning_date : pd.Timestamp or None
        The resulting date after applying the delta if `back=True`. None if `back=False`.
    tm_delta : dateutil.relativedelta.relativedelta
        The relativedelta object representing the computed delta.
    """
    last_dt = pd.to_datetime(time_date)
    
    # parse number and unit
    m = re.match(r'^(\d+)([a-zA-Z]+)$', freq)

    if not m:
        raise ValueError(f"Invalid freq {freq}")
    number_freq, unit = int(m.group(1)), m.group(2)

    if back:
        number_freq *= -1

    deltas = {
        'm': relativedelta(minutes=number_freq),
        'h': relativedelta(hours=number_freq),
        'd': relativedelta(days=number_freq),
        'wk': relativedelta(weeks=number_freq),
        'mo': relativedelta(months=number_freq),
        'y': relativedelta(years=number_freq)
    }
    if unit not in deltas:
        raise ValueError(f"Invalid freq unit {unit}")
    
    tm_delta = deltas[unit]
    beginning_date = last_dt + tm_delta if back else None
    return last_dt, beginning_date, tm_delta

def fetch_stock_frame(ticker: str, period: str, interval: str, force_refresh: bool = False):
    """
    Fetch stock OHLCV data and the demanded window where the user asked for it.
    """
    period = str(period or "max").lower()
    download_period = _download_period_for_interval(interval, period)
    cache_key = (ticker.upper(), download_period, interval)
    if not force_refresh and cache_key in _download_cache:
        stock_data = _download_cache[cache_key].copy()
    else:
        stock_data = yf.download(
            ticker,
            period=download_period,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
        if not stock_data.empty:
            _download_cache[cache_key] = stock_data.copy()
    if stock_data.empty:
        return None, None, 'Empty download.'

    end_date = stock_data.index.max()

    if period == 'max':
        stock_data_demanded = stock_data
        return stock_data, stock_data_demanded, None
    
    elif period == 'ytd':
        beginning_date = pd.Timestamp(year=end_date.year, month=1, day=1, tz=end_date.tz)
    
    else:
        _, beginning_date, _ = get_time_delta(end_date, period, back=True)
        beginning_date = max(beginning_date, stock_data.index.min())
    
    stock_data_demanded = stock_data.loc[stock_data.index >= beginning_date]

    return stock_data, stock_data_demanded, None


def fetch_stock_data(ticker: str, period: str, interval: str):
    """
    Fetching the stocks and created two data Series
        stock_data: mainly for prediction, as more points can yield to better prediction
        stock_data_demanded: same data but only in the window where the user asked for
    """
    stock_data, stock_data_demanded, message = fetch_stock_frame(ticker, period, interval)
    if message:
        return None, None, message
    return stock_data['Close'], stock_data_demanded['Close'], None


def _numeric_column_series(frame, column_name):
    column_data = frame[column_name]
    if isinstance(column_data, pd.DataFrame):
        column_data = column_data.iloc[:, 0]
    return column_data.astype(float)


def serialize_ohlcv_frame(frame, date_format: str):
    aligned = _aligned_ohlcv_frame(frame)
    if aligned.empty:
        return {}

    return {
        "open_values": [_safe_float(value) for value in aligned["open"].values],
        "high_values": [_safe_float(value) for value in aligned["high"].values],
        "low_values": [_safe_float(value) for value in aligned["low"].values],
        "close_values": [_safe_float(value) for value in aligned["close"].values],
        "volume_values": [_safe_float(value, 0.0) for value in aligned["volume"].values],
        "ohlcv_dates": aligned.index.strftime(date_format).tolist(),
    }


def _aligned_ohlcv_frame(frame):
    required_columns = ["Open", "High", "Low", "Close", "Volume"]
    if frame is None or frame.empty or any(column not in frame for column in required_columns):
        return pd.DataFrame()

    columns = {
        "open": _numeric_column_series(frame, "Open"),
        "high": _numeric_column_series(frame, "High"),
        "low": _numeric_column_series(frame, "Low"),
        "close": _numeric_column_series(frame, "Close"),
        "volume": _numeric_column_series(frame, "Volume").fillna(0),
    }
    return pd.concat(columns, axis=1).dropna(subset=["open", "high", "low", "close"])


def _finite_path_value(path, index, fallback):
    if path is None or index >= len(path):
        return fallback
    value = _safe_float(path[index], fallback)
    return value if math.isfinite(value) else fallback


def _clamp(value, low, high):
    if low > high:
        low, high = high, low
    return min(max(value, low), high)


def _recent_percentile(series, percentile, fallback):
    cleaned = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna()
    if cleaned.empty:
        return fallback
    value = float(cleaned.quantile(percentile))
    return value if math.isfinite(value) else fallback


def _percent_change_input_values(values):
    series = pd.Series(np.asarray(values, dtype=float).reshape(-1))
    series = series.replace([np.inf, -np.inf], np.nan).ffill().bfill().dropna()
    if len(series) < MIN_CONTEXT_POINTS + 1:
        return None

    percent_changes = (series.pct_change() * 100.0).replace([np.inf, -np.inf], np.nan).dropna()
    if len(percent_changes) < MIN_CONTEXT_POINTS:
        return None

    cap = max(_recent_percentile(percent_changes.abs(), 0.99, 2.0) * 1.5, 0.05)
    cap = min(max(cap, 0.05), 25.0)
    return percent_changes.clip(-cap, cap).values.astype(float)


def _level_path_from_percent_changes(history_values, forecast_percent_path, horizon_len: int):
    history = pd.Series(np.asarray(history_values, dtype=float).reshape(-1))
    history = history.replace([np.inf, -np.inf], np.nan).dropna()
    if history.empty:
        return _clean_float_array(forecast_percent_path)

    last_value = _safe_float(history.iloc[-1], math.nan)
    if not math.isfinite(last_value) or last_value <= 0:
        return _clean_float_array(forecast_percent_path)

    forecast_changes = np.asarray(forecast_percent_path, dtype=float).reshape(-1)[:horizon_len]
    forecast_changes = forecast_changes[np.isfinite(forecast_changes)]
    if len(forecast_changes) == 0:
        return forecast_changes

    recent_changes = (history.pct_change() * 100.0).replace([np.inf, -np.inf], np.nan).dropna()
    cap = max(_recent_percentile(recent_changes.abs(), 0.99, 2.0) * 2.0, 0.05)
    cap = min(max(cap, 0.05), 25.0)
    forecast_changes = np.clip(forecast_changes, -cap, cap)

    path = []
    current_value = last_value
    for change_pct in forecast_changes:
        current_value *= max(0.01, 1.0 + (float(change_pct) / 100.0))
        path.append(max(0.01, current_value))
    return _clean_float_array(path)


def _forecast_ohlcv_from_raw_paths(aligned, raw_paths, horizon_len: int):
    raw_paths = dict(raw_paths)
    recent = aligned.tail(min(len(aligned), 80))
    last_close = _safe_float(aligned["close"].iloc[-1])
    if not math.isfinite(last_close) or last_close <= 0:
        return {}

    recent_close = recent["close"].replace(0, np.nan)
    upper_wick_pct = _recent_percentile(
        ((recent["high"] - pd.concat([recent["open"], recent["close"]], axis=1).max(axis=1)) / recent_close).clip(lower=0),
        0.5,
        0.001,
    )
    lower_wick_pct = _recent_percentile(
        ((pd.concat([recent["open"], recent["close"]], axis=1).min(axis=1) - recent["low"]) / recent_close).clip(lower=0),
        0.5,
        0.001,
    )
    candle_range_pct = _recent_percentile(((recent["high"] - recent["low"]) / recent_close).clip(lower=0), 0.5, 0.004)
    abs_return_pct = _recent_percentile(recent["close"].pct_change().abs(), 0.5, 0.001)
    volume_median = _recent_percentile(recent["volume"], 0.5, 0.0)
    volume_cap = max(_recent_percentile(recent["volume"], 0.95, volume_median) * 4.0, volume_median * 8.0, 1.0)
    gap_limit = max(0.01, min(0.08, candle_range_pct * 4.0))

    forecast_open = []
    forecast_high = []
    forecast_low = []
    forecast_close = []
    forecast_volume = []
    previous_close = last_close

    for index in range(horizon_len):
        raw_open = _finite_path_value(raw_paths.get("open"), index, previous_close)
        raw_close = _finite_path_value(raw_paths.get("close"), index, previous_close)
        raw_high = _finite_path_value(raw_paths.get("high"), index, max(raw_open, raw_close))
        raw_low = _finite_path_value(raw_paths.get("low"), index, min(raw_open, raw_close))
        raw_volume = _finite_path_value(raw_paths.get("volume"), index, volume_median)

        open_price = _clamp(raw_open, previous_close * (1 - gap_limit), previous_close * (1 + gap_limit))
        close_price = max(0.01, raw_close)
        body_high = max(open_price, close_price)
        body_low = min(open_price, close_price)
        range_floor = max(body_high * candle_range_pct, abs(close_price - open_price))
        high_price = max(raw_high, body_high + max(body_high * upper_wick_pct, range_floor * 0.15))
        low_price = min(raw_low, body_low - max(body_low * lower_wick_pct, range_floor * 0.15))
        low_price = max(0.01, min(low_price, body_low))

        forecast_move = abs((close_price / open_price) - 1) if open_price else 0.0
        activity_multiplier = 0.75 + min(forecast_move / max(abs_return_pct, 0.0001), 4.0) * 0.18
        blended_volume = (max(0.0, raw_volume) * 0.7) + (volume_median * activity_multiplier * 0.3)
        volume_value = _clamp(blended_volume, 0.0, volume_cap)

        forecast_open.append(_safe_float(open_price))
        forecast_high.append(_safe_float(high_price))
        forecast_low.append(_safe_float(low_price))
        forecast_close.append(_safe_float(close_price))
        forecast_volume.append(_safe_float(volume_value, 0.0))
        previous_close = close_price

    return {
        "forecast_open_values": forecast_open,
        "forecast_high_values": forecast_high,
        "forecast_low_values": forecast_low,
        "forecast_close_values": forecast_close,
        "forecast_volume_values": forecast_volume,
    }


def forecast_ohlcv_from_frame(
        frame,
        horizon_len: int,
        max_context_points: int = MAX_CONTEXT_POINTS,
        normalize_inputs=True,
        forecast_input_mode: str = "price"):
    aligned = _aligned_ohlcv_frame(frame)
    if aligned.empty:
        return {}

    forecast_input_mode = _forecast_input_mode(forecast_input_mode)
    fields = ["open", "high", "low", "close", "volume"]
    field_values = {
        field: aligned[field].ffill().bfill().values.astype(float)
        for field in fields
    }
    input_modes = {}
    inputs = []
    for field in fields:
        field_input = field_values[field]
        input_modes[field] = "price"
        if forecast_input_mode == "percent" and field in PRICE_FIELDS:
            percent_input = _percent_change_input_values(field_input)
            if percent_input is not None:
                field_input = percent_input
                input_modes[field] = "percent"
        inputs.append(field_input)

    forecast_records = model_predict_paths_batch(
        inputs,
        horizon_len=horizon_len,
        batch_size=len(fields),
        max_context_points=max_context_points,
        normalize_inputs=normalize_inputs,
    )
    raw_paths = {
        field: forecast_records[index]["forecast_path"]
        for index, field in enumerate(fields)
        if index < len(forecast_records)
    }
    for field, input_mode in input_modes.items():
        if input_mode == "percent" and field in raw_paths:
            raw_paths[field] = _level_path_from_percent_changes(
                field_values[field],
                raw_paths[field],
                horizon_len,
            )

    return _forecast_ohlcv_from_raw_paths(aligned, raw_paths, horizon_len)


# Predict with TimesFM
def model_predict_prices(
        historical_data,
        context_len,
        horizon_len,
        normalize_inputs=True,
        forecast_input_mode: str = "price"):
    global _compiled_config
    # The compile step do changes with every data to make sure that it handle the new context_len
    context_len = _bounded_context_points(context_len)
    normalize_inputs = _normalize_inputs_enabled(normalize_inputs)
    forecast_input_mode = _forecast_input_mode(forecast_input_mode)
    compile_config = (context_len, horizon_len, normalize_inputs)
    if compile_config != _compiled_config:
        tfm.compile(
            timesfm.ForecastConfig(
                max_context=context_len,
                max_horizon=horizon_len,
                normalize_inputs=normalize_inputs,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        _compiled_config = compile_config
    # TimesFM expects a list of time series, even for a single series
    historical_values = np.asarray(historical_data, dtype=float).reshape(-1)
    model_input = historical_values
    uses_percent_input = False
    if forecast_input_mode == "percent":
        percent_input = _percent_change_input_values(historical_values)
        if percent_input is not None:
            model_input = percent_input
            uses_percent_input = True
    model_input = model_input[-context_len:]
    inputs = [model_input.reshape(len(model_input))]
    
    point_forecast, quantile_forecast = tfm.forecast(
        horizon=horizon_len,
        inputs=inputs,
    )

    forecast_path = point_forecast[0]
    if uses_percent_input:
        forecast_path = _level_path_from_percent_changes(
            historical_values,
            forecast_path,
            horizon_len,
        )

    return forecast_path, quantile_forecast[0]


def model_predict_prices_batch(historical_inputs, horizon_len, batch_size=32, normalize_inputs=True):
    forecast_records = model_predict_paths_batch(
        historical_inputs,
        horizon_len,
        batch_size,
        normalize_inputs=normalize_inputs,
    )
    return [record["forecast_price"] for record in forecast_records]


def model_predict_paths_batch(
        historical_inputs,
        horizon_len,
        batch_size=32,
        max_context_points=MAX_CONTEXT_POINTS,
        normalize_inputs=True):
    global _compiled_config
    context_len = _bounded_context_points(max_context_points)
    normalize_inputs = _normalize_inputs_enabled(normalize_inputs)
    compile_config = (context_len, horizon_len, normalize_inputs)
    if compile_config != _compiled_config:
        tfm.compile(
            timesfm.ForecastConfig(
                max_context=context_len,
                max_horizon=horizon_len,
                normalize_inputs=normalize_inputs,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        _compiled_config = compile_config

    forecasts = []
    for start in range(0, len(historical_inputs), batch_size):
        inputs = [
            historical_data[-context_len:].reshape(min(len(historical_data), context_len))
            for historical_data in historical_inputs[start:start + batch_size]
        ]
        point_forecast, quantile_forecast = tfm.forecast(
            horizon=horizon_len,
            inputs=inputs,
        )
        for offset, forecast in enumerate(point_forecast):
            forecast_path = _clean_float_array(forecast)
            quantile_path = None
            if quantile_forecast is not None and len(quantile_forecast) > offset:
                quantile_path = quantile_forecast[offset]
            forecasts.append({
                "forecast_price": float(forecast_path[-1]) if len(forecast_path) else math.nan,
                "forecast_path": forecast_path,
                "quantile_path": quantile_path,
            })
    return forecasts


def _clean_float_array(values):
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def _safe_float(value, fallback=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    if not math.isfinite(value):
        return float(fallback)
    return value


def _horizon_realized_volatility(history, horizon_len):
    returns = history.pct_change().dropna()
    if len(returns) < 2:
        return 0.0
    lookback = min(len(returns), max(20, horizon_len * 6))
    bar_vol = float(returns.tail(lookback).std())
    if not math.isfinite(bar_vol):
        return 0.0
    return max(0.0, bar_vol * math.sqrt(max(1, horizon_len)))


def _trend_regime(history, horizon_len):
    if len(history) < 8:
        return "flat", 0.0

    long_window = min(len(history), max(20, horizon_len * 8))
    short_window = min(long_window, max(5, horizon_len * 2))
    if long_window <= short_window:
        short_window = max(3, long_window // 2)

    short_avg = float(history.tail(short_window).mean())
    long_avg = float(history.tail(long_window).mean())
    if long_avg <= 0:
        return "flat", 0.0

    trend_score = (short_avg / long_avg) - 1
    momentum_window = min(len(history) - 1, max(3, horizon_len * 3))
    momentum_base = float(history.iloc[-momentum_window])
    momentum = (float(history.iloc[-1]) / momentum_base) - 1 if momentum_base > 0 else 0.0
    combined_score = (trend_score * 0.65) + (momentum * 0.35)

    if combined_score > 0.002:
        return "up", combined_score
    if combined_score < -0.002:
        return "down", combined_score
    return "flat", combined_score


def _quantile_width_pct(quantile_path, current_price, fallback):
    if quantile_path is None or current_price <= 0:
        return fallback
    values = np.asarray(quantile_path, dtype=float)
    if values.size == 0:
        return fallback
    if values.ndim > 1:
        values = values[-1]
    values = values.reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return fallback

    low, high = np.percentile(values, [10, 90])
    width = (float(high) - float(low)) / current_price
    if not math.isfinite(width) or width < 0:
        return fallback
    return width


def _path_agreement(path_returns, direction):
    if len(path_returns) == 0 or direction == 0:
        return 0.0
    if direction > 0:
        return float(np.mean(path_returns > 0))
    return float(np.mean(path_returns < 0))


def _price_zscore(history, horizon_len):
    if len(history) < 8:
        return 0.0
    lookback = min(len(history), max(20, horizon_len * 10))
    recent = history.tail(lookback).astype(float)
    std = float(recent.std())
    if not math.isfinite(std) or std <= 0:
        return 0.0
    return (float(recent.iloc[-1]) - float(recent.mean())) / std


def _deviation_revert_prefilter_allows(history, horizon_len):
    """Return True only when a Deviation Revert trade is possible before TimesFM checks."""
    price_zscore = _price_zscore(history, horizon_len)
    return price_zscore <= -0.65 or price_zscore >= 0.80


def _forecast_slope(path_returns):
    if len(path_returns) < 2:
        return 0.0
    x_values = np.arange(len(path_returns), dtype=float)
    slope = np.polyfit(x_values, path_returns, 1)[0]
    return float(slope * len(path_returns))


def _prior_error_bias(prior_model_errors, realized_vol):
    if not prior_model_errors:
        return 0.0
    recent_errors = prior_model_errors[-20:]
    bias = float(np.mean(recent_errors))
    limit = max(0.0025, realized_vol)
    return max(-limit, min(limit, bias * 0.50))


def _timesfm_features(
        forecast_path,
        quantile_path,
        history,
        current_price,
        horizon_len,
        user_threshold,
        prior_model_errors=None):
    forecast_price = float(forecast_path[-1])
    forecast_return = (forecast_price / current_price) - 1
    direction = 1 if forecast_return > 0 else -1 if forecast_return < 0 else 0
    path_returns = (forecast_path / current_price) - 1
    path_agreement = _path_agreement(path_returns, direction)
    realized_vol = _horizon_realized_volatility(history, horizon_len)
    quantile_width = _quantile_width_pct(quantile_path, current_price, realized_vol)
    trend_state, trend_score = _trend_regime(history, horizon_len)
    adaptive_threshold = max(user_threshold, min(0.010, max(0.0002, realized_vol * 0.06)))
    uncertainty = max(0.0005, realized_vol * 0.12, quantile_width * 0.06)
    confidence = abs(forecast_return) / uncertainty
    price_zscore = _price_zscore(history, horizon_len)
    residual_bias = _prior_error_bias(prior_model_errors or [], realized_vol)

    return {
        "forecast_price": forecast_price,
        "forecast_return": forecast_return,
        "direction": direction,
        "path_returns": path_returns,
        "path_agreement": path_agreement,
        "realized_vol": realized_vol,
        "quantile_width": quantile_width,
        "trend_state": trend_state,
        "trend_score": trend_score,
        "adaptive_threshold": adaptive_threshold,
        "uncertainty": uncertainty,
        "confidence": confidence,
        "price_zscore": price_zscore,
        "forecast_slope": _forecast_slope(path_returns),
        "residual_bias": residual_bias,
        "adjusted_forecast_return": forecast_return + residual_bias,
        "uncertainty_ratio": quantile_width / max(0.0005, realized_vol),
    }


def _sized_decision(signal, forecast_return, features, base_size, notes):
    if signal == "cash":
        position_size = 0.0
    else:
        position_size = min(1.0, max(0.20, base_size))
    return {
        "signal": signal,
        "forecast_return": forecast_return,
        "position_size": position_size,
        "confidence": features["confidence"],
        "path_agreement": features["path_agreement"],
        "adaptive_threshold": features["adaptive_threshold"],
        "realized_vol": features["realized_vol"],
        "quantile_width": features["quantile_width"],
        "trend_state": features["trend_state"],
        "trend_score": features["trend_score"],
        "decision_notes": notes,
    }


def _creative_subdecision(strategy, features):
    forecast_return = features["forecast_return"]
    adjusted_return = features["adjusted_forecast_return"]
    threshold = features["adaptive_threshold"]
    confidence = features["confidence"]
    path_agreement = features["path_agreement"]
    trend_state = features["trend_state"]
    price_zscore = features["price_zscore"]
    slope = features["forecast_slope"]
    uncertainty_ratio = features["uncertainty_ratio"]

    if strategy == "adaptive_timesfm":
        long_allowed = (
            forecast_return > threshold
            and path_agreement >= 0.55
            and (trend_state != "down" or confidence >= 0.65)
        )
        short_allowed = (
            forecast_return < -threshold
            and path_agreement >= 0.55
            and trend_state != "up"
        )
        signal = "long" if long_allowed else "short" if short_allowed else "cash"
        confidence_component = min(1.0, max(0.25, (confidence - 0.20) / 1.40))
        path_component = min(1.0, max(0.45, 0.55 + (path_agreement - 0.55) * 1.1))
        trend_aligned = (
            (signal == "long" and trend_state == "up")
            or (signal == "short" and trend_state == "down")
        )
        size = confidence_component * path_component * (1.0 if trend_aligned else 0.78)
        notes = f"path {path_agreement * 100:.0f}%, trend {trend_state}, conf {confidence:.2f}"
        return _sized_decision(signal, forecast_return, features, size, notes)

    if strategy == "tfm_path_momentum":
        long_allowed = (
            forecast_return > threshold
            and slope > 0
            and path_agreement >= 0.70
            and trend_state != "down"
        )
        short_allowed = (
            forecast_return < -threshold
            and slope < 0
            and path_agreement >= 0.70
            and trend_state == "down"
        )
        signal = "long" if long_allowed else "short" if short_allowed else "cash"
        size = min(1.0, 0.25 + confidence * 0.35 + path_agreement * 0.35)
        notes = f"path momentum, slope {slope * 100:.2f}%, trend {trend_state}"
        return _sized_decision(signal, forecast_return, features, size, notes)

    if strategy == "tfm_deviation_revert":
        trend_pressure = min(0.65, abs(features["trend_score"]) * 18)
        uncertainty_pressure = min(0.35, max(0.0, uncertainty_ratio - 1.35) * 0.18)
        long_z = 0.65 + uncertainty_pressure
        short_z = 0.80 + uncertainty_pressure
        if trend_state == "down":
            long_z += trend_pressure
        if trend_state == "up":
            short_z += trend_pressure

        forecast_floor = -threshold - max(0.0005, features["realized_vol"] * 0.10)
        forecast_ceiling = threshold + max(0.0005, features["realized_vol"] * 0.10)
        extreme_z = abs(price_zscore) >= 1.75
        path_ok = path_agreement >= (0.40 if extreme_z else 0.50)
        long_allowed = (
            price_zscore <= -long_z
            and forecast_return > forecast_floor
            and path_ok
            and not (trend_state == "down" and confidence > 1.8)
        )
        short_allowed = (
            price_zscore >= short_z
            and forecast_return < forecast_ceiling
            and path_ok
            and not (trend_state == "up" and confidence > 1.8)
        )
        signal = "long" if long_allowed else "short" if short_allowed else "cash"
        z_component = min(1.0, abs(price_zscore) / 2.25)
        regime_component = 0.82 if (
            (signal == "long" and trend_state == "down")
            or (signal == "short" and trend_state == "up")
        ) else 1.0
        size = (0.25 + z_component * 0.55 + min(confidence, 1.0) * 0.20) * regime_component
        notes = (
            f"deviation z {price_zscore:.2f} "
            f"(L{long_z:.2f}/S{short_z:.2f}), "
            f"trend {trend_state}, path {path_agreement * 100:.0f}%"
        )
        return _sized_decision(signal, forecast_return, features, size, notes)

    if strategy == "tfm_vol_squeeze":
        squeeze = uncertainty_ratio <= 1.95
        long_allowed = (
            squeeze
            and forecast_return > threshold
            and path_agreement >= 0.75
            and trend_state != "down"
        )
        short_allowed = (
            squeeze
            and forecast_return < -threshold
            and path_agreement >= 0.75
            and trend_state == "down"
        )
        signal = "long" if long_allowed else "short" if short_allowed else "cash"
        squeeze_component = max(0.0, min(1.0, (2.10 - uncertainty_ratio) / 1.35))
        size = 0.25 + squeeze_component * 0.45 + min(confidence, 1.0) * 0.30
        notes = f"squeeze ratio {uncertainty_ratio:.2f}, path {path_agreement * 100:.0f}%"
        return _sized_decision(signal, forecast_return, features, size, notes)

    if strategy == "tfm_residual_corrected":
        long_allowed = (
            adjusted_return > threshold
            and path_agreement >= 0.50
            and trend_state != "down"
        )
        short_allowed = (
            adjusted_return < -threshold
            and path_agreement >= 0.50
            and trend_state == "down"
        )
        signal = "long" if long_allowed else "short" if short_allowed else "cash"
        bias_bonus = min(0.35, abs(features["residual_bias"]) / max(0.0005, features["realized_vol"]))
        size = 0.25 + min(confidence, 1.0) * 0.45 + bias_bonus
        notes = (
            f"resid adj {adjusted_return * 100:.2f}%, "
            f"bias {features['residual_bias'] * 100:.2f}%"
        )
        return _sized_decision(signal, adjusted_return, features, size, notes)

    return _sized_decision("cash", forecast_return, features, 0.0, "")


def _creative_timesfm_decision(
        strategy,
        forecast_path,
        quantile_path,
        history,
        current_price,
        horizon_len,
        user_threshold,
        prior_model_errors=None):
    features = _timesfm_features(
        forecast_path=forecast_path,
        quantile_path=quantile_path,
        history=history,
        current_price=current_price,
        horizon_len=horizon_len,
        user_threshold=user_threshold,
        prior_model_errors=prior_model_errors,
    )

    if strategy != "tfm_meta_vote":
        return _creative_subdecision(strategy, features)

    sub_strategies = [
        "adaptive_timesfm",
        "tfm_path_momentum",
        "tfm_deviation_revert",
        "tfm_vol_squeeze",
        "tfm_residual_corrected",
    ]
    sub_decisions = [_creative_subdecision(name, features) for name in sub_strategies]
    long_votes = [decision for decision in sub_decisions if decision["signal"] == "long"]
    short_votes = [decision for decision in sub_decisions if decision["signal"] == "short"]

    if len(long_votes) >= 2 and len(long_votes) > len(short_votes):
        signal = "long"
        matching_votes = long_votes
    elif len(short_votes) >= 2 and len(short_votes) > len(long_votes):
        signal = "short"
        matching_votes = short_votes
    else:
        signal = "cash"
        matching_votes = []

    if matching_votes:
        avg_size = sum(decision["position_size"] for decision in matching_votes) / len(matching_votes)
        vote_boost = min(1.0, 0.70 + len(matching_votes) * 0.08)
        size = avg_size * vote_boost
    else:
        size = 0.0
    notes = f"meta votes L{len(long_votes)}/S{len(short_votes)}, conf {features['confidence']:.2f}"
    return _sized_decision(
        signal,
        features["forecast_return"],
        features,
        size,
        notes,
    )


ENSEMBLE_STRATEGIES = [
    "adaptive_timesfm",
    "tfm_deviation_revert",
    "tfm_path_momentum",
    "tfm_vol_squeeze",
]


def _candidate_strategy_return(decision, actual_return):
    if decision["signal"] == "long":
        return actual_return * decision["position_size"]
    if decision["signal"] == "short":
        return -actual_return * decision["position_size"]
    return 0.0


def _ensemble_score(state):
    recent_returns = state["returns"][-12:]
    if len(recent_returns) < 3:
        return -0.05
    invested_returns = [value for value in recent_returns if abs(value) > 1e-12]
    if len(invested_returns) < 2:
        return -0.04
    recent_total = np.prod([1 + value for value in recent_returns]) - 1
    win_rate = sum(1 for value in invested_returns if value > 0) / len(invested_returns)
    drawdown = abs(_max_drawdown_pct(_equity_curve_from_returns(recent_returns))) / 100
    return recent_total + (win_rate - 0.50) * 0.05 - drawdown * 0.50


def _equity_curve_from_returns(returns):
    equity = 1.0
    values = [equity]
    for value in returns:
        equity *= 1 + value
        values.append(equity)
    return values


def _adaptive_ensemble_decision(
        forecast_path,
        quantile_path,
        history,
        current_price,
        horizon_len,
        user_threshold,
        prior_model_errors,
        ensemble_state):
    features = _timesfm_features(
        forecast_path=forecast_path,
        quantile_path=quantile_path,
        history=history,
        current_price=current_price,
        horizon_len=horizon_len,
        user_threshold=user_threshold,
        prior_model_errors=prior_model_errors,
    )
    candidate_decisions = {
        name: _creative_subdecision(name, features)
        for name in ENSEMBLE_STRATEGIES
    }
    scored = sorted(
        (
            (_ensemble_score(ensemble_state[name]), name)
            for name in ENSEMBLE_STRATEGIES
        ),
        reverse=True,
    )
    best_score, selected_name = scored[0]
    selected_decision = candidate_decisions[selected_name]
    if best_score <= -0.015 or selected_decision["signal"] == "cash":
        signal = "cash"
        size = 0.0
    else:
        signal = selected_decision["signal"]
        size = selected_decision["position_size"] * min(1.0, max(0.35, 0.70 + best_score * 6))

    notes = (
        f"ensemble {selected_name} score {best_score:.3f}, "
        f"{selected_decision['decision_notes']}"
    )
    return _sized_decision(
        signal,
        selected_decision["forecast_return"],
        features,
        size,
        notes,
    ), candidate_decisions


def _adaptive_timesfm_decision(
        forecast_path,
        quantile_path,
        history,
        current_price,
        horizon_len,
        user_threshold):
    return _creative_timesfm_decision(
        strategy="adaptive_timesfm",
        forecast_path=forecast_path,
        quantile_path=quantile_path,
        history=history,
        current_price=current_price,
        horizon_len=horizon_len,
        user_threshold=user_threshold,
    )


def _max_drawdown_pct(equity_values):
    peak = equity_values[0]
    max_drawdown = 0
    for value in equity_values:
        peak = max(peak, value)
        drawdown = (value / peak) - 1
        max_drawdown = min(max_drawdown, drawdown)
    return max_drawdown * 100


def _timestamp_for_index(value, index):
    timestamp = pd.Timestamp(value)
    timezone = getattr(index, "tz", None)
    if timezone is not None:
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(timezone)
        else:
            timestamp = timestamp.tz_convert(timezone)
    elif timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp


def _risk_metrics_from_returns(strategy_returns, return_dates, risk_free_annual_pct=0.0):
    clean_returns = [
        float(value)
        for value in strategy_returns
        if value is not None and math.isfinite(float(value))
    ]
    if len(clean_returns) < 2:
        return {
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "mean_return_pct": clean_returns[0] * 100 if clean_returns else 0.0,
            "return_std_pct": 0.0,
            "downside_std_pct": 0.0,
            "risk_periods_per_year": 0.0,
        }

    if return_dates and len(return_dates) >= 2:
        start_date = pd.Timestamp(return_dates[0])
        end_date = pd.Timestamp(return_dates[-1])
        elapsed_days = max((end_date - start_date).total_seconds() / 86400, 1)
        periods_per_year = min(252 * 390, len(clean_returns) / (elapsed_days / 365.25))
    else:
        periods_per_year = 252

    returns = np.asarray(clean_returns, dtype=float)
    risk_free_per_period = (float(risk_free_annual_pct or 0.0) / 100) / max(periods_per_year, 1)
    excess_returns = returns - risk_free_per_period
    mean_excess = float(np.mean(excess_returns))
    std = float(np.std(excess_returns, ddof=1))
    downside = excess_returns[excess_returns < 0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) >= 2 else 0.0
    annualizer = math.sqrt(max(periods_per_year, 1))

    return {
        "sharpe_ratio": (mean_excess / std * annualizer) if std > 0 else 0.0,
        "sortino_ratio": (mean_excess / downside_std * annualizer) if downside_std > 0 else 0.0,
        "mean_return_pct": float(np.mean(returns)) * 100,
        "return_std_pct": std * 100,
        "downside_std_pct": downside_std * 100,
        "risk_periods_per_year": periods_per_year,
    }


def _split_tickers(tickers):
    if isinstance(tickers, str):
        raw_tickers = tickers.split(",")
    else:
        raw_tickers = tickers or []
    cleaned = []
    seen = set()
    for ticker in raw_tickers:
        value = str(ticker).strip().upper()
        if not value or value in seen:
            continue
        seen.add(value)
        cleaned.append(value)
    return cleaned


def _scanner_candidate_score(point):
    confidence = _safe_float(point.get("confidence"))
    path_agreement = _safe_float(point.get("path_agreement_pct")) / 100
    forecast_strength = abs(_safe_float(point.get("forecast_return_pct")))
    adaptive_threshold = max(0.01, abs(_safe_float(point.get("adaptive_threshold_pct"))))
    trend_score = abs(_safe_float(point.get("trend_score_pct")))
    realized_vol = max(0.01, abs(_safe_float(point.get("realized_vol_pct"))))
    return (
        confidence * 1.35
        + path_agreement * 0.85
        + min(3.0, forecast_strength / adaptive_threshold) * 0.35
        + min(2.0, trend_score / max(realized_vol, 0.01)) * 0.15
        - min(2.0, realized_vol) * 0.04
    )


def _scanner_trade_return(point, notional_leverage, stop_loss_pct, take_profit_pct, slippage_bps):
    signal = point.get("signal")
    underlying_return = _safe_float(point.get("actual_return_pct")) / 100
    side_return = underlying_return if signal == "long" else -underlying_return
    account_return = side_return * notional_leverage
    exit_reason = "horizon"
    stop_return = -abs(float(stop_loss_pct or 0)) / 100
    take_return = abs(float(take_profit_pct or 0)) / 100
    if stop_return < 0 and account_return <= stop_return:
        account_return = stop_return
        exit_reason = "stop"
    if take_return > 0 and account_return >= take_return:
        account_return = take_return
        exit_reason = "take_profit"

    round_trip_cost = max(0.0, float(slippage_bps or 0.0)) * 2 / 10000 * notional_leverage
    return account_return - round_trip_cost, side_return, exit_reason


def _scanner_day_key(timestamp):
    return pd.Timestamp(timestamp).date().isoformat()


def _normalize_scanner_candidate(raw_candidate):
    candidate = dict(raw_candidate)
    origin_value = (
        candidate.get("origin_ts")
        or candidate.get("origin_date")
    )
    exit_value = (
        candidate.get("exit_ts")
        or candidate.get("exit_date")
        or candidate.get("target_date")
    )
    candidate["origin_ts"] = pd.Timestamp(origin_value)
    candidate["exit_ts"] = pd.Timestamp(exit_value)
    if "score" not in candidate:
        candidate["score"] = _scanner_candidate_score(candidate)
    return candidate


def _serialize_scanner_candidate(candidate):
    row = dict(candidate)
    origin_ts = pd.Timestamp(row.get("origin_ts") or row.get("origin_date"))
    exit_ts = pd.Timestamp(row.get("exit_ts") or row.get("exit_date") or row.get("target_date"))
    row["origin_ts"] = origin_ts.isoformat()
    row["exit_ts"] = exit_ts.isoformat()
    return row


def _simulate_scanner_candidate_pool(
        candidate_pool,
        ticker_list,
        ticker_summaries,
        skipped_tickers,
        interval,
        starting_capital,
        max_open_positions,
        top_k,
        max_gross_leverage,
        max_trade_leverage,
        min_confidence,
        stop_loss_pct,
        take_profit_pct,
        daily_loss_limit_pct,
        slippage_bps,
        allow_shorts,
        request_details,
        response_prefix="Paper scanner backtest processed.",
        include_candidate_pool=False):
    starting_capital = max(1.0, float(starting_capital or 1000))
    max_open_positions = max(1, int(max_open_positions or 1))
    top_k = max(1, int(top_k or 1))
    max_gross_leverage = max(0.25, min(float(max_gross_leverage or 1), 30.0))
    max_trade_leverage = max(0.25, min(float(max_trade_leverage or 1), 20.0))
    min_confidence = max(0.0, float(min_confidence or 0.0))

    normalized_pool = []
    candidates_by_time = {}
    for raw_candidate in candidate_pool or []:
        candidate = _normalize_scanner_candidate(raw_candidate)
        signal = candidate.get("signal")
        if signal == "cash" or not signal:
            continue
        normalized_pool.append(candidate)
        if signal == "short" and not allow_shorts:
            continue
        if _safe_float(candidate.get("confidence")) < min_confidence:
            continue
        candidates_by_time.setdefault(candidate["origin_ts"], []).append(candidate)

    if not candidates_by_time:
        result = {
            "response_msg": "No scanner candidates passed the portfolio filters. "
                            "Try lowering min confidence or allowing more sides.\n"
                            f"{request_details}",
            "ticker_summaries": ticker_summaries,
            "skipped_tickers": skipped_tickers,
            "candidate_count": len(normalized_pool),
        }
        if include_candidate_pool:
            result["candidate_pool"] = [
                _serialize_scanner_candidate(candidate)
                for candidate in normalized_pool
            ]
        return result

    equity = starting_capital
    day_start_equity = equity
    current_day = None
    active_positions = []
    closed_trades = []
    equity_curve = []
    daily_loss_halts = set()
    skipped_no_slot = 0
    skipped_daily_cap = 0
    skipped_gross_cap = 0
    gross_exposure_samples = []
    eligible_candidate_count = sum(len(items) for items in candidates_by_time.values())

    def close_due(up_to_timestamp):
        nonlocal equity, current_day, day_start_equity, active_positions
        due = sorted(
            [position for position in active_positions if position["exit_ts"] <= up_to_timestamp],
            key=lambda position: position["exit_ts"],
        )
        for position in due:
            exit_day = _scanner_day_key(position["exit_ts"])
            if current_day != exit_day:
                current_day = exit_day
                day_start_equity = equity
            start_equity = equity
            equity *= max(0.0, 1 + position["account_return"])
            position["entry_equity"] = start_equity
            position["exit_equity"] = equity
            position["pnl_dollars"] = equity - start_equity
            closed_trades.append(position)
            equity_curve.append({
                "date": position["exit_ts"].strftime(_date_format_for_interval(interval)),
                "equity": equity,
            })
        if due:
            due_ids = {id(position) for position in due}
            active_positions = [
                position for position in active_positions
                if id(position) not in due_ids
            ]

    for origin_ts in sorted(candidates_by_time):
        close_due(origin_ts)
        if equity <= 0:
            break

        day_key = _scanner_day_key(origin_ts)
        if current_day != day_key:
            current_day = day_key
            day_start_equity = equity
        daily_return_pct = (equity / max(day_start_equity, 1e-12) - 1) * 100
        if daily_return_pct <= -abs(float(daily_loss_limit_pct or 0)):
            daily_loss_halts.add(day_key)
            skipped_daily_cap += len(candidates_by_time[origin_ts])
            continue

        active_tickers = {position["ticker"] for position in active_positions}
        current_gross = sum(position["notional_leverage"] for position in active_positions)
        slots = max(0, max_open_positions - len(active_positions))
        if slots <= 0:
            skipped_no_slot += len(candidates_by_time[origin_ts])
            continue

        candidates = [
            candidate for candidate in sorted(
                candidates_by_time[origin_ts],
                key=lambda item: item["score"],
                reverse=True,
            )
            if candidate["ticker"] not in active_tickers
        ][:min(top_k, slots)]
        if not candidates:
            continue

        available_gross = max(0.0, max_gross_leverage - current_gross)
        desired = []
        for candidate in candidates:
            confidence = _safe_float(candidate.get("confidence"))
            position_size = max(0.20, _safe_float(candidate.get("position_size_pct")) / 100)
            confidence_boost = min(1.0, max(0.35, confidence / max(min_confidence, 0.35)))
            desired.append(min(max_trade_leverage, max_trade_leverage * position_size * confidence_boost))
        desired_total = sum(desired)
        if desired_total <= 0 or available_gross <= 0:
            skipped_gross_cap += len(candidates)
            continue
        gross_scale = min(1.0, available_gross / desired_total)

        for candidate, desired_leverage in zip(candidates, desired):
            notional_leverage = desired_leverage * gross_scale
            if notional_leverage <= 0:
                skipped_gross_cap += 1
                continue
            account_return, side_return, exit_reason = _scanner_trade_return(
                candidate,
                notional_leverage=notional_leverage,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                slippage_bps=slippage_bps,
            )
            active_positions.append({
                "ticker": candidate["ticker"],
                "side": candidate["signal"],
                "entry_date": candidate["origin_ts"].strftime(_date_format_for_interval(interval)),
                "exit_date": candidate["exit_ts"].strftime(_date_format_for_interval(interval)),
                "origin_ts": candidate["origin_ts"],
                "exit_ts": candidate["exit_ts"],
                "entry_price": candidate["current_price"],
                "exit_price": candidate["exit_price"],
                "forecast_return_pct": candidate["forecast_return_pct"],
                "underlying_return_pct": side_return * 100,
                "account_return": account_return,
                "account_return_pct": account_return * 100,
                "notional_leverage": notional_leverage,
                "confidence": candidate.get("confidence", 0),
                "score": candidate["score"],
                "exit_reason": exit_reason,
                "decision_notes": candidate.get("decision_notes", ""),
            })
        gross_exposure_samples.append(sum(position["notional_leverage"] for position in active_positions))

    close_due(pd.Timestamp.max)
    if not closed_trades:
        result = {
            "response_msg": "Scanner found candidates but none were closed. "
                            "Try a shorter horizon or more history.\n"
                            f"{request_details}",
            "ticker_summaries": ticker_summaries,
            "skipped_tickers": skipped_tickers,
            "candidate_count": len(normalized_pool),
            "eligible_candidate_count": eligible_candidate_count,
        }
        if include_candidate_pool:
            result["candidate_pool"] = [
                _serialize_scanner_candidate(candidate)
                for candidate in normalized_pool
            ]
        return result

    equity_values = [starting_capital] + [point["equity"] for point in equity_curve]
    trade_returns = [trade["account_return_pct"] / 100 for trade in closed_trades]
    trade_dates = [trade["exit_ts"] for trade in closed_trades]
    wins = [trade for trade in closed_trades if trade["account_return_pct"] > 0]
    final_equity = equity
    total_return_pct = (final_equity / starting_capital - 1) * 100
    metrics = {
        "starting_capital": starting_capital,
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "trade_count": len(closed_trades),
        "win_rate_pct": len(wins) / len(closed_trades) * 100,
        "max_drawdown_pct": _max_drawdown_pct(equity_values),
        "avg_trade_return_pct": sum(trade["account_return_pct"] for trade in closed_trades) / len(closed_trades),
        "best_trade_return_pct": max(trade["account_return_pct"] for trade in closed_trades),
        "worst_trade_return_pct": min(trade["account_return_pct"] for trade in closed_trades),
        "daily_loss_halts": len(daily_loss_halts),
        "skipped_daily_cap": skipped_daily_cap,
        "skipped_no_slot": skipped_no_slot,
        "skipped_gross_cap": skipped_gross_cap,
        "avg_gross_exposure": (
            sum(gross_exposure_samples) / len(gross_exposure_samples)
            if gross_exposure_samples else 0
        ),
        "max_gross_leverage": max_gross_leverage,
        "max_trade_leverage": max_trade_leverage,
        "max_open_positions": max_open_positions,
        "top_k": top_k,
        "ticker_count": len(ticker_list),
        "active_ticker_count": len({trade["ticker"] for trade in closed_trades}),
        "candidate_count": len(normalized_pool),
        "eligible_candidate_count": eligible_candidate_count,
    }
    metrics.update(_risk_metrics_from_returns(trade_returns, trade_dates))

    by_ticker = {}
    for trade in closed_trades:
        row = by_ticker.setdefault(trade["ticker"], {
            "ticker": trade["ticker"],
            "trades": 0,
            "wins": 0,
            "return_pct_sum": 0.0,
            "best_trade_pct": -999.0,
            "worst_trade_pct": 999.0,
        })
        row["trades"] += 1
        row["wins"] += 1 if trade["account_return_pct"] > 0 else 0
        row["return_pct_sum"] += trade["account_return_pct"]
        row["best_trade_pct"] = max(row["best_trade_pct"], trade["account_return_pct"])
        row["worst_trade_pct"] = min(row["worst_trade_pct"], trade["account_return_pct"])
    ticker_rankings = []
    for row in by_ticker.values():
        row["avg_trade_return_pct"] = row["return_pct_sum"] / row["trades"]
        row["win_rate_pct"] = row["wins"] / row["trades"] * 100
        ticker_rankings.append(row)
    ticker_rankings = sorted(
        ticker_rankings,
        key=lambda row: (row["return_pct_sum"], row["win_rate_pct"]),
        reverse=True,
    )

    result = {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "trades": closed_trades,
        "ticker_rankings": ticker_rankings,
        "ticker_summaries": ticker_summaries,
        "skipped_tickers": skipped_tickers,
        "response_msg": f"{response_prefix}\n{request_details}",
    }
    if include_candidate_pool:
        result["candidate_pool"] = [
            _serialize_scanner_candidate(candidate)
            for candidate in normalized_pool
        ]
    return result


def scanner_portfolio_replay_pipe_out(
        candidate_pool,
        tickers,
        interval: str = "5m",
        starting_capital: float = 1000.0,
        max_open_positions: int = 5,
        top_k: int = 1,
        max_gross_leverage: float = 6.0,
        max_trade_leverage: float = 3.0,
        min_confidence: float = 0.25,
        stop_loss_pct: float = 3.0,
        take_profit_pct: float = 7.0,
        daily_loss_limit_pct: float = 6.0,
        slippage_bps: float = 2.0,
        allow_shorts: bool = True,
        ticker_summaries=None,
        skipped_tickers=None):
    ticker_list = _split_tickers(tickers)
    if not ticker_list:
        ticker_list = sorted({
            str(candidate.get("ticker", "")).upper()
            for candidate in candidate_pool or []
            if candidate.get("ticker")
        })
    request_details = (
        "Replay details: "
        f"[tickers: {len(ticker_list)}, interval: {interval}, "
        f"top_k: {top_k}, max_open: {max_open_positions}, "
        f"max_gross: {max_gross_leverage}x, max_trade: {max_trade_leverage}x, "
        f"min_confidence: {min_confidence}]"
    )
    return _simulate_scanner_candidate_pool(
        candidate_pool=candidate_pool,
        ticker_list=ticker_list,
        ticker_summaries=ticker_summaries or [],
        skipped_tickers=skipped_tickers or [],
        interval=interval,
        starting_capital=starting_capital,
        max_open_positions=max_open_positions,
        top_k=top_k,
        max_gross_leverage=max_gross_leverage,
        max_trade_leverage=max_trade_leverage,
        min_confidence=min_confidence,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        daily_loss_limit_pct=daily_loss_limit_pct,
        slippage_bps=slippage_bps,
        allow_shorts=allow_shorts,
        request_details=request_details,
        response_prefix="Saved candidate replay processed.",
        include_candidate_pool=False,
    )


async def _call_scanner_progress(progress_callback, event):
    if not progress_callback:
        return
    result = progress_callback(event)
    if hasattr(result, "__await__"):
        await result


async def scanner_portfolio_backtest_pipe_out(
        tickers,
        period: str = "1mo",
        interval: str = "5m",
        horizon_len: int = 5,
        max_windows: int = 32,
        strategy: str = "tfm_deviation_revert",
        signal_threshold_pct: float = 0.1,
        signal_every: int = 1,
        window_mode: str = "daily",
        starting_capital: float = 1000.0,
        max_open_positions: int = 5,
        top_k: int = 1,
        max_gross_leverage: float = 6.0,
        max_trade_leverage: float = 3.0,
        min_confidence: float = 0.25,
        stop_loss_pct: float = 3.0,
        take_profit_pct: float = 7.0,
        daily_loss_limit_pct: float = 6.0,
        slippage_bps: float = 2.0,
        max_context_points: int = 256,
        allow_shorts: bool = True,
        max_tickers: int = MAX_INTERACTIVE_SCANNER_TICKERS,
        fast_prefilter: bool = False,
        capture_candidates: bool = False,
        progress_callback=None):
    ticker_list = _split_tickers(tickers)
    if not ticker_list:
        return {"response_msg": "Add at least one ticker for the paper scanner."}
    if max_tickers and len(ticker_list) > max_tickers:
        return {
            "response_msg": (
                f"Too many tickers for the interactive paper scanner "
                f"({len(ticker_list)} submitted, max {max_tickers}). "
                "Use a smaller watchlist here; large-universe testing should run from the Test Runs page."
            )
        }

    starting_capital = max(1.0, float(starting_capital or 1000))
    max_open_positions = max(1, int(max_open_positions or 1))
    top_k = max(1, int(top_k or 1))
    max_gross_leverage = max(0.25, min(float(max_gross_leverage or 1), 30.0))
    max_trade_leverage = max(0.25, min(float(max_trade_leverage or 1), 20.0))
    min_confidence = max(0.0, float(min_confidence or 0.0))
    max_context_points = max(32, min(int(max_context_points or 256), MAX_CONTEXT_POINTS))

    request_details = (
        "Request details: "
        f"[tickers: {','.join(ticker_list)}, period: {period}, interval: {interval}, "
        f"horizon_len: {horizon_len}, strategy: {strategy}, threshold: {signal_threshold_pct}, "
        f"top_k: {top_k}, max_open: {max_open_positions}, max_gross: {max_gross_leverage}x, "
        f"max_trade: {max_trade_leverage}x]"
    )
    data_limit_note = _data_limit_note(interval, period)
    if data_limit_note:
        request_details += f"\n{data_limit_note}"

    candidate_pool = []
    ticker_summaries = []
    skipped_tickers = []
    source_results = {}
    await _call_scanner_progress(progress_callback, {
        "status": "running",
        "completed": 0,
        "total": len(ticker_list),
        "message": f"Starting universe scanner for {len(ticker_list)} tickers",
    })
    for ticker_index, ticker in enumerate(ticker_list, start=1):
        result = await backtest_prices_pipe_out(
            ticker=ticker,
            period=period,
            interval=interval,
            horizon_len=horizon_len,
            max_windows=max_windows,
            strategy=strategy,
            signal_threshold_pct=signal_threshold_pct,
            signal_every=signal_every,
            leverage=1.0,
            pyramiding=1,
            window_mode=window_mode,
            max_context_points=max_context_points,
            prefilter_deviation_windows=fast_prefilter,
        )
        metrics = result.get("metrics")
        if not metrics:
            skipped_row = {
                "ticker": ticker,
                "message": result.get("response_msg", "No metrics returned"),
            }
            skipped_tickers.append(skipped_row)
            await _call_scanner_progress(progress_callback, {
                "status": "running",
                "completed": ticker_index,
                "total": len(ticker_list),
                "ticker": ticker,
                "message": f"Skipped {ticker} ({ticker_index}/{len(ticker_list)})",
                "latest_ticker": skipped_row,
                "skipped": len(skipped_tickers),
            })
            continue
        source_results[ticker] = result
        ticker_candidates = 0
        for point in result.get("points") or []:
            signal = point.get("signal")
            if signal == "cash":
                continue
            origin_ts = pd.Timestamp(point["origin_date"])
            exit_ts = pd.Timestamp(point.get("exit_date") or point.get("target_date"))
            score = _scanner_candidate_score(point)
            candidate = {
                **point,
                "ticker": ticker,
                "origin_ts": origin_ts,
                "exit_ts": exit_ts,
                "score": score,
            }
            candidate_pool.append(candidate)
            ticker_candidates += 1
        ticker_summary = {
            "ticker": ticker,
            "windows": metrics.get("windows", 0),
            "candidate_signals": ticker_candidates,
            "source_return_pct": metrics.get("total_return_pct", 0),
            "source_win_rate_pct": metrics.get("win_rate_pct", 0),
        }
        ticker_summaries.append(ticker_summary)
        await _call_scanner_progress(progress_callback, {
            "status": "running",
            "completed": ticker_index,
            "total": len(ticker_list),
            "ticker": ticker,
            "message": (
                f"Processed {ticker} ({ticker_index}/{len(ticker_list)}), "
                f"candidates={ticker_candidates}"
            ),
            "latest_ticker": ticker_summary,
            "candidate_timestamps": len({candidate["origin_ts"] for candidate in candidate_pool}),
            "candidate_count": len(candidate_pool),
            "skipped": len(skipped_tickers),
        })

    return _simulate_scanner_candidate_pool(
        candidate_pool=candidate_pool,
        ticker_list=ticker_list,
        ticker_summaries=ticker_summaries,
        skipped_tickers=skipped_tickers,
        interval=interval,
        starting_capital=starting_capital,
        max_open_positions=max_open_positions,
        top_k=top_k,
        max_gross_leverage=max_gross_leverage,
        max_trade_leverage=max_trade_leverage,
        min_confidence=min_confidence,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        daily_loss_limit_pct=daily_loss_limit_pct,
        slippage_bps=slippage_bps,
        allow_shorts=allow_shorts,
        request_details=request_details,
        include_candidate_pool=capture_candidates,
    )


async def scanner_current_signals_pipe_out(
        tickers,
        period: str = "1mo",
        interval: str = "5m",
        horizon_len: int = 5,
        strategy: str = "tfm_deviation_revert",
        signal_threshold_pct: float = 0.1,
        max_open_positions: int = 5,
        top_k: int = 1,
        max_gross_leverage: float = 6.0,
        max_trade_leverage: float = 3.0,
        min_confidence: float = 0.25,
        max_context_points: int = 256,
        allow_shorts: bool = True):
    ticker_list = _split_tickers(tickers)
    if not ticker_list:
        return {"response_msg": "Add at least one ticker for the paper signal scanner."}
    if len(ticker_list) > MAX_INTERACTIVE_SCANNER_TICKERS:
        return {
            "response_msg": (
                f"Too many tickers for the current signal scanner "
                f"({len(ticker_list)} submitted, max {MAX_INTERACTIVE_SCANNER_TICKERS}). "
                "Use a tighter paper watchlist so the signal scan stays responsive."
            ),
            "signals": [],
            "watchlist": [],
            "skipped_tickers": [],
        }

    if not horizon_len:
        horizon_len = 5 if "d" not in interval else 20
    horizon_len = max(1, int(horizon_len))
    strategy = strategy if strategy in SUPPORTED_STRATEGIES else "long_cash"
    signal_threshold = max(0, float(signal_threshold_pct or 0)) / 100
    max_open_positions = max(1, int(max_open_positions or 1))
    top_k = max(1, int(top_k or 1))
    max_gross_leverage = max(0.25, min(float(max_gross_leverage or 1), 30.0))
    max_trade_leverage = max(0.25, min(float(max_trade_leverage or 1), 20.0))
    min_confidence = max(0.0, float(min_confidence or 0.0))
    max_context_points = max(32, min(int(max_context_points or 256), MAX_CONTEXT_POINTS))
    date_format = _date_format_for_interval(interval)
    data_limit_note = _data_limit_note(interval, period)

    contexts = []
    historical_inputs = []
    skipped_tickers = []
    for ticker in ticker_list:
        stock_data, stock_data_demanded, msg_data_response = fetch_stock_data(
            ticker=ticker, period=period, interval=interval)
        if msg_data_response:
            skipped_tickers.append({"ticker": ticker, "message": msg_data_response})
            continue

        full_close = _close_series(stock_data)
        demanded_close = _close_series(stock_data_demanded)
        if len(full_close) < max(32, horizon_len * 3) or demanded_close.empty:
            skipped_tickers.append({
                "ticker": ticker,
                "message": "Not enough recent history for a current signal.",
            })
            continue

        current_price = float(full_close.iloc[-1])
        if current_price <= 0:
            skipped_tickers.append({
                "ticker": ticker,
                "message": "Latest price was not usable.",
            })
            continue

        last_date = full_close.index[-1]
        forecast_end = generate_future_datetimes(
            pd.Timestamp(last_date).strftime(date_format),
            horizon_len=horizon_len,
            freq=interval,
        )[-1]
        historical_inputs.append(full_close.values[-max_context_points:])
        contexts.append({
            "ticker": ticker,
            "history": full_close,
            "last_date": last_date,
            "forecast_end": forecast_end,
            "current_price": current_price,
        })

    if not historical_inputs:
        return {
            "response_msg": "No tickers had enough current data for paper signals.",
            "signals": [],
            "watchlist": [],
            "skipped_tickers": skipped_tickers,
        }

    forecast_records = model_predict_paths_batch(
        historical_inputs,
        horizon_len,
        max_context_points=max_context_points,
    )

    watchlist = []
    actionable = []
    for context, forecast_record in zip(contexts, forecast_records):
        forecast_path = forecast_record["forecast_path"]
        forecast_price = _safe_float(forecast_record["forecast_price"], math.nan)
        if len(forecast_path) == 0 or not math.isfinite(forecast_price):
            skipped_tickers.append({
                "ticker": context["ticker"],
                "message": "TimesFM did not return a usable forecast.",
            })
            continue

        if strategy == "tfm_adaptive_ensemble":
            ensemble_state = {name: {"returns": []} for name in ENSEMBLE_STRATEGIES}
            decision, _ = _adaptive_ensemble_decision(
                forecast_path=forecast_path,
                quantile_path=forecast_record["quantile_path"],
                history=context["history"],
                current_price=context["current_price"],
                horizon_len=horizon_len,
                user_threshold=signal_threshold,
                prior_model_errors=[],
                ensemble_state=ensemble_state,
            )
        elif strategy in CREATIVE_TFM_STRATEGIES:
            decision = _creative_timesfm_decision(
                strategy=strategy,
                forecast_path=forecast_path,
                quantile_path=forecast_record["quantile_path"],
                history=context["history"],
                current_price=context["current_price"],
                horizon_len=horizon_len,
                user_threshold=signal_threshold,
                prior_model_errors=[],
            )
        else:
            forecast_return = (forecast_price / context["current_price"]) - 1
            if forecast_return > signal_threshold:
                signal = "long"
            elif strategy == "long_short" and forecast_return < -signal_threshold:
                signal = "short"
            else:
                signal = "cash"
            decision = {
                "signal": signal,
                "forecast_return": forecast_return,
                "position_size": 1.0 if signal != "cash" else 0.0,
                "confidence": 0.0,
                "path_agreement": 0.0,
                "adaptive_threshold": signal_threshold,
                "realized_vol": _horizon_realized_volatility(context["history"], horizon_len),
                "quantile_width": 0.0,
                "trend_state": "flat",
                "trend_score": 0.0,
                "decision_notes": "",
            }

        if decision["signal"] == "short" and not allow_shorts:
            decision = {**decision, "signal": "cash", "position_size": 0.0}

        row = {
            "ticker": context["ticker"],
            "side": decision["signal"],
            "last_bar_time": pd.Timestamp(context["last_date"]).strftime(date_format),
            "forecast_end_time": pd.Timestamp(context["forecast_end"]).strftime(date_format),
            "current_price": context["current_price"],
            "forecast_price": forecast_price,
            "forecast_return_pct": _safe_float(decision["forecast_return"]) * 100,
            "position_size_pct": _safe_float(decision["position_size"]) * 100,
            "confidence": _safe_float(decision["confidence"]),
            "path_agreement_pct": _safe_float(decision["path_agreement"]) * 100,
            "adaptive_threshold_pct": _safe_float(decision["adaptive_threshold"]) * 100,
            "realized_vol_pct": _safe_float(decision["realized_vol"]) * 100,
            "trend_state": decision["trend_state"],
            "trend_score_pct": _safe_float(decision["trend_score"]) * 100,
            "decision_notes": decision["decision_notes"],
        }
        row["score"] = _scanner_candidate_score(row)
        confidence_boost = min(1.0, max(0.35, row["confidence"] / max(min_confidence, 0.35)))
        row["desired_leverage"] = (
            min(max_trade_leverage, max_trade_leverage * _safe_float(decision["position_size"]) * confidence_boost)
            if row["side"] != "cash" and row["confidence"] >= min_confidence
            else 0.0
        )
        watchlist.append(row)
        if row["desired_leverage"] > 0:
            actionable.append(row)

    actionable = sorted(actionable, key=lambda item: item["score"], reverse=True)
    slots = min(top_k, max_open_positions, len(actionable))
    selected = [dict(row) for row in actionable[:slots]]
    desired_total = sum(row["desired_leverage"] for row in selected)
    gross_scale = min(1.0, max_gross_leverage / desired_total) if desired_total > 0 else 0.0
    for row in selected:
        row["suggested_leverage"] = row["desired_leverage"] * gross_scale
    for row in watchlist:
        matching = next((signal for signal in selected if signal["ticker"] == row["ticker"]), None)
        row["suggested_leverage"] = matching["suggested_leverage"] if matching else 0.0

    metrics = {
        "ticker_count": len(ticker_list),
        "scanned_count": len(contexts),
        "actionable_count": len(actionable),
        "selected_count": len(selected),
        "top_k": top_k,
        "max_trade_leverage": max_trade_leverage,
        "max_gross_leverage": max_gross_leverage,
        "gross_signal_leverage": sum(row["suggested_leverage"] for row in selected),
        "avg_selected_confidence": (
            sum(row["confidence"] for row in selected) / len(selected)
            if selected else 0.0
        ),
    }
    request_details = (
        "Request details: "
        f"[tickers: {','.join(ticker_list)}, period: {period}, interval: {interval}, "
        f"horizon_len: {horizon_len}, strategy: {strategy}, threshold: {signal_threshold_pct}, "
        f"top_k: {top_k}, max_trade: {max_trade_leverage}x]"
    )
    return {
        "response_msg": "Current paper signals processed.\n"
                        f"{request_details}"
                        + (f"\n{data_limit_note}" if data_limit_note else ""),
        "metrics": metrics,
        "signals": selected,
        "watchlist": sorted(watchlist, key=lambda item: item["score"], reverse=True),
        "skipped_tickers": skipped_tickers,
    }


def _leveraged_trade_result(
        full_close,
        origin_position,
        target_position,
        current_price,
        actual_return,
        signal,
        position_size,
        leverage):
    if signal == "cash" or position_size <= 0 or leverage <= 0:
        return {
            "strategy_return": 0.0,
            "effective_leverage": 0.0,
            "liquidated": False,
            "exit_position": target_position,
            "exit_price": float(full_close.iloc[target_position]),
            "exit_return": actual_return,
        }

    side = 1 if signal == "long" else -1
    effective_leverage = position_size * leverage
    price_path = full_close.iloc[origin_position:target_position + 1]
    path_returns = (price_path.astype(float) / current_price) - 1
    leveraged_path_returns = path_returns * side * effective_leverage
    breach = leveraged_path_returns[leveraged_path_returns <= -0.999999]
    if not breach.empty:
        exit_label = breach.index[0]
        exit_position = full_close.index.get_loc(exit_label)
        exit_price = float(full_close.iloc[exit_position])
        exit_return = ((exit_price / current_price) - 1) * side
        return {
            "strategy_return": -1.0,
            "effective_leverage": effective_leverage,
            "liquidated": True,
            "exit_position": exit_position,
            "exit_price": exit_price,
            "exit_return": exit_return,
        }

    unlevered_side_return = actual_return * side
    return {
        "strategy_return": unlevered_side_return * effective_leverage,
        "effective_leverage": effective_leverage,
        "liquidated": False,
        "exit_position": target_position,
        "exit_price": float(full_close.iloc[target_position]),
        "exit_return": unlevered_side_return,
    }


def _evenly_sample(items, max_items):
    if len(items) <= max_items:
        return items
    sampled_indexes = pd.Series(range(len(items))).quantile(
        [i / (max_items - 1) for i in range(max_items)]
    ).round().astype(int)
    return [items[index] for index in sampled_indexes]


def _select_origin_positions(valid_origins, full_index, max_windows, signal_every, window_mode):
    sampled_origins = valid_origins[::signal_every]
    if len(sampled_origins) <= max_windows:
        return sampled_origins
    if window_mode == "spread":
        return _evenly_sample(sampled_origins, max_windows)
    if window_mode == "daily":
        grouped_positions = {}
        for position in sampled_origins:
            date_key = pd.Timestamp(full_index[position]).date()
            grouped_positions.setdefault(date_key, []).append(position)
        date_keys = sorted(grouped_positions)
        if len(date_keys) > max_windows:
            date_keys = date_keys[-max_windows:]

        base_count = max(1, max_windows // len(date_keys))
        remainder = max_windows - (base_count * len(date_keys))
        selected_positions = []
        for index, date_key in enumerate(date_keys):
            quota = base_count + (1 if index >= len(date_keys) - remainder else 0)
            selected_positions.extend(grouped_positions[date_key][-quota:])
        return sorted(selected_positions)[-max_windows:]
    return sampled_origins[-max_windows:]


# Create next time intervals
def generate_future_datetimes(last_dt_str: str, horizon_len:int, freq:str):
    """
    expected inputs:
    last_dt_str = '2024-04-01'
    horizon_len = 4
    freq = '1mo'
    """
    last_dt, _, tm_delta = get_time_delta(last_dt_str, freq=freq)
    return [last_dt + tm_delta * i for i in range(1, horizon_len + 1)]


async def predict_prices_pipe_out(
        ticker: str,
        period: str,
        interval: str,
        horizon_len:int = None,
        max_context_points: int = MAX_CONTEXT_POINTS,
        forecast_input_mode: str = "price"):
    """The Pipeline, begins by fetching to prediction and returning dict suitable with the response model of the api"""
    period = "max"
    max_context_points = _bounded_context_points(max_context_points)
    forecast_input_mode = _forecast_input_mode(forecast_input_mode)
    request_details = f"Request details: [ticker: {ticker}, "\
        f"period: {period}, interval: {interval}, horizon_len: {horizon_len}, "\
        f"max_context_points: {max_context_points}, forecast_input_mode: {forecast_input_mode}]"
    data_limit_note = _data_limit_note(interval, period)
    date_format = _date_format_for_interval(interval)
    stock_frame, demanded_frame, msg_data_response = fetch_stock_frame(
             ticker=ticker.upper(), period=period, interval=interval, force_refresh=True)
    if msg_data_response:
        return {"response_msg": msg_data_response + f"\n{request_details}"}
    
    if not horizon_len:  
        if 'd' in interval:
            horizon_len=20
        else:
            horizon_len=5
    full_close = _close_series(stock_frame['Close'])
    demanded_close = _close_series(demanded_frame['Close'])
    try:
        forecast_ohlcv = forecast_ohlcv_from_frame(
            stock_frame,
            horizon_len,
            max_context_points=max_context_points,
            forecast_input_mode=forecast_input_mode,
        )
    except Exception as exc:
        return {"response_msg": f"{exc}\n{request_details}"}
    predicted_prices = forecast_ohlcv.get("forecast_close_values", [])
    if not predicted_prices:
        context_values = full_close.values[-max_context_points:]
        predicted_prices, _ = model_predict_prices(
            context_values,
            max_context_points,
            horizon_len,
            forecast_input_mode=forecast_input_mode,
        )
    if not predicted_prices:
        return {"response_msg": f"No forecast values were produced.\n{request_details}"}
    last_price = float(demanded_close.iloc[-1])
    predicted_prices = [_safe_float(value, last_price) for value in predicted_prices]

    last_real_date = demanded_close.index[-1].strftime(date_format)
    next_intervals = generate_future_datetimes(last_real_date, horizon_len=horizon_len, freq=interval)
    
    return {
        "real_dates": demanded_close.index.strftime(date_format).tolist(),
        "real_values": [_safe_float(value) for value in demanded_close.values],
        **serialize_ohlcv_frame(demanded_frame, date_format),
        'forecast_intervals': pd.Series(next_intervals).dt.strftime(date_format).tolist(),
        "forecast_values": predicted_prices,
        **forecast_ohlcv,
        "response_msg": f"Successfully processed.\n{request_details}"\
            + (f"\n{data_limit_note}" if data_limit_note else "")
          
    }


async def replay_prices_pipe_out(
        ticker: str,
        period: str,
        interval: str,
        origin_date: str,
        horizon_len: int = None,
        max_context_points: int = MAX_CONTEXT_POINTS,
        forecast_input_mode: str = "price"):
    """Forecast from a selected historical origin and return actual future prices for comparison."""
    period = "max"
    forecast_input_mode = _forecast_input_mode(forecast_input_mode)
    request_details = f"Request details: [ticker: {ticker}, period: {period}, "\
        f"interval: {interval}, origin_date: {origin_date}, horizon_len: {horizon_len}, "\
        f"max_context_points: {max_context_points}, forecast_input_mode: {forecast_input_mode}]"
    data_limit_note = _data_limit_note(interval, period)
    date_format = _date_format_for_interval(interval)
    stock_frame, demanded_frame, msg_data_response = fetch_stock_frame(
        ticker=ticker.upper(), period=period, interval=interval, force_refresh=True)
    if msg_data_response:
        return {"response_msg": msg_data_response + f"\n{request_details}"}

    if not origin_date:
        return {"response_msg": f"Pick a historical chart point for replay.\n{request_details}"}

    if not horizon_len:
        horizon_len = 20 if 'd' in interval else 5
    horizon_len = max(1, min(int(horizon_len), 240))
    max_context_points = _bounded_context_points(max_context_points)

    full_close = _close_series(stock_frame['Close'])
    demanded_close = _close_series(demanded_frame['Close'])
    if full_close.empty or demanded_close.empty:
        return {"response_msg": f"No usable close data for replay.\n{request_details}"}

    try:
        origin_timestamp = _timestamp_for_index(origin_date, full_close.index)
    except Exception:
        return {"response_msg": f"Could not parse replay origin time: {origin_date}\n{request_details}"}

    positions = full_close.index.get_indexer([origin_timestamp], method="nearest")
    origin_position = int(positions[0]) if len(positions) else -1
    if origin_position < 0:
        return {"response_msg": f"Replay origin was not found in the downloaded data.\n{request_details}"}

    origin_timestamp = full_close.index[origin_position]
    if origin_timestamp < demanded_close.index.min() or origin_timestamp > demanded_close.index.max():
        return {"response_msg": f"Replay origin is outside the selected chart window.\n{request_details}"}

    minimum_context = max(10, horizon_len * 2)
    if origin_position < minimum_context:
        return {
            "response_msg": "Not enough prior context before that replay point. "
                            "Pick a later bar or use a longer period.\n"
                            f"{request_details}"
        }

    remaining_steps = len(full_close) - origin_position - 1
    effective_horizon = min(horizon_len, remaining_steps)
    if effective_horizon <= 0:
        return {
            "response_msg": "That replay point has no realized future bars to compare against. "
                            "Pick an earlier point.\n"
                            f"{request_details}"
        }

    origin_price = float(full_close.iloc[origin_position])
    try:
        replay_ohlcv = forecast_ohlcv_from_frame(
            stock_frame.loc[stock_frame.index <= origin_timestamp],
            effective_horizon,
            max_context_points=max_context_points,
            forecast_input_mode=forecast_input_mode,
        )
    except Exception as exc:
        return {"response_msg": f"{exc}\n{request_details}"}
    predicted_prices = replay_ohlcv.get("forecast_close_values", [])
    if not predicted_prices:
        history = full_close.iloc[:origin_position + 1]
        context_values = history.values[-max_context_points:]
        predicted_prices, _ = model_predict_prices(
            context_values,
            max_context_points,
            effective_horizon,
            forecast_input_mode=forecast_input_mode,
        )
    if not predicted_prices:
        return {"response_msg": f"No replay forecast values were produced.\n{request_details}"}
    predicted_prices = [_safe_float(value, origin_price) for value in predicted_prices]

    actual_future = full_close.iloc[origin_position + 1:origin_position + 1 + effective_horizon]
    actual_dates = actual_future.index.strftime(date_format).tolist()

    return {
        "origin_date": origin_timestamp.strftime(date_format),
        "origin_price": _safe_float(origin_price),
        "replay_forecast_dates": actual_dates,
        "replay_forecast_values": predicted_prices,
        "replay_forecast_open_values": [
            _safe_float(value, origin_price)
            for value in replay_ohlcv.get("forecast_open_values", [])
        ],
        "replay_forecast_high_values": [
            _safe_float(value, origin_price)
            for value in replay_ohlcv.get("forecast_high_values", [])
        ],
        "replay_forecast_low_values": [
            _safe_float(value, origin_price)
            for value in replay_ohlcv.get("forecast_low_values", [])
        ],
        "replay_forecast_close_values": predicted_prices,
        "replay_forecast_volume_values": [
            _safe_float(value, 0.0)
            for value in replay_ohlcv.get("forecast_volume_values", [])
        ],
        "replay_actual_dates": actual_dates,
        "replay_actual_values": [_safe_float(value) for value in actual_future.values],
        "response_msg": f"Replay generated.\n{request_details}"\
            + (f"\n{data_limit_note}" if data_limit_note else "")
    }


async def backtest_prices_pipe_out(
        ticker: str,
        period: str,
        interval: str,
        horizon_len: int = None,
        max_windows: int = 12,
        strategy: str = None,
        signal_threshold_pct: float = None,
        signal_every: int = None,
        leverage: float = None,
        pyramiding: int = None,
        window_mode: str = None,
        eval_start_date: str = None,
        eval_end_date: str = None,
        eval_slice_offset: int = None,
        risk_free_annual_pct: float = 0.0,
        max_context_points: int = MAX_CONTEXT_POINTS,
        prefilter_deviation_windows: bool = False):
    """
    Walk-forward backtest.

    The basic strategies use the final horizon forecast. The adaptive TimesFM
    strategy scores the full forecast path, quantile uncertainty, recent
    volatility, and trend regime before sizing a long or short position.
    """
    request_details = f"Request details: [ticker: {ticker}, "\
        f"period: {period}, interval: {interval}, horizon_len: {horizon_len}, "\
        f"max_windows: {max_windows}, strategy: {strategy}, "\
        f"signal_threshold_pct: {signal_threshold_pct}, "\
        f"signal_every: {signal_every}, leverage: {leverage}, "\
        f"pyramiding: {pyramiding}, "\
        f"window_mode: {window_mode}, eval_start_date: {eval_start_date}, "\
        f"eval_end_date: {eval_end_date}, eval_slice_offset: {eval_slice_offset}]"
    explicit_slice = bool(eval_start_date or eval_end_date or eval_slice_offset)
    fetch_period = "max" if explicit_slice else period
    data_limit_note = _data_limit_note(interval, fetch_period)
    if not horizon_len:
        horizon_len = 5 if 'd' not in interval else 20
    max_windows = max(2, min(int(max_windows or 96), 500))
    strategy = strategy if strategy in SUPPORTED_STRATEGIES else "long_cash"
    signal_threshold = max(0, float(signal_threshold_pct or 0)) / 100
    signal_every = max(1, int(signal_every or 1))
    leverage = max(1.0, min(float(leverage or 1), 20.0))
    pyramiding = max(1, min(int(pyramiding or 1), 20))
    max_context_points = max(32, min(int(max_context_points or MAX_CONTEXT_POINTS), MAX_CONTEXT_POINTS))
    window_mode = window_mode if window_mode in {"daily", "recent", "spread"} else "daily"
    date_format = _date_format_for_interval(interval)

    stock_data, stock_data_demanded, msg_data_response = fetch_stock_data(
             ticker=ticker.upper(), period=fetch_period, interval=interval)
    if msg_data_response:
        return {"response_msg": msg_data_response + f"\n{request_details}"}

    full_close = _close_series(stock_data)
    eval_close = _close_series(stock_data_demanded)
    if explicit_slice:
        if eval_slice_offset and not eval_start_date and not eval_end_date:
            slice_end = _timestamp_shift_back(full_close.index.max(), period, int(eval_slice_offset))
            slice_start = _timestamp_shift_back(slice_end, period, 1)
            eval_start_date = slice_start.isoformat()
            eval_end_date = slice_end.isoformat()
        if eval_start_date:
            start_timestamp = _timestamp_for_index(eval_start_date, full_close.index)
            eval_close = full_close.loc[full_close.index >= start_timestamp]
        else:
            start_timestamp = None
            eval_close = full_close
        if eval_end_date:
            end_timestamp = _timestamp_for_index(eval_end_date, full_close.index)
            eval_close = eval_close.loc[eval_close.index < end_timestamp]
        elif eval_slice_offset:
            eval_close = eval_close.loc[eval_close.index <= _timestamp_for_index(slice_end, full_close.index)]
    if len(eval_close) <= horizon_len + 1:
        return {
            "response_msg": "Not enough selected-period data to backtest. "
                            "Choose a longer period or shorter forecast horizon.\n"
                            f"{request_details}"
        }

    eval_start = eval_close.index.min()
    eval_end = eval_close.index.max()
    valid_origins = []
    for position, date_value in enumerate(full_close.index):
        target_position = position + horizon_len
        if target_position >= len(full_close):
            continue
        target_date = full_close.index[target_position]
        if date_value < eval_start or target_date > eval_end:
            continue
        if position < max(10, horizon_len * 2):
            continue
        valid_origins.append(position)

    if len(valid_origins) < 2:
        return {
            "response_msg": "Not enough complete forecast windows to backtest. "
                            "Try a longer period, a coarser interval, or a shorter horizon.\n"
                            f"{request_details}"
        }

    origin_positions = _select_origin_positions(
        valid_origins=valid_origins,
        full_index=full_close.index,
        max_windows=max_windows,
        signal_every=signal_every,
        window_mode=window_mode,
    )
    equity = 1.0
    benchmark_equity = 1.0
    points = []
    direction_hits = 0
    long_trades = 0
    profitable_trades = 0
    absolute_errors_pct = []
    equity_values = [equity]
    strategy_returns = []
    strategy_return_dates = []
    position_sizes = []
    effective_leverages = []
    confidence_values = []
    adaptive_thresholds = []
    liquidation_count = 0
    liquidated_account = False
    active_trade_exits = []
    pyramiding_blocks = 0
    window_records = []
    historical_inputs = []
    prior_model_errors = []
    ensemble_state = {
        name: {"returns": []}
        for name in ENSEMBLE_STRATEGIES
    }

    for origin_position in origin_positions:
        target_position = origin_position + horizon_len
        history = full_close.iloc[:origin_position + 1]
        current_price = float(full_close.iloc[origin_position])
        actual_price = float(full_close.iloc[target_position])
        if current_price <= 0 or actual_price <= 0:
            continue

        if (
                prefilter_deviation_windows
                and strategy == "tfm_deviation_revert"
                and not _deviation_revert_prefilter_allows(history, horizon_len)):
            continue
        context_values = history.values[-max_context_points:]
        historical_inputs.append(context_values)
        window_records.append({
            "origin_position": origin_position,
            "target_position": target_position,
            "current_price": current_price,
            "actual_price": actual_price,
        })

    if not historical_inputs:
        return {
            "response_msg": "No usable backtest windows were produced. "
                            "Try a coarser interval such as 1wk or 1mo, "
                            "or choose a shorter forecast horizon.\n"
                            f"{request_details}"
        }

    forecast_origin_positions = [record["origin_position"] for record in window_records]
    forecast_cache_key = _forecast_cache_key(
        ticker=ticker,
        period=period,
        interval=interval,
        horizon_len=horizon_len,
        max_context_points=max_context_points,
        max_windows=max_windows,
        signal_every=signal_every,
        window_mode=window_mode,
        origin_positions=forecast_origin_positions,
        full_close=full_close,
    )
    forecast_records = _forecast_cache_get(forecast_cache_key)
    forecast_cache_hit = forecast_records is not None
    if not forecast_cache_hit:
        forecast_records = model_predict_paths_batch(
            historical_inputs,
            horizon_len,
            max_context_points=max_context_points,
        )
        _forecast_cache_set(forecast_cache_key, forecast_records)

    for record, forecast_record in zip(window_records, forecast_records):
        if liquidated_account:
            break
        origin_position = record["origin_position"]
        target_position = record["target_position"]
        current_price = record["current_price"]
        actual_price = record["actual_price"]
        history = full_close.iloc[:origin_position + 1]
        forecast_path = forecast_record["forecast_path"]
        if len(forecast_path) == 0:
            continue
        forecast_price = forecast_record["forecast_price"]
        if not math.isfinite(forecast_price):
            continue

        actual_return = (actual_price / current_price) - 1
        candidate_decisions = None
        if strategy == "tfm_adaptive_ensemble":
            decision, candidate_decisions = _adaptive_ensemble_decision(
                forecast_path=forecast_path,
                quantile_path=forecast_record["quantile_path"],
                history=history,
                current_price=current_price,
                horizon_len=horizon_len,
                user_threshold=signal_threshold,
                prior_model_errors=prior_model_errors,
                ensemble_state=ensemble_state,
            )
            signal = decision["signal"]
            forecast_return = decision["forecast_return"]
            position_size = decision["position_size"]
        elif strategy in CREATIVE_TFM_STRATEGIES:
            decision = _creative_timesfm_decision(
                strategy=strategy,
                forecast_path=forecast_path,
                quantile_path=forecast_record["quantile_path"],
                history=history,
                current_price=current_price,
                horizon_len=horizon_len,
                user_threshold=signal_threshold,
                prior_model_errors=prior_model_errors,
            )
            signal = decision["signal"]
            forecast_return = decision["forecast_return"]
            position_size = decision["position_size"]
        else:
            forecast_return = (forecast_price / current_price) - 1
            if forecast_return > signal_threshold:
                signal = "long"
                position_size = 1.0
            elif strategy == "long_short" and forecast_return < -signal_threshold:
                signal = "short"
                position_size = 1.0
            else:
                signal = "cash"
                position_size = 0.0
            decision = {
                "confidence": 0.0,
                "path_agreement": 0.0,
                "adaptive_threshold": signal_threshold,
                "realized_vol": 0.0,
                "quantile_width": 0.0,
                "trend_state": "",
                "trend_score": 0.0,
                "decision_notes": "",
            }

        raw_signal = signal
        active_trade_exits = [
            exit_position
            for exit_position in active_trade_exits
            if exit_position > origin_position
        ]
        pyramiding_blocked = False
        if signal != "cash" and len(active_trade_exits) >= pyramiding:
            signal = "cash"
            position_size = 0.0
            pyramiding_blocks += 1
            pyramiding_blocked = True

        trade_result = _leveraged_trade_result(
            full_close=full_close,
            origin_position=origin_position,
            target_position=target_position,
            current_price=current_price,
            actual_return=actual_return,
            signal=signal,
            position_size=position_size,
            leverage=leverage,
        )
        strategy_return = trade_result["strategy_return"]
        strategy_returns.append(strategy_return)
        strategy_return_dates.append(full_close.index[origin_position])
        effective_leverage = trade_result["effective_leverage"]
        exit_position = trade_result["exit_position"]
        exit_price = trade_result["exit_price"]
        liquidated = trade_result["liquidated"]
        if liquidated:
            liquidation_count += 1

        if signal != "cash":
            active_trade_exits.append(exit_position)
            long_trades += 1
            if strategy_return > 0:
                profitable_trades += 1
            position_sizes.append(position_size)
            effective_leverages.append(effective_leverage)
        if strategy in CREATIVE_TFM_STRATEGIES:
            confidence_values.append(decision["confidence"])
            adaptive_thresholds.append(decision["adaptive_threshold"])
        if candidate_decisions:
            for candidate_name, candidate_decision in candidate_decisions.items():
                ensemble_state[candidate_name]["returns"].append(
                    _candidate_strategy_return(candidate_decision, actual_return)
                )
        prior_model_errors.append(actual_return - forecast_return)
        if (forecast_return >= 0 and actual_return >= 0) or (
                forecast_return < 0 and actual_return < 0):
            direction_hits += 1

        equity *= 1 + strategy_return
        if equity <= 0 or liquidated:
            equity = 0.0
            liquidated_account = liquidated
        benchmark_equity *= 1 + actual_return
        equity_values.append(equity)
        absolute_errors_pct.append(abs((forecast_price - actual_price) / actual_price) * 100)
        target_date = full_close.index[target_position].strftime(date_format)
        exit_date = full_close.index[exit_position].strftime(date_format)
        note_parts = [decision["decision_notes"]] if decision["decision_notes"] else []
        if pyramiding_blocked:
            note_parts.append(
                f"pyramiding cap {pyramiding} reached; raw {raw_signal} ignored"
            )
        if liquidated:
            note_parts.append(f"LIQUIDATED {effective_leverage:.2f}x at {exit_date}")
        elif effective_leverage:
            note_parts.append(f"{effective_leverage:.2f}x effective")

        points.append({
            "origin_date": full_close.index[origin_position].strftime(date_format),
            "target_date": target_date,
            "exit_date": exit_date,
            "current_price": current_price,
            "forecast_price": forecast_price,
            "actual_price": actual_price,
            "exit_price": exit_price,
            "forecast_return_pct": forecast_return * 100,
            "actual_return_pct": actual_return * 100,
            "strategy_return_pct": strategy_return * 100,
            "benchmark_return_pct": actual_return * 100,
            "signal": signal,
            "raw_signal": raw_signal,
            "position_size_pct": position_size * 100,
            "leverage": leverage,
            "effective_leverage": effective_leverage,
            "liquidated": liquidated,
            "confidence": decision["confidence"],
            "path_agreement_pct": decision["path_agreement"] * 100,
            "adaptive_threshold_pct": decision["adaptive_threshold"] * 100,
            "realized_vol_pct": decision["realized_vol"] * 100,
            "quantile_width_pct": decision["quantile_width"] * 100,
            "trend_state": decision["trend_state"],
            "trend_score_pct": decision["trend_score"] * 100,
            "decision_notes": "; ".join(note_parts),
            "equity": equity,
            "benchmark_equity": benchmark_equity,
        })

    if not points:
        return {
            "response_msg": "No usable backtest windows were produced. "
                            "Try a coarser interval such as 1wk or 1mo, "
                            "or choose a shorter forecast horizon.\n"
                            f"{request_details}"
        }

    buy_hold_return = (float(eval_close.iloc[-1]) / float(eval_close.iloc[0]) - 1) * 100
    metrics = {
        "windows": len(points),
        "horizon_len": horizon_len,
        "eval_start_date": eval_close.index.min().strftime(date_format),
        "eval_end_date": eval_close.index.max().strftime(date_format),
        "risk_free_annual_pct": float(risk_free_annual_pct or 0.0),
        "invested_windows": long_trades,
        "strategy": strategy,
        "signal_threshold_pct": signal_threshold * 100,
        "signal_every": signal_every,
        "window_mode": window_mode,
        "leverage": leverage,
        "pyramiding": pyramiding,
        "pyramiding_blocks": pyramiding_blocks,
        "forecast_cache_hit": forecast_cache_hit,
        "forecast_cache_size": len(_forecast_records_cache),
        "liquidated": liquidated_account,
        "liquidations": liquidation_count,
        "total_return_pct": (equity - 1) * 100,
        "window_benchmark_return_pct": (benchmark_equity - 1) * 100,
        "buy_hold_return_pct": buy_hold_return,
        "direction_accuracy_pct": direction_hits / len(points) * 100,
        "win_rate_pct": (profitable_trades / long_trades * 100) if long_trades else 0,
        "average_abs_error_pct": sum(absolute_errors_pct) / len(absolute_errors_pct),
        "max_drawdown_pct": _max_drawdown_pct(equity_values),
        "average_position_size_pct": (
            sum(position_sizes) / len(position_sizes) * 100 if position_sizes else 0
        ),
        "average_effective_leverage": (
            sum(effective_leverages) / len(effective_leverages)
            if effective_leverages else 0
        ),
        "average_confidence": (
            sum(confidence_values) / len(confidence_values) if confidence_values else 0
        ),
        "average_adaptive_threshold_pct": (
            sum(adaptive_thresholds) / len(adaptive_thresholds) * 100
            if adaptive_thresholds else signal_threshold * 100
        ),
    }
    metrics.update(
        _risk_metrics_from_returns(
            strategy_returns,
            strategy_return_dates,
            risk_free_annual_pct=risk_free_annual_pct,
        )
    )
    trades = [
        {
            "side": point["signal"],
            "entry_date": point["origin_date"],
            "entry_price": point["current_price"],
            "exit_date": point["exit_date"],
            "exit_price": point["exit_price"],
            "buy_date": point["origin_date"] if point["signal"] == "long" else point["exit_date"],
            "buy_price": point["current_price"] if point["signal"] == "long" else point["exit_price"],
            "sell_date": point["exit_date"] if point["signal"] == "long" else point["origin_date"],
            "sell_price": point["exit_price"] if point["signal"] == "long" else point["current_price"],
            "return_pct": point["strategy_return_pct"],
            "position_size_pct": point["position_size_pct"],
            "effective_leverage": point["effective_leverage"],
            "liquidated": point["liquidated"],
            "confidence": point["confidence"],
        }
        for point in points
        if point["signal"] != "cash"
    ]

    return {
        "price_dates": eval_close.index.strftime(date_format).tolist(),
        "price_values": [float(value) for value in eval_close.values],
        "points": points,
        "trades": trades,
        "metrics": metrics,
        "response_msg": f"Backtest processed.\n{request_details}"\
            + (f"\n{data_limit_note}" if data_limit_note else "")
    }
