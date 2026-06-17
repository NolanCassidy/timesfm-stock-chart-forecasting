from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from stock_predictor import predict_prices_pipe_out, replay_prices_pipe_out


app = FastAPI(
    title="TimesFM Stock Chart Forecasting API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ForecastRequest(BaseModel):
    name: str
    period: str = "max"
    interval: str = "5m"
    horizon_len: int | None = 60
    max_context_points: int | None = 1024
    forecast_input_mode: str | None = "price"


class ReplayRequest(ForecastRequest):
    origin_date: str


class ForecastResponse(BaseModel):
    real_dates: List[str] | None = None
    real_values: List[float] | None = None
    ohlcv_dates: List[str] | None = None
    open_values: List[float] | None = None
    high_values: List[float] | None = None
    low_values: List[float] | None = None
    close_values: List[float] | None = None
    volume_values: List[float] | None = None
    forecast_intervals: List[str] | None = None
    forecast_values: List[float] | None = None
    forecast_open_values: List[float] | None = None
    forecast_high_values: List[float] | None = None
    forecast_low_values: List[float] | None = None
    forecast_close_values: List[float] | None = None
    forecast_volume_values: List[float] | None = None
    response_msg: str | None = None


class ReplayResponse(BaseModel):
    origin_date: str | None = None
    origin_price: float | None = None
    replay_forecast_dates: List[str] | None = None
    replay_forecast_values: List[float] | None = None
    replay_forecast_open_values: List[float] | None = None
    replay_forecast_high_values: List[float] | None = None
    replay_forecast_low_values: List[float] | None = None
    replay_forecast_close_values: List[float] | None = None
    replay_forecast_volume_values: List[float] | None = None
    replay_actual_dates: List[str] | None = None
    replay_actual_values: List[float] | None = None
    response_msg: str | None = None


@app.get("/")
async def healthcheck():
    return {
        "name": "TimesFM Stock Chart Forecasting API",
        "endpoints": ["/api/stocks", "/api/replay"],
    }


@app.post("/api/stocks", response_model=ForecastResponse)
async def forecast(data: ForecastRequest):
    return await predict_prices_pipe_out(
        ticker=data.name,
        period=data.period,
        interval=data.interval,
        horizon_len=data.horizon_len,
        max_context_points=data.max_context_points,
        forecast_input_mode=data.forecast_input_mode,
    )


@app.post("/api/replay", response_model=ReplayResponse)
async def replay(data: ReplayRequest):
    return await replay_prices_pipe_out(
        ticker=data.name,
        period=data.period,
        interval=data.interval,
        origin_date=data.origin_date,
        horizon_len=data.horizon_len,
        max_context_points=data.max_context_points,
        forecast_input_mode=data.forecast_input_mode,
    )
