"""
fib.py — Standalone Fibonacci A-B-C Tactical Pacing & Profit-Taking App
-----------------------------------------------------------------------
Self-contained Streamlit app for charting a user-entered ticker, setting
A-B-C pivots, and reviewing 3-tier extension targets (0.618 / 1.000 / 1.618)
alongside retracement and invalidation levels.

No config.json, no cross-repo imports, and no default ticker lists.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


PERIOD_OPTIONS = {
    "6M": "6mo",
    "1Y": "1y",
    "2Y": "2y",
    "5Y": "5y",
}


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fetch daily OHLCV data for a single ticker via yfinance."""
    sym = ticker.strip().upper()
    if not sym:
        return pd.DataFrame()

    df = yf.download(
        tickers=sym,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        if sym in df.columns.get_level_values(-1):
            df = df.xs(sym, axis=1, level=-1)
        else:
            df.columns = df.columns.get_level_values(0)

    needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[needed].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.dropna(subset=["Close"]).sort_index()
    return df


def _nearest_index(dates: list, target_date) -> int:
    """Return index of date in `dates` closest to `target_date`."""
    target_ts = pd.Timestamp(target_date)
    diffs = [abs((d - target_ts).total_seconds()) for d in dates]
    return int(np.argmin(diffs))


def compute_abc_levels(
    price_a: float,
    price_b: float,
    price_c: float,
    direction: str,
) -> dict:
    """
    Compute A-B-C retracements and extension targets.

    - Bullish impulse (A -> B up, C pullback):
        Extension targets project upward from C using |B - A|.
        Retracements measure pullbacks inside the A -> B leg.
    - Bearish impulse (A -> B down, C bounce):
        Extension targets project downward from C using |A - B|.
    """
    leg_ab = abs(price_b - price_a)
    if direction == "Bullish (A Low -> B High -> C Pullback)":
        ext_0618 = price_c + 0.618 * leg_ab
        ext_1000 = price_c + 1.000 * leg_ab
        ext_1618 = price_c + 1.618 * leg_ab
        ret_0382 = price_b - 0.382 * leg_ab
        ret_0500 = price_b - 0.500 * leg_ab
        ret_0618 = price_b - 0.618 * leg_ab
        ret_0786 = price_b - 0.786 * leg_ab
    else:
        ext_0618 = price_c - 0.618 * leg_ab
        ext_1000 = price_c - 1.000 * leg_ab
        ext_1618 = price_c - 1.618 * leg_ab
        ret_0382 = price_b + 0.382 * leg_ab
        ret_0500 = price_b + 0.500 * leg_ab
        ret_0618 = price_b + 0.618 * leg_ab
        ret_0786 = price_b + 0.786 * leg_ab

    return {
        "leg_ab": leg_ab,
        "ext_0618": ext_0618,
        "ext_1000": ext_1000,
        "ext_1618": ext_1618,
        "ret_0382": ret_0382,
        "ret_0500": ret_0500,
        "ret_0618": ret_0618,
        "ret_0786": ret_0786,
    }


def build_chart(
    df: pd.DataFrame,
    ticker: str,
    date_a: pd.Timestamp,
    price_a: float,
    date_b: pd.Timestamp,
    price_b: float,
    date_c: pd.Timestamp,
    price_c: float,
    levels: dict,
    show_retracements: bool,
    show_extensions: bool,
) -> go.Figure:
    fig = go.Figure()

    if {"Open", "High", "Low", "Close"}.issubset(df.columns):
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=ticker,
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                mode="lines",
                name=ticker,
            )
        )

    # A -> B -> C pivot path
    fig.add_trace(
        go.Scatter(
            x=[date_a, date_b, date_c],
            y=[price_a, price_b, price_c],
            mode="lines+markers+text",
            text=["A", "B", "C"],
            textposition="top center",
            line=dict(color="#f59e0b", width=2.5, dash="dash"),
            marker=dict(size=10, color="#f59e0b"),
            name="A-B-C Pivots",
        )
    )

    if show_extensions:
        ext_lines = [
            ("Ext 0.618 (Tier 1)", levels["ext_0618"], "#10b981", "dot"),
            ("Ext 1.000 (Tier 2)", levels
