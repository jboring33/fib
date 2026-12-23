"""
fib.py — Standalone Fibonacci A-B-C Tactical Pacing & Profit-Taking App
-----------------------------------------------------------------------
Self-contained Streamlit app for charting a user-entered ticker, filtering
out choppy markets with a Trend Clarity Gate, auto-suggesting A-B-C pivots,
toggling Heikin Ashi candles for visual pacing (while keeping Fibonacci math
anchored to real OHLC/Close prices), and reviewing 0.618 / 1.000 extension
targets alongside user-selectable retracement and invalidation levels.

Includes Guided (step-by-step) and Quick modes.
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

RETRACE_RATIOS = {
    "0.382": 0.382,
    "0.500": 0.500,
    "0.618": 0.618,
    "0.786 (Invalidation)": 0.786,
}

DEFAULT_RETRACE_SELECTION = ["0.500", "0.618", "0.786 (Invalidation)"]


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


def compute_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Heikin Ashi candles for VISUAL PACING ONLY.
    Do NOT use these values for Fibonacci pivot math, stops, or fills.
    """
    if not {"Open", "High", "Low", "Close"}.issubset(df.columns) or df.empty:
        return pd.DataFrame()

    o = df["Open"].astype(float).to_numpy()
    h = df["High"].astype(float).to_numpy()
    l = df["Low"].astype(float).to_numpy()
    c = df["Close"].astype(float).to_numpy()

    ha_close = (o + h + l + c) / 4.0
    ha_open = np.empty_like(ha_close)
    ha_open[0] = (o[0] + c[0]) / 2.0

    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_high = np.maximum.reduce([h, ha_open, ha_close])
    ha_low = np.minimum.reduce([l, ha_open, ha_close])

    return pd.DataFrame(
        {
            "Open": ha_open,
            "High": ha_high,
            "Low": ha_low,
            "Close": ha_close,
        },
        index=df.index,
    )


def _nearest_index(dates: list, target_date) -> int:
    """Return index of date in `dates` closest to `target_date`."""
    target_ts = pd.Timestamp(target_date)
    diffs = [abs((d - target_ts).total_seconds()) for d in dates]
    return int(np.argmin(diffs))


def assess_trend_clarity(df: pd.DataFrame) -> dict:
    """
    Noise filter to separate clean directional setups from chop:
      1. Price vs. 50-day SMA (trend side)
      2. 50-day SMA slope over ~20 trading days (trend persistence)
      3. Efficiency ratio over the last 60 bars: |net move| / path length
    """
    close = df["Close"].dropna()
    if len(close) < 60:
        return {
            "state": "Choppy",
            "label": "No Clear Direction (Need 60+ Bars)",
            "confidence": "Low",
            "efficiency": 0.0,
            "reasons": ["Not enough history for a reliable trend filter."],
        }

    sma50 = close.rolling(50).mean()
    last_close = float(close.iloc[-1])
    last_sma = float(sma50.iloc[-1])
    prev_sma = float(sma50.iloc[-21]) if len(sma50) >= 21 else last_sma

    sma_slope_pct = ((last_sma - prev_sma) / prev_sma * 100.0) if prev_sma else 0.0

    lookback = close.iloc[-60:]
    net_move = abs(float(lookback.iloc[-1]) - float(lookback.iloc[0]))
    path_len = float(lookback.diff().abs().sum()) or 1.0
    efficiency = net_move / path_len

    above_sma = last_close > last_sma * 1.01
    below_sma = last_close < last_sma * 0.99
    rising_sma = sma_slope_pct > 1.0
    falling_sma = sma_slope_pct < -1.0
    not_choppy = efficiency >= 0.25

    reasons = [
        "Price above 50-DMA" if above_sma else "Price below 50-DMA" if below_sma else "Price hugging 50-DMA",
        f"50-DMA slope: {sma_slope_pct:+.1f}% (20d)",
        f"Cleanliness: {efficiency:.2f}" + (" (clean)" if not_choppy else " (choppy/range)"),
    ]

    if above_sma and rising_sma and not_choppy:
        return {
            "state": "Bullish",
            "label": "Clear Bullish Setup",
            "confidence": "High",
            "efficiency": efficiency,
            "reasons": reasons,
        }
    if below_sma and falling_sma and not_choppy:
        return {
            "state": "Bearish",
            "label": "Clear Bearish Setup",
            "confidence": "High",
            "efficiency": efficiency,
            "reasons": reasons,
        }
    return {
        "state": "Choppy",
        "label": "No Clear Direction (Stand Aside)",
        "confidence": "Low",
        "efficiency": efficiency,
        "reasons": reasons,
    }


def auto_detect_abc(df: pd.DataFrame, preferred_state: str | None = None) -> dict:
    """
    Auto-suggest A-B-C pivot dates and impulse direction from real OHLC/Close data.
    Uses the Clarity Gate verdict when available; otherwise falls back to swing order.
    """
    highs = df["High"] if "High" in df.columns else df["Close"]
    lows = df["Low"] if "Low" in df.columns else df["Close"]

    idx_high = highs.idxmax()
    idx_low = lows.idxmin()

    if preferred_state == "Bullish":
        is_bull = True
    elif preferred_state == "Bearish":
        is_bull = False
    else:
        is_bull = idx_low < idx_high

    if is_bull:
        after_b = lows.loc[idx_high:]
        idx_c = after_b.idxmin() if len(after_b) > 1 else df.index[-1]
        return {
            "direction": "Bullish (A Low -> B High -> C Pullback)",
            "date_a": idx_low.date(),
            "date_b": idx_high.date(),
            "date_c": idx_c.date(),
        }

    after_b = highs.loc[idx_low:]
    idx_c = after_b.idxmax() if len(after_b) > 1 else df.index[-1]
    return {
        "direction": "Bearish (A High -> B Low -> C Bounce)",
        "date_a": idx_high.date(),
        "date_b": idx_low.date(),
        "date_c": idx_c.date(),
    }


def compute_abc_levels(
    price_a: float,
    price_b: float,
    price_c: float,
    direction: str,
) -> dict:
    """
    Compute A-B-C retracements and 0.618 / 1.000 extension targets from real prices.
    """
    leg_ab = abs(price_b - price_a)
    is_bull = direction.startswith("Bullish")

    if is_bull:
        ext_0618 = price_c + 0.618 * leg_ab
        ext_1000 = price_c + 1.000 * leg_ab
        retracements = {
            "0.382": price_b - 0.382 * leg_ab,
            "0.500": price_b - 0.500 * leg_ab,
            "0.618": price_b - 0.618 * leg_ab,
            "0.786 (Invalidation)": price_b - 0.786 * leg_ab,
        }
    else:
        ext_0618 = price_c - 0.618 * leg_ab
        ext_1000 = price_c - 1.000 * leg_ab
        retracements = {
            "0.382": price_b + 0.382 * leg_ab,
            "0.500": price_b + 0.500 * leg_ab,
            "0.618": price_b + 0.618 * leg_ab,
            "0.786 (Invalidation)": price_b + 0.786 * leg_ab,
        }

    return {
        "leg_ab": leg_ab,
        "ext_0618": ext_0618,
        "ext_1000": ext_1000,
        "retracements": retracements,
    }


def render_guided_workflow(
    ticker_entered: bool,
    df_ready: bool,
    clarity_state: str | None,
    candle_mode: str,
    direction: str,
    snap_mode: str,
    selected_retraces: list,
    price_a: float | None,
    price_b: float | None,
    price_c: float | None,
    invalidation_val: float | None,
) -> None:
    """Render a compact 6-step guided coach aligned with the Clarity Gate."""
    is_bull = direction.startswith("Bullish")
    structure_ok = False
    structure_note = "Load a ticker to verify auto-suggested A-B-C structure."

    if price_a is not None and price_b is not None and price_c is not None:
        if is_bull:
            structure_ok = (price_b > price_a) and (price_c >= price_a)
            structure_note = (
                "Clean bullish shape: B > A and C holds at or above A."
                if structure_ok
                else "Review pivots: bullish setups usually have B > A and C >= A (adjust dates if needed)."
            )
        else:
            structure_ok = (price_b < price_a) and (price_c <= price_a)
            structure_note = (
                "Clean bearish shape: B < A and C stays at or below A."
                if structure_ok
                else "Review pivots: bearish setups usually have B < A and C <= A (adjust dates if needed)."
            )

    gate_status = clarity_state if clarity_state else "Waiting"
    candle_tag = "HA (Visual)" if candle_mode.startswith("Heikin Ashi") else "Real OHLC"

    with st.expander("Guided Workflow (60-Second Routine)", expanded=True):
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.markdown(f"**1. Ticker**\n\n{'Loaded' if df_ready else 'Pending'}")
        c2.markdown(f"**2. Clarity Gate**\n\n{gate_status}")
        c3.markdown(f"**3. Candles**\n\n{candle_tag}")
        c4.markdown(f"**4. Auto Pivots**\n\n{'Set' if df_ready else 'Waiting'}")
        c5.markdown(f"**5. Snap / Levels**\n\n{snap_mode.split(' ')[0]} · {len(selected_retraces)}")
        c6.markdown("**6. Regime Gate**\n\nCheck `MP.py`")

        st.markdown(
            "- **Step 1–2 (Filter First):** Let the Clarity Gate decide if the chart is trending or choppy. "
            "If it says **No Clear Direction**, treat Fibonacci lines as background context—not a green light.\n"
            "- **Step 3–4 (Visual Pacing vs. Pivots):** Use **Heikin Ashi (Visual Only)** to smooth momentum "
            "while picking dates, but keep pivot price snapping on **Real Close** or **High / Low (Auto)** so "
            "targets stay grounded in actual market trades.\n"
            "- **Step 5–6 (Risk & Execution):** Confirm your **0.786 invalidation** level and verify your regime/cash-park "
            "rule in `MP.py` before pacing entries or trims."
        )

        if ticker_entered and df_ready and invalidation_val is not None:
            if clarity_state == "Choppy":
                st.info(
                    f"Chop filter active: showing reference levels only. If you still trade this setup, "
                    f"watch **0.786 invalidation** near **${invalidation_val:.2f}**."
                )
            elif structure_ok:
                st.success(f"{structure_note} Watch **0.786 invalidation** near **${invalidation_val:.2f}**.")
            else:
                st.warning(structure_note)


def build_chart(
    df_real: pd.DataFrame,
    df_display: pd.DataFrame,
    candle_mode: str,
    ticker: str,
    date_a: pd.Timestamp,
    price_a: float,
    date_b: pd.Timestamp,
    price_b: float,
    date_c: pd.Timestamp,
    price_c: float,
    levels: dict,
    selected_retraces: list,
    show_extensions: bool,
) -> go.Figure:
    fig = go.Figure()
    is_ha = candle_mode.startswith("Heikin Ashi")

    if {"Open", "High", "Low", "Close"}.issubset(df_display.columns):
        fig.add_trace(
            go.Candlestick(
                x=df_display.index,
                open=df_display["Open"],
                high=df_display["High"],
                low=df_display["Low"],
                close=df_display["Close"],
                name=f"{ticker} ({'HA Visual' if is_ha else 'Real OHLC'})",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df_real.index,
                y=df_real["Close"],
                mode="lines",
                name=f"{ticker} (Close)",
            )
        )

    # A -> B -> C pivot path anchored to real snapped prices
    fig.add_trace(
        go.Scatter(
            x=[date_a, date_b, date_c],
            y=[price_a, price_b, price_c],
            mode="lines+markers+text",
            text=["A", "B", "C"],
            textposition="top center",
            line=dict(color="#f59e0b", width=2.5, dash="dash"),
            marker=dict(size=10, color="#f59e0b"),
            name="A-B-C Pivots (Real Price)",
        )
    )

    def _add_level_line(
        y_val: float,
        text: str,
        color: str,
        dash: str,
        x_pos: float = 0.99,
        yshift: int = 0,
        width: float = 1.3,
    ) -> None:
        dash_map = {"solid": "solid", "dash": "dash", "dot": "dot"}
        fig.add_shape(
            type="line",
            xref="paper",
            x0=0.0,
            x1=1.0,
            yref="y",
            y0=y_val,
            y1=y_val,
            line=dict(color=color, width=width, dash=dash_map.get(dash, "solid")),
        )
        fig.add_annotation(
            xref="paper",
            x=x_pos,
            xanchor="right",
            yref="y",
            y=y_val,
            yshift=yshift,
            text=text,
            showarrow=False,
            bgcolor="rgba(255, 255, 255, 0.88)",
            bordercolor=color,
            borderwidth=1,
            font=dict(size=11, color="#111827"),
        )

    short_labels = {
        "0.382": "Ret 0.382",
        "0.500": "Ret 0.500",
        "0.618": "Ret 0.618",
        "0.786 (Invalidation)": "Ret 0.786 Inv",
    }

    ret_styles = {
        "0.382": ("#94a3b8", "dot", -10),
        "0.500": ("#64748b", "dot", 10),
        "0.618": ("#eab308", "dash", -10),
        "0.786 (Invalidation)": ("#ef4444", "dash", 10),
    }
    for key in selected_retraces:
        if key not in levels["retracements"]:
            continue
        val = levels["retracements"][key]
        color, dash, yshift = ret_styles.get(key, ("#94a3b8", "dot", 0))
        label = short_labels.get(key, f"Ret {key}")
        _add_level_line(
            y_val=val,
            text=f"{label}: ${val:.2f}",
            color=color,
            dash=dash,
            x_pos=0.99,
            yshift=yshift,
            width=1.3,
        )

    if show_extensions:
        ext_lines = [
            ("Ext 0.618", levels["ext_0618"], "#10b981", "dot", -10),
            ("Ext 1.000", levels["ext_1000"], "#3b82f6", "dash", 10),
        ]
        for label, val, color, dash, yshift in ext_lines:
            _add_level_line(
                y_val=val,
                text=f"{label}: ${val:.2f}",
                color=color,
                dash=dash,
                x_pos=0.82,
                yshift=yshift,
                width=1.5,
            )

    mode_suffix = "Heikin Ashi (Display Only)" if is_ha else "Real OHLC"
    fig.update_layout(
        title=f"{ticker} — Fibonacci A-B-C Tactical Chart [{mode_suffix}]",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        xaxis_rangeslider_visible=False,
        height=560,
        margin=dict(l=65, r=30, t=70, b=50),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Fibonacci A-B-C Pacing (fib.py)", layout="wide")
    st.title("Fibonacci A-B-C Tactical Chart (Standalone)")
    st.caption(
        "Filters out chop first, supports Heikin Ashi display-only candle smoothing, "
        "and anchors A-B-C pivots + 0.618 / 1.000 targets to real market prices."
    )

    if "session_tickers" not in st.session_state:
        st.session_state["session_tickers"] = []

    # Sidebar: Workflow mode toggle
    st.sidebar.header("Workflow Mode")
    workflow_mode = st.sidebar.radio(
        "Execution Style",
        options=["Guided (Step-by-Step)", "Quick Method"],
        index=0,
        help="Guided shows the Clarity Gate, 6-step coach, and structure checks; Quick Method hides coaching.",
    )
    is_guided = workflow_mode.startswith("Guided")

    # Sidebar: Ticker entry & horizon
    st.sidebar.markdown("---")
    st.sidebar.header("1. Ticker & Data")
    ticker_input = st.sidebar.text_input(
        "Ticker Symbol",
        value="",
        placeholder="e.g. SPY, QQQ, VUG, SCHD, IAU",
    ).strip().upper()

    if st.session_state["session_tickers"]:
        picked = st.sidebar.selectbox(
            "Typed this session (optional)",
            options=[""] + st.session_state["session_tickers"],
            index=0,
        )
        if not ticker_input and picked:
            ticker_input = picked

    period_label = st.sidebar.selectbox("Lookback Window", list(PERIOD_OPTIONS.keys()), index=1)
    period = PERIOD_OPTIONS[period_label]

    candle_mode = st.sidebar.radio(
        "Candle Display Mode",
        options=["Real OHLC", "Heikin Ashi (Visual Only)"],
        index=0,
        help="Heikin Ashi smooths candle noise for visual pacing only; pivot prices stay tied to real Close or High/Low.",
    )

    if not ticker_input:
        if is_guided:
            render_guided_workflow(
                ticker_entered=False,
                df_ready=False,
                clarity_state=None,
                candle_mode=candle_mode,
                direction="Bullish",
                snap_mode="High / Low (Auto)",
                selected_retraces=DEFAULT_RETRACE_SELECTION,
                price_a=None,
                price_b=None,
                price_c=None,
                invalidation_val=None,
            )
        st.info(
            "Step 1: Type a ticker symbol in the sidebar (for example, `SPY`, `QQQ`, `VUG`, or `IAU`) "
            "to run the Clarity Gate and auto-detect A-B-C pivots."
        )
        return

    with st.spinner(f"Fetching {period_label} history for {ticker_input}..."):
        try:
            df = fetch_history(ticker_input, period=period)
        except Exception as exc:
            st.error(f"Failed to fetch data for {ticker_input}: {exc}")
            return

    if df.empty or len(df) < 5:
        st.warning(f"No usable price history returned for '{ticker_input}'. Check the symbol and try again.")
        return

    if ticker_input not in st.session_state["session_tickers"]:
        st.session_state["session_tickers"].insert(0, ticker_input)
        st.session_state["session_tickers"] = st.session_state["session_tickers"][:10]

    ha_df = compute_heikin_ashi(df)
    is_ha_mode = candle_mode.startswith("Heikin Ashi") and not ha_df.empty
    df_display = ha_df if is_ha_mode else df

    # Step 2: Trend Clarity Gate (always computed on real market data)
    clarity = assess_trend_clarity(df)
    is_choppy = clarity["state"] == "Choppy"

    if is_guided:
        gate_msg = f"**Clarity Gate:** {clarity['label']} — " + " • ".join(clarity["reasons"])
        if clarity["state"] == "Bullish":
            st.success(gate_msg)
        elif clarity["state"] == "Bearish":
            st.error(gate_msg)
        else:
            st.warning(gate_msg)

        if is_ha_mode:
            st.caption(
                "Display mode: **Heikin Ashi (Visual Only)** — candles are smoothed for momentum pacing, "
                "while pivot prices and Fibonacci targets remain anchored to real market trades."
            )

    # Sidebar: Auto-suggested A-B-C pivots (anchored to real OHLC/Close)
    st.sidebar.markdown("---")
    st.sidebar.header("2–4. A-B-C Pivots")

    preferred_state = clarity["state"] if clarity["state"] in ("Bullish", "Bearish") else None
    auto_suggest = auto_detect_abc(df, preferred_state=preferred_state)
    dir_options = [
        "Bullish (A Low -> B High -> C Pullback)",
        "Bearish (A High -> B Low -> C Bounce)",
    ]
    default_dir_idx = 0 if auto_suggest["direction"].startswith("Bullish") else 1

    direction = st.sidebar.radio(
        "Impulse Direction (auto-suggested)",
        options=dir_options,
        index=default_dir_idx,
    )

    dates = list(df.index)
    min_d = dates[0].date()
    max_d = dates[-1].date()

    d_a = st.sidebar.date_input("A Date (auto-suggested)", value=auto_suggest["date_a"], min_value=min_d, max_value=max_d)
    d_b = st.sidebar.date_input("B Date (auto-suggested)", value=auto_suggest["date_b"], min_value=min_d, max_value=max_d)
    d_c = st.sidebar.date_input("C Date (auto-suggested)", value=auto_suggest["date_c"], min_value=min_d, max_value=max_d)

    ts_a = dates[_nearest_index(dates, d_a)]
    ts_b = dates[_nearest_index(dates, d_b)]
    ts_c = dates[_nearest_index(dates, d_c)]

    snap_mode = st.sidebar.selectbox(
        "Snap Pivot Prices To (Real Market)",
        options=["High / Low (Auto)", "Close", "Manual Override"],
        index=0,
        help="Always snaps to real traded prices (not Heikin Ashi averages) unless overridden manually.",
    )

    if snap_mode == "Close":
        default_p_a = float(df.loc[ts_a, "Close"])
        default_p_b = float(df.loc[ts_b, "Close"])
        default_p_c = float(df.loc[ts_c, "Close"])
    elif snap_mode == "High / Low (Auto)" and {"High", "Low"}.issubset(df.columns):
        is_bull = direction.startswith("Bullish")
        default_p_a = float(df.loc[ts_a, "Low" if is_bull else "High"])
        default_p_b = float(df.loc[ts_b, "High" if is_bull else "Low"])
        default_p_c = float(df.loc[ts_c, "Low" if is_bull else "High"])
    else:
        default_p_a = float(df.loc[ts_a, "Close"])
        default_p_b = float(df.loc[ts_b, "Close"])
        default_p_c = float(df.loc[ts_c, "Close"])

    override_prices = st.sidebar.checkbox("Override Pivot Prices Manually", value=(snap_mode == "Manual Override"))
    if override_prices:
        price_a = st.sidebar.number_input("Price A ($)", min_value=0.01, value=round(default_p_a, 2), step=0.25)
        price_b = st.sidebar.number_input("Price B ($)", min_value=0.01, value=round(default_p_b, 2), step=0.25)
        price_c = st.sidebar.number_input("Price C ($)", min_value=0.01, value=round(default_p_c, 2), step=0.25)
    else:
        price_a, price_b, price_c = default_p_a, default_p_b, default_p_c

    # Sidebar: Levels & noise gate override
    st.sidebar.markdown("---")
    st.sidebar.header("5. Levels Display")
    show_fib_when_choppy = st.sidebar.checkbox(
        "Show Fib levels even when choppy",
        value=False,
        help="By default, Fibonacci targets hide when the Clarity Gate flags a choppy/sideways market.",
    )
    show_extensions = st.sidebar.checkbox("Show Extension Targets (0.618 / 1.000)", value=True)
    selected_retraces = st.sidebar.multiselect(
        "Retracement Levels",
        options=list(RETRACE_RATIOS.keys()),
        default=DEFAULT_RETRACE_SELECTION,
    )

    levels = compute_abc_levels(price_a, price_b, price_c, direction)
    invalidation_val = levels["retracements"].get("0.786 (Invalidation)")

    if is_guided:
        render_guided_workflow(
            ticker_entered=True,
            df_ready=True,
            clarity_state=clarity["state"],
            candle_mode=candle_mode,
            direction=direction,
            snap_mode=snap_mode,
            selected_retraces=selected_retraces,
            price_a=price_a,
            price_b=price_b,
            price_c=price_c,
            invalidation_val=invalidation_val,
        )

    # Top KPI summary (real last close)
    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else last_close
    pct_change = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{ticker_input} Real Close", f"${last_close:.2f}", f"{pct_change:+.2f}%")
    m2.metric("Clarity Gate", clarity["state"], f"Eff {clarity['efficiency']:.2f}")
    m3.metric("Pivot A / B / C (Real)", f"${price_a:.2f} / ${price_b:.2f} / ${price_c:.2f}")
    m4.metric(
        "Invalidation (0.786 Ret)",
        f"${invalidation_val:.2f}" if invalidation_val is not None else "N/A",
    )

    # Gate Fib overlays during chop unless explicitly enabled
    active_retraces = [] if (is_choppy and not show_fib_when_choppy) else selected_retraces
    active_extensions = False if (is_choppy and not show_fib_when_choppy) else show_extensions

    fig = build_chart(
        df_real=df,
        df_display=df_display,
        candle_mode=candle_mode,
        ticker=ticker_input,
        date_a=ts_a,
        price_a=price_a,
        date_b=ts_b,
        price_b=price_b,
        date_c=ts_c,
        price_c=price_c,
        levels=levels,
        selected_retraces=active_retraces,
        show_extensions=active_extensions,
    )
    st.plotly_chart(fig, use_container_width=True)

    if is_choppy and not show_fib_when_choppy:
        st.caption(
            "Fibonacci targets are hidden while the Clarity Gate reads **Choppy / Stand Aside**. "
            "Toggle **Show Fib levels even when choppy** in the sidebar to inspect reference levels."
        )

    # Profit-taking & retracement tables
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Profit / Extension Targets")
        ext_rows = [
            {
                "Tier": "Tier 1 (0.618)",
                "Level ($)": round(levels["ext_0618"], 2),
                "vs Real Close (%)": round((levels["ext_0618"] / last_close - 1) * 100, 2),
            },
            {
                "Tier": "Tier 2 (1.000)",
                "Level ($)": round(levels["ext_1000"], 2),
                "vs Real Close (%)": round((levels["ext_1000"] / last_close - 1) * 100, 2),
            },
        ]
        st.dataframe(pd.DataFrame(ext_rows), hide_index=True, use_container_width=True)

    with col_right:
        st.subheader("Selected Retracement & Risk Levels")
        if selected_retraces:
            ret_rows = [
                {
                    "Level": key,
                    "Price ($)": round(levels["retracements"][key], 2),
                    "vs Real Close (%)": round((levels["retracements"][key] / last_close - 1) * 100, 2),
                }
                for key in selected_retraces
                if key in levels["retracements"]
            ]
            st.dataframe(pd.DataFrame(ret_rows), hide_index=True, use_container_width=True)
        else:
            st.caption("No retracement levels selected. Choose one or more in the sidebar to display them.")


if __name__ == "__main__":
    main()
