"""
fib.py — Standalone Fibonacci A-B-C Tactical Pacing & Profit-Taking App
-----------------------------------------------------------------------
Self-contained Streamlit app for charting a user-entered ticker, setting
A-B-C pivots, and reviewing 0.618 / 1.000 extension targets alongside
user-selectable retracement and invalidation levels.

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
    Compute A-B-C retracements and 0.618 / 1.000 extension targets.

    - Bullish impulse (A -> B up, C pullback):
        Extension targets project upward from C using |B - A|.
        Retracements measure pullbacks inside the A -> B leg.
    - Bearish impulse (A -> B down, C bounce):
        Extension targets project downward from C using |A - B|.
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
    direction: str,
    snap_mode: str,
    selected_retraces: list,
    price_a: float | None,
    price_b: float | None,
    price_c: float | None,
    invalidation_val: float | None,
) -> None:
    """Render a compact 6-step guided coach and sanity checks."""
    is_bull = direction.startswith("Bullish")
    structure_ok = False
    structure_note = "Load a ticker to verify A-B-C structure."

    if price_a is not None and price_b is not None and price_c is not None:
        if is_bull:
            structure_ok = (price_b > price_a) and (price_c >= price_a)
            structure_note = (
                "Looks clean: B > A and C holds above A."
                if structure_ok
                else "Check pivots: bullish setups usually have B > A and C >= A (otherwise re-anchor)."
            )
        else:
            structure_ok = (price_b < price_a) and (price_c <= price_a)
            structure_note = (
                "Looks clean: B < A and C stays below A."
                if structure_ok
                else "Check pivots: bearish setups usually have B < A and C <= A (otherwise re-anchor)."
            )

    with st.expander("Guided Workflow (60-Second Routine)", expanded=True):
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.markdown(f"**1. Ticker**\n\n{'Done' if df_ready else 'Pending'}")
        c2.markdown(f"**2. Direction**\n\n{'Bullish' if is_bull else 'Bearish'}")
        c3.markdown(f"**3. A-B-C Dates**\n\n{'Set' if df_ready else 'Waiting'}")
        c4.markdown(f"**4. Snap Mode**\n\n{snap_mode.split(' ')[0]}")
        c5.markdown(f"**5. Retraces**\n\n{len(selected_retraces)} selected")
        c6.markdown(f"**6. Check Gate**\n\nConfirm `app.py` regime")

        st.markdown(
            "- **A (Impulse Start):** Prior swing low (bullish) or high (bearish) after a base/flush.\n"
            "- **B (Impulse End):** Peak/trough of the first thrust before momentum stalls.\n"
            "- **C (Anchor/Pullback):** Where the counter-move settles; use **High/Low (Auto)** consistently unless wicks are noisy.\n"
            "- **Discipline Rule:** Confirm your regime/cash-park gate in `app.py` before pacing entries or trims."
        )

        if ticker_entered and df_ready and invalidation_val is not None:
            if structure_ok:
                st.success(f"{structure_note} Watch **0.786 invalidation** near **${invalidation_val:.2f}**.")
            else:
                st.warning(structure_note)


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
    selected_retraces: list,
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

    # Right-side retracements (staggered slightly if close)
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

    # Extensions on the right, slightly further left so they don't cover retracements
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

    fig.update_layout(
        title=f"{ticker} — Fibonacci A-B-C Tactical Chart",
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
        "Enter any ticker to chart, set A-B-C pivots, and review 0.618 / 1.000 profit targets. "
        "Decoupled from MP config.json and trend modules."
    )

    if "session_tickers" not in st.session_state:
        st.session_state["session_tickers"] = []

    # Sidebar: Workflow mode toggle
    st.sidebar.header("Workflow Mode")
    workflow_mode = st.sidebar.radio(
        "Execution Style",
        options=["Guided (Step-by-Step)", "Quick Method"],
        index=0,
        help="Guided shows the 6-step coach and structure checks; Quick Method hides coaching for fast chart checks.",
    )
    is_guided = workflow_mode.startswith("Guided")

    # Sidebar: ticker entry & chart horizon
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

    if not ticker_input:
        if is_guided:
            render_guided_workflow(
                ticker_entered=False,
                df_ready=False,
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
            "to load price data and set your A-B-C pivots."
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

    # Sidebar: A-B-C pivot selection
    st.sidebar.markdown("---")
    st.sidebar.header("2–4. A-B-C Pivots")
    direction = st.sidebar.radio(
        "Impulse Direction",
        options=[
            "Bullish (A Low -> B High -> C Pullback)",
            "Bearish (A High -> B Low -> C Bounce)",
        ],
        index=0,
    )

    dates = list(df.index)
    min_d = dates[0].date()
    max_d = dates[-1].date()

    default_a_idx = max(0, len(dates) // 3)
    default_b_idx = max(1, (2 * len(dates)) // 3)
    default_c_idx = len(dates) - 1

    d_a = st.sidebar.date_input("A Date", value=dates[default_a_idx].date(), min_value=min_d, max_value=max_d)
    d_b = st.sidebar.date_input("B Date", value=dates[default_b_idx].date(), min_value=min_d, max_value=max_d)
    d_c = st.sidebar.date_input("C Date", value=dates[default_c_idx].date(), min_value=min_d, max_value=max_d)

    ts_a = dates[_nearest_index(dates, d_a)]
    ts_b = dates[_nearest_index(dates, d_b)]
    ts_c = dates[_nearest_index(dates, d_c)]

    snap_mode = st.sidebar.selectbox(
        "Snap Pivot Prices To",
        options=["Close", "High / Low (Auto)", "Manual Override"],
        index=1,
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

    # Sidebar: Levels selection
    st.sidebar.markdown("---")
    st.sidebar.header("5. Levels Display")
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
            direction=direction,
            snap_mode=snap_mode,
            selected_retraces=selected_retraces,
            price_a=price_a,
            price_b=price_b,
            price_c=price_c,
            invalidation_val=invalidation_val,
        )

    # Top KPI summary
    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else last_close
    pct_change = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{ticker_input} Last Close", f"${last_close:.2f}", f"{pct_change:+.2f}%")
    m2.metric("Pivot A / B / C", f"${price_a:.2f} / ${price_b:.2f} / ${price_c:.2f}")
    m3.metric("A-B Leg Size", f"${levels['leg_ab']:.2f}")
    m4.metric(
        "Invalidation (0.786 Ret)",
        f"${invalidation_val:.2f}" if invalidation_val is not None else "N/A",
    )

    # Chart
    fig = build_chart(
        df=df,
        ticker=ticker_input,
        date_a=ts_a,
        price_a=price_a,
        date_b=ts_b,
        price_b=price_b,
        date_c=ts_c,
        price_c=price_c,
        levels=levels,
        selected_retraces=selected_retraces,
        show_extensions=show_extensions,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Profit-taking & retracement tables
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Profit / Extension Targets")
        ext_rows = [
            {
                "Tier": "Tier 1 (0.618)",
                "Level ($)": round(levels["ext_0618"], 2),
                "vs Last (%)": round((levels["ext_0618"] / last_close - 1) * 100, 2),
            },
            {
                "Tier": "Tier 2 (1.000)",
                "Level ($)": round(levels["ext_1000"], 2),
                "vs Last (%)": round((levels["ext_1000"] / last_close - 1) * 100, 2),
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
                    "vs Last (%)": round((levels["retracements"][key] / last_close - 1) * 100, 2),
                }
                for key in selected_retraces
                if key in levels["retracements"]
            ]
            st.dataframe(pd.DataFrame(ret_rows), hide_index=True, use_container_width=True)
        else:
            st.caption("No retracement levels selected. Choose one or more in the sidebar to display them.")


if __name__ == "__main__":
    main()
