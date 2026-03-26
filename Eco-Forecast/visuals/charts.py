# visuals/charts.py
# Tất cả hàm vẽ biểu đồ — Plotly (interactive, dark theme).
# Chuyển đổi từ Matplotlib/Seaborn trong NEW2.ipynb sang Plotly để tích hợp Streamlit.
# Mỗi hàm nhận df và trả về fig (plotly.graph_objects.Figure).

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

DATA_PATH = os.path.join("data", "nsw_air_quality_2021_2025_full_True.csv")
TARGET_COL = "pm25_33"
TIME_COL   = "ts"

_DARK = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=40, r=20, t=50, b=40),
    font=dict(color="#cccccc"),
)


def load_df(usecols=None, sample_n=20000):
    """Load CSV, optionally subset columns and sample rows."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")
    # Only parse TIME_COL as date if it's actually being loaded
    _parse = [TIME_COL] if (usecols is None or TIME_COL in usecols) else []
    df = pd.read_csv(DATA_PATH, parse_dates=_parse, usecols=usecols)
    if sample_n and len(df) > sample_n:
        return df.sample(sample_n, random_state=42).sort_index()
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 1. TIME SERIES  (notebook cell 15)
# ──────────────────────────────────────────────────────────────────────────────
def show_pm25_timeseries(st_container=None, n_days=90):
    """PM2.5 time series for last n_days with 24h rolling average."""
    try:
        df = load_df(usecols=[TIME_COL, TARGET_COL], sample_n=None)
    except FileNotFoundError:
        st.warning("Dataset not found.")
        return

    df = df.sort_values(TIME_COL).iloc[-24 * n_days:].copy()
    df["rolling_24h"] = df[TARGET_COL].rolling(24).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[TIME_COL], y=df[TARGET_COL],
        mode="lines", name="Hourly",
        line=dict(color="#4C72B0", width=1),
        opacity=0.35,
    ))
    fig.add_trace(go.Scatter(
        x=df[TIME_COL], y=df["rolling_24h"],
        mode="lines", name="24h Moving Avg",
        line=dict(color="#DD8452", width=2.5),
    ))
    fig.update_layout(
        title=f"{TARGET_COL} — Last {n_days} Days",
        xaxis_title="Time", yaxis_title="PM2.5 (µg/m³)",
        legend=dict(orientation="h", y=1.08),
        **_DARK,
    )
    target = st_container or st
    target.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# 2. HISTOGRAM + KDE  (notebook cell 16)
# ──────────────────────────────────────────────────────────────────────────────
def show_pm25_hist(st_container=None, sample_n=20000):
    """PM2.5 distribution histogram with KDE and mean/median lines."""
    try:
        df = load_df(usecols=[TARGET_COL], sample_n=sample_n)
    except FileNotFoundError:
        st.warning("Dataset not found.")
        return

    values = df[TARGET_COL].dropna().values
    p99 = np.percentile(values, 99)
    values_plot = values[values <= p99]

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=values_plot, nbinsx=35,
        histnorm="probability density",
        name="Distribution",
        marker_color="#4C72B0", opacity=0.6,
    ))

    # KDE via plotly (approximate with fine histogram)
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(values_plot)
    x_range = np.linspace(0, p99, 300)
    fig.add_trace(go.Scatter(
        x=x_range, y=kde(x_range),
        mode="lines", name="KDE",
        line=dict(color="#DD8452", width=2),
    ))

    mean_v   = np.mean(values_plot)
    median_v = np.median(values_plot)
    fig.add_vline(x=mean_v,   line_dash="dash",  line_color="#e74c3c",
                  annotation_text=f"Mean {mean_v:.1f}")
    fig.add_vline(x=median_v, line_dash="dot",   line_color="#2ecc71",
                  annotation_text=f"Median {median_v:.1f}")

    fig.update_layout(
        title=f"Distribution of {TARGET_COL}",
        xaxis_title="PM2.5 (µg/m³)", yaxis_title="Density",
        **_DARK,
    )
    target = st_container or st
    import time as _t
    target.plotly_chart(fig, use_container_width=True,
                        key=f"pm25_hist_{int(_t.time() * 1_000_000)}")


# ──────────────────────────────────────────────────────────────────────────────
# 3. MONTHLY BOX PLOT  (notebook cell 17)
# ──────────────────────────────────────────────────────────────────────────────
def show_monthly_boxplot(st_container=None):
    """Monthly PM2.5 distribution as box plots."""
    try:
        df = load_df(usecols=[TIME_COL, TARGET_COL], sample_n=None)
    except FileNotFoundError:
        st.warning("Dataset not found.")
        return

    df = df.sort_values(TIME_COL)
    df["month"] = df[TIME_COL].dt.month
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    df["month_name"] = df["month"].apply(lambda m: month_names[m-1])

    fig = px.box(
        df, x="month_name", y=TARGET_COL,
        category_orders={"month_name": month_names},
        points=False,
        title=f"Monthly Variation of {TARGET_COL}",
        labels={"month_name": "Month", TARGET_COL: "PM2.5 (µg/m³)"},
        color_discrete_sequence=["#4C72B0"],
    )
    fig.update_layout(**_DARK)
    target = st_container or st
    target.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# 4. HEATMAP Hour x Day-of-Week  (notebook cell 18)
# ──────────────────────────────────────────────────────────────────────────────
def show_hourly_heatmap(st_container=None):
    """Standardized mean PM2.5 heatmap: Hour of Day × Day of Week."""
    try:
        df = load_df(usecols=[TIME_COL, TARGET_COL], sample_n=None)
    except FileNotFoundError:
        st.warning("Dataset not found.")
        return

    df["hour"] = df[TIME_COL].dt.hour
    df["dow"]  = df[TIME_COL].dt.dayofweek

    pivot = df.pivot_table(index="hour", columns="dow",
                           values=TARGET_COL, aggfunc="mean")
    mean_v = np.nanmean(pivot.values)
    std_v  = np.nanstd(pivot.values)
    norm   = (pivot.values - mean_v) / std_v

    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig = go.Figure(go.Heatmap(
        z=norm,
        x=days,
        y=list(range(24)),
        colorscale="RdBu_r",
        zmin=-2, zmax=2,
        colorbar=dict(title="z-score"),
    ))
    # Cell aspect: container ~800px wide, 7 cols → ~94px/col
    # 24 rows × 22px row height ≈ 528px + title/axis margins → 580px total
    fig.update_layout(
        title=f"Standardized Mean {TARGET_COL} (Hour × Day of Week)",
        xaxis_title="Day of Week",
        yaxis_title="Hour of Day",
        height=580,
        margin=dict(l=50, r=80, t=50, b=50),
        yaxis=dict(
            autorange="reversed",   # hour 0 at top, 23 at bottom
            dtick=2,                # label every 2 hours to reduce clutter
        ),
        **{k: v for k, v in _DARK.items() if k != "margin"},
    )
    target = st_container or st
    target.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# 5. SCATTER PM2.5 vs PM10  (notebook cell 19)
# ──────────────────────────────────────────────────────────────────────────────
def show_pm25_vs_pm10(st_container=None):
    """Scatter plot PM2.5 vs PM10 with regression line."""
    try:
        df = load_df(usecols=["pm25_33", "pm10_33"], sample_n=8000)
    except FileNotFoundError:
        st.warning("Dataset not found.")
        return

    df = df.dropna()
    x = df["pm10_33"].values
    y = df["pm25_33"].values

    p99_x = np.percentile(x, 99)
    p99_y = np.percentile(y, 99)
    mask  = (x <= p99_x) & (y <= p99_y)

    coef  = np.polyfit(x[mask], y[mask], 1)
    x_line = np.linspace(0, p99_x, 200)
    r = np.corrcoef(x, y)[0, 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(size=4, color="#4C72B0", opacity=0.2),
        name="Data",
    ))
    fig.add_trace(go.Scatter(
        x=x_line, y=np.polyval(coef, x_line),
        mode="lines", name=f"Regression (r={r:.3f})",
        line=dict(color="#e74c3c", width=2),
    ))
    fig.update_layout(
        title="PM2.5 vs PM10 (Station 33)",
        xaxis=dict(title="PM10 (µg/m³)", range=[0, p99_x]),
        yaxis=dict(title="PM2.5 (µg/m³)", range=[0, p99_y]),
        **_DARK,
    )
    target = st_container or st
    target.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# 6. ACF / PACF  (notebook cell 13)
# ──────────────────────────────────────────────────────────────────────────────
def show_acf_pacf(st_container=None, max_lag=40):
    """ACF and PACF of PM2.5 with 95% confidence bands."""
    try:
        df = load_df(usecols=[TIME_COL, TARGET_COL], sample_n=None)
    except FileNotFoundError:
        st.warning("Dataset not found.")
        return

    from statsmodels.tsa.stattools import acf, pacf

    series   = df[TARGET_COL].dropna().values
    conf     = 1.96 / np.sqrt(len(series))
    lags     = np.arange(max_lag + 1)
    acf_vals = acf(series,  nlags=max_lag)
    pacf_vals = pacf(series, nlags=max_lag, method="ywm")

    def _stem_fig(vals, title):
        colors = ["#e74c3c" if abs(v) > conf else "#4C72B0" for v in vals]
        fig = go.Figure()
        # confidence band
        fig.add_hrect(y0=-conf, y1=conf, fillcolor="rgba(255,255,255,0.05)",
                      line_width=0, annotation_text="95% CI")
        # stem lines
        for lag, val, col in zip(lags, vals, colors):
            fig.add_shape(type="line",
                          x0=lag, x1=lag, y0=0, y1=val,
                          line=dict(color=col, width=2))
        # markers
        fig.add_trace(go.Scatter(
            x=lags, y=vals, mode="markers",
            marker=dict(color=colors, size=7),
            name=title,
        ))
        fig.add_hline(y=0, line_color="white", line_width=1)
        fig.update_layout(
            title=title, xaxis_title="Lag (hours)",
            yaxis_title="Correlation", **_DARK,
        )
        return fig

    target = st_container or st
    target.plotly_chart(_stem_fig(acf_vals,  f"ACF — {TARGET_COL}"),
                        use_container_width=True)
    target.plotly_chart(_stem_fig(pacf_vals, f"PACF — {TARGET_COL}"),
                        use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# 7. MODEL BAR CHART  (dùng cho chatbot + overview)
# ──────────────────────────────────────────────────────────────────────────────
def show_model_chart(st_container=None, chart_key: str = None):
    """Model comparison bar chart (MAE at H1/H24, from paper Table 3).
    
    chart_key: pass a unique string (e.g. message index) to avoid
    StreamlitDuplicateElementId when rendered multiple times in chat history.
    """
    import time as _time
    data = {
        "Model":   ["LSTM",  "XGBoost", "DLinear", "PatchTST", "Linear"],
        "MAE H1":  [1.725,   1.819,     2.049,     2.316,      2.099],
        "MAE H24": [3.157,   3.284,     3.665,     3.119,      3.656],
    }
    df = pd.DataFrame(data)
    fig = px.bar(
        df, x="Model", y=["MAE H1", "MAE H24"],
        barmode="group",
        title="Model Performance Comparison — MAE (from paper Table 3)",
        labels={"value": "MAE (µg/m³)", "variable": "Horizon"},
        color_discrete_sequence=["#5865f2", "#fee75c"],
    )
    fig.update_layout(**_DARK)
    target = st_container or st
    _key = chart_key or f"model_chart_{int(_time.time() * 1_000_000)}"
    target.plotly_chart(fig, use_container_width=True, key=_key)


# ──────────────────────────────────────────────────────────────────────────────
# 8. DATASET COLUMNS TABLE  (dùng cho chatbot)
# ──────────────────────────────────────────────────────────────────────────────
def dataset_columns_table(st_container=None):
    """Summary table of feature groups."""
    data = {
        "Feature Group": [
            "Timestamp","PM2.5","PM10","NO2","Ozone",
            "Temperature","Humidity","Rainfall","Wind Speed",
            "Wind Direction","Hour Encoding","Day of Week Encoding","Day of Year Encoding",
        ],
        "Example Columns": [
            "ts","pm25_33, pm25_39, pm25_206","pm10_33, pm10_39, pm10_206",
            "no2_33, no2_39, no2_206","ozone_33, ozone_39, ozone_206",
            "temp_33, temp_39, temp_206","humid_33, humid_39, humid_206",
            "rain_33, rain_39, rain_206","wsp_33, wsp_39, wsp_206",
            "wdr_33_sin, wdr_33_cos ...","hour_sin, hour_cos",
            "dow_sin, dow_cos","doy_sin, doy_cos",
        ],
        "Meaning": [
            "Timestamp of the observation",
            "Fine particulate matter (main target)",
            "Particulate matter <10 µm",
            "Nitrogen dioxide",
            "Ground-level ozone",
            "Air temperature",
            "Relative humidity",
            "Rainfall amount",
            "Wind speed",
            "Wind direction encoded as sin/cos",
            "Hour-of-day cyclical encoding",
            "Day-of-week cyclical encoding",
            "Day-of-year cyclical encoding",
        ],
    }
    target = st_container or st
    target.dataframe(pd.DataFrame(data), use_container_width=True)
