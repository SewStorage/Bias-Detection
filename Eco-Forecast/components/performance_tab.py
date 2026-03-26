# components/performance_tab.py
# Tab Performance Dashboard — redesigned layout:
#   Row 0 : Controls (station / horizon / model)
#   Row 1 : 3 sub-tabs  →  Forecasting Chart | Performance Analysis | Historical Explorer
#           Forecasting Chart: forecast plot (left) + Environmental Context card (right)
#           Performance Analysis: hero cards + horizon charts + residual/spike analysis
#           Historical Explorer: date-range viewer for any model overlay

import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
try:
    import folium
    from streamlit_folium import st_folium
    _FOLIUM_OK = True
except ImportError:
    _FOLIUM_OK = False

from inference.model_inference import load_models, predict_pm25, plot_cumulative_mae_advantage

# ── Paper data (Table 3 + Section 5.2 + 5.4) ─────────────────────────────────
_HORIZONS  = [1, 3, 6, 12, 24]
_MODELS    = ["LSTM", "XGBoost", "DLinear", "PatchTST", "Linear"]
_MODEL_COLORS = {
    "LSTM":     "#5865f2",
    "XGBoost":  "#fee75c",
    "DLinear":  "#43b581",
    "PatchTST": "#eb459e",
    "Linear":   "#06b6d4",
}

# MAE[model][horizon_index]
_MAE = {
    "Linear":   [2.099, 2.836, 3.205, 3.538, 3.656],
    "DLinear":  [2.049, 2.865, 3.242, 3.550, 3.665],
    "LSTM":     [1.725, 2.326, 2.812, 2.902, 3.157],
    "PatchTST": [2.316, 2.619, 2.915, 3.005, 3.119],
    "XGBoost":  [1.819, 2.571, 2.847, 3.161, 3.284],
}
_RMSE = {
    "Linear":   [2.781, 3.906, 4.387, 4.906, 5.091],
    "DLinear":  [2.728, 3.930, 4.418, 4.921, 5.088],
    "LSTM":     [2.385, 3.387, 3.996, 4.249, 4.619],
    "PatchTST": [3.311, 3.699, 4.137, 4.410, 4.558],
    "XGBoost":  [2.750, 4.063, 4.160, 4.584, 4.644],
}
_R2 = {
    "Linear":   [ 0.638,  0.285,  0.099, -0.127, -0.213],
    "DLinear":  [ 0.651,  0.277,  0.086, -0.134, -0.211],
    "LSTM":     [ 0.733,  0.463,  0.253,  0.155,  0.002],
    "PatchTST": [ 0.486,  0.359,  0.199,  0.089,  0.028],
    "XGBoost":  [ 0.646,  0.227,  0.190,  0.016, -0.009],
}
# Residual µ / σ at H1 and H24 (paper Section 5.2)
_RESIDUALS = {
    "LSTM":     {"H1": (-0.29, 2.37), "H24": (1.39, 4.40)},
    "XGBoost":  {"H1": (-0.17, 2.74), "H24": (-0.04, 4.64)},
    "PatchTST": {"H1": (0.67,  3.24), "H24": (0.59,  4.52)},
    "DLinear":  {"H1": (0.29,  2.71), "H24": (None,  5.00)},
    "Linear":   {"H1": (0.42,  2.75), "H24": (None,  5.00)},
}
# Spike MAE at H1 (paper Section 5.4)
_SPIKE_MAE = {"LSTM": 3.23, "XGBoost": 3.26, "Linear": 3.55,
              "DLinear": 3.58, "PatchTST": 5.94}

# WHO PM2.5 guidelines
_WHO_ANNUAL = 5.0
_WHO_DAILY  = 15.0

# ── CSS injected once ─────────────────────────────────────────────────────────
_CSS = """
<style>
/* ── Hero metric cards ── */
.perf-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
    transition: border-color .2s, background .2s;
}
.perf-card:hover {
    border-color: rgba(255,123,0,0.35);
    background: rgba(255,123,0,0.04);
}
.perf-card-accent {
    position: absolute; top:0; left:0; right:0; height:3px;
    border-radius: 14px 14px 0 0;
}
.perf-card-label {
    font-size: .72rem; font-weight: 600; letter-spacing:.08em;
    text-transform: uppercase; color: #666; margin-bottom: 6px;
}
.perf-card-value {
    font-size: 1.85rem; font-weight: 800; color: #fff; line-height:1;
    margin-bottom: 4px;
}
.perf-card-sub {
    font-size: .78rem; color: #888;
}
.perf-card-badge {
    display:inline-block; background:rgba(255,123,0,.12);
    border:1px solid rgba(255,123,0,.3); border-radius:99px;
    padding:1px 9px; font-size:.68rem; font-weight:700; color:#ff7b00;
    margin-top:4px;
}

/* ── Environmental context panel ── */
.env-panel {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 18px;
    height: 100%;
}
.env-panel-title {
    font-size:.72rem; font-weight:700; letter-spacing:.1em;
    text-transform:uppercase; color:#ff7b00; margin-bottom:14px;
}
.env-metric-grid {
    display:grid; grid-template-columns:1fr 1fr; gap:10px;
    margin-bottom:14px;
}
.env-metric-item {
    background:rgba(255,255,255,0.03); border-radius:10px;
    padding:10px 12px;
}
.env-metric-icon { font-size:1.1rem; margin-bottom:3px; }
.env-metric-val  { font-size:1.1rem; font-weight:700; color:#fff; }
.env-metric-name { font-size:.68rem; color:#666; margin-top:1px; }

/* ── DM test card ── */
.dm-card {
    background:rgba(255,255,255,0.02); border-radius:12px;
    padding:16px; border:1px solid rgba(255,255,255,0.06);
    margin-bottom:10px;
}
.dm-card-title { font-size:.75rem; font-weight:700; color:#a3a3a3; margin-bottom:8px; }
.dm-sig   { color:#4ade80; font-weight:700; }
.dm-nosig { color:#f59e0b; font-weight:700; }
.dm-stat  { font-size:.82rem; color:#ccc; line-height:1.7; }
</style>
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _unique_key(prefix: str) -> str:
    return f"{prefix}_{int(time.time() * 1_000_000)}"


def _env_stats(df: pd.DataFrame, window_rows: int = 168) -> dict:
    """Compute mean of last window_rows rows for meteorological columns.
    Uses only station-33 columns since that is the only forecast target.
    """
    window = df.tail(window_rows)
    def _mean(col):
        if col in window.columns:
            v = window[col].dropna()
            if len(v):
                return float(v.mean())
        return None

    return {
        "temp":  _mean("temp_33"),
        "humid": _mean("humid_33"),
        "wind":  _mean("wsp_33"),
        "rain":  _mean("rain_33"),
        "pm10":  _mean("pm10_33"),
        "no2":   _mean("no2_33"),
        "o3":    _mean("ozone_33"),
    }


def _fmt(v, decimals=1, unit=""):
    if v is None:
        return "N/A"
    return f"{v:.{decimals}f}{unit}"


# ── Sub-sections ──────────────────────────────────────────────────────────────

def _color_for(val, thresholds, colors):
    """Return color based on value vs thresholds list (ascending)."""
    for t, c in zip(thresholds, colors):
        if val is None or val <= t:
            return c
    return colors[-1]


def _render_env_panel(df: pd.DataFrame, window_df: pd.DataFrame = None):
    """Render Environmental Context mini-dashboard.
    window_df: if provided, compute stats from this slice (e.g. selected date range).
    Otherwise uses last 168 rows of df.
    """
    stats = _env_stats(window_df if window_df is not None else df)

    # Color coding per metric
    temp_c  = _color_for(stats["temp"],  [15, 25, 35],  ["#60a5fa","#4ade80","#fbbf24","#ef4444"])
    humid_c = _color_for(stats["humid"], [30, 60, 80],  ["#f59e0b","#4ade80","#60a5fa","#a78bfa"])
    wind_c  = _color_for(stats["wind"],  [2,  5,  10],  ["#a3a3a3","#4ade80","#fbbf24","#ef4444"])
    rain_c  = _color_for(stats["rain"],  [0,  5,  20],  ["#4ade80","#60a5fa","#a78bfa","#ef4444"])
    pm10_c  = _color_for(stats["pm10"],  [25, 50, 90],  ["#4ade80","#fbbf24","#f97316","#ef4444"])
    no2_c   = _color_for(stats["no2"],   [0.1,0.4,1.0], ["#4ade80","#fbbf24","#f97316","#ef4444"])

    def _card(icon, val_str, name, color):
        return (
            f'<div class="env-metric-item" style="border-left:3px solid {color};">'
            f'<div class="env-metric-icon">{icon}</div>'
            f'<div class="env-metric-val" style="color:{color};">{val_str}</div>'
            f'<div class="env-metric-name">{name}</div>'
            f'</div>'
        )

    grid = (
        _card("🌡️", _fmt(stats["temp"],  1, "°C"),  "Temperature",  temp_c)  +
        _card("💧",  _fmt(stats["humid"], 1, "%"),   "Humidity",     humid_c) +
        _card("💨",  _fmt(stats["wind"],  2, " m/s"),"Wind Speed",   wind_c)  +
        _card("🌧️", _fmt(stats["rain"],  1, " mm"), "Rainfall",     rain_c)  +
        _card("🟤",  _fmt(stats["pm10"],  1, " µg"), "PM10",         pm10_c)  +
        _card("🔵",  _fmt(stats["no2"],   3, " µg"), "NO₂",          no2_c)
    )

    label = "last 168h window" if window_df is None else f"{len(window_df)} rows selected"
    st.markdown(f"""
    <div class="env-panel">
        <div class="env-panel-title">🌿 Environmental Context</div>
        <div class="env-metric-grid">{grid}</div>
        <div style="font-size:.65rem;color:#444;line-height:1.6;margin-top:8px;">
            Avg of <b style="color:#666">{label}</b> · St.33 only<br>
            Wind ↑ → PM2.5 ↓ &nbsp;|&nbsp; O₃ ↑ → PM2.5 ↓
        </div>
    </div>
    """, unsafe_allow_html=True)


def _render_forecast_tab(df: pd.DataFrame, station: int, horizon: int,
                          selected_models: list, all_models: dict):
    col_name = f"pm25_{station}"
    if col_name not in df.columns:
        st.error(f"Cột '{col_name}' không tồn tại trong dataset.")
        return

    # ── Date window selector ──────────────────────────────────────────────────
    ts_min = df["ts"].min().date()
    ts_max = df["ts"].max().date()
    win_col1, win_col2 = st.columns([1, 1])
    with win_col1:
        fc_start = st.date_input(
            "View from", value=ts_max - pd.Timedelta(days=8),
            min_value=ts_min, max_value=ts_max, key="fc_start",
        )
    with win_col2:
        fc_end = st.date_input(
            "View to", value=ts_max,
            min_value=ts_min, max_value=ts_max, key="fc_end",
        )

    # Filter df to selected window
    fc_mask  = (df["ts"].dt.date >= fc_start) & (df["ts"].dt.date <= fc_end)
    df_window = df.loc[fc_mask].copy()
    if df_window.empty:
        st.warning("No data in selected range.")
        return

    chart_col, env_col = st.columns([3, 1], gap="medium")

    with chart_col:
        df_plot = df_window.copy()

        h_idx = _HORIZONS.index(horizon)

        fig = go.Figure()

        # WHO threshold bands
        fig.add_hrect(y0=0, y1=_WHO_ANNUAL,
                      fillcolor="rgba(74,222,128,0.06)", line_width=0,
                      annotation_text="WHO Annual 5 µg/m³",
                      annotation_position="top left",
                      annotation_font_size=10,
                      annotation_font_color="#4ade80")
        fig.add_hline(y=_WHO_DAILY,
                      line_dash="dash", line_color="rgba(251,191,36,0.5)",
                      annotation_text="WHO 24h 15 µg/m³",
                      annotation_font_size=10,
                      annotation_font_color="#fbbf24",
                      annotation_position="top right")

        # Compute predictions + ±MAE band only when models are selected
        if selected_models:
            _primary = selected_models[0]
            mae_val  = _MAE[_primary][h_idx]
            for m in selected_models:
                df_plot[f"Pred_{m}"] = predict_pm25(m, df_plot, horizon, all_models)
                df_plot[f"Pred_{m}"] = df_plot[f"Pred_{m}"].clip(lower=0)

            primary_pred = df_plot[f"Pred_{_primary}"]
            fig.add_trace(go.Scatter(
                x=pd.concat([df_plot["ts"], df_plot["ts"].iloc[::-1]]),
                y=pd.concat([
                    primary_pred + mae_val,
                    (primary_pred - mae_val).iloc[::-1]
                ]),
                fill="toself",
                fillcolor="rgba(88,101,242,0.12)",
                line=dict(width=0),
                hoverinfo="skip",
                name=f"±MAE {_primary} ({mae_val:.3f})",
                showlegend=True,
            ))

        # Observed — off-white (#e2e8f0), always shown
        fig.add_trace(go.Scatter(
            x=df_plot["ts"], y=df_plot[col_name],
            mode="lines", name="Observed PM2.5",
            line=dict(color="#e2e8f0", width=2),
        ))

        # Prediction traces: one per selected model
        for m in selected_models:
            mae_m = _MAE[m][h_idx]
            fig.add_trace(go.Scatter(
                x=df_plot["ts"], y=df_plot[f"Pred_{m}"],
                mode="lines", name=f"{m} (MAE={mae_m:.3f})",
                line=dict(color=_MODEL_COLORS.get(m, "#fee75c"), width=2),
            ))

        n_label = f"{len(selected_models)} model(s)" if selected_models else "Observed only"

        fig.update_layout(
            title=f"PM2.5 Forecast — Station {station} | H{horizon} | {n_label}",
            xaxis_title="Time", yaxis_title="PM2.5 (µg/m³)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=1.08, x=0),
            margin=dict(l=40, r=20, t=55, b=40),
        )
        st.plotly_chart(fig, use_container_width=True, key=_unique_key("forecast"))

    with env_col:
        _render_env_panel(df, window_df=df_window)

    # Folium map moved to Performance Analysis tab


def _render_performance_tab(horizon: int, selected_models: list, df: pd.DataFrame = None):
    h_idx = _HORIZONS.index(horizon)

    # Use selected_models for charts; fall back to all models if none selected
    display_models = selected_models if selected_models else _MODELS

    # ── Station Map ───────────────────────────────────────────────────────────
    st.markdown(_CSS, unsafe_allow_html=True)
    with st.expander("🗺️ Station Map — Sydney Air Quality Network", expanded=True):
        if df is not None:
            _render_folium_map(df)

    # ── Hero cards ────────────────────────────────────────────────────────────
    best_model = min(display_models, key=lambda m: _MAE[m][h_idx])
    best_mae   = _MAE[best_model][h_idx]
    best_r2    = _R2[best_model][h_idx]
    best_spike = _SPIKE_MAE.get(best_model, "—")

    cards_data = [
        ("#ff7b00", "🏆 Best Model",      best_model,
         f"H{horizon} champion", f"MAE {best_mae:.3f} µg/m³"),
        ("#5865f2", "📉 MAE @ H" + str(horizon),
         f"{best_mae:.3f}",
         "µg/m³", f"{best_model} leads"),
        ("#4ade80", "📈 R² @ H" + str(horizon),
         f"{best_r2:.3f}",
         "Variance explained", f"{best_model}"),
        ("#eb459e", "⚡ Spike MAE @ H1",
         f"{best_spike:.2f}" if isinstance(best_spike, float) else str(best_spike),
         "µg/m³ on top-10% events", "LSTM best overall"),
    ]

    cols = st.columns(4, gap="small")
    for col, (accent, label, value, sub, badge) in zip(cols, cards_data):
        with col:
            st.markdown(f"""
            <div class="perf-card">
                <div class="perf-card-accent" style="background:{accent};"></div>
                <div class="perf-card-label">{label}</div>
                <div class="perf-card-value">{value}</div>
                <div class="perf-card-sub">{sub}</div>
                <div class="perf-card-badge">{badge}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Horizon degradation charts ────────────────────────────────────────────
    col_r2, col_mae = st.columns(2, gap="medium")

    with col_r2:
        fig = go.Figure()
        for m in display_models:
            fig.add_trace(go.Scatter(
                x=_HORIZONS, y=_R2[m],
                mode="lines+markers",
                name=m,
                line=dict(color=_MODEL_COLORS[m], width=2),
                marker=dict(size=7),
            ))
        fig.add_hline(y=0, line_dash="dash",
                      line_color="rgba(255,255,255,0.2)",
                      annotation_text="R²=0 (no skill)",
                      annotation_font_size=10)
        fig.update_layout(
            title="R² Across Horizons (H1→H24)",
            xaxis=dict(title="Horizon (h)", tickvals=_HORIZONS),
            yaxis_title="R²",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.25),
            margin=dict(l=40, r=20, t=50, b=80),
            height=320,
        )
        st.plotly_chart(fig, use_container_width=True, key=_unique_key("r2_chart"))

    with col_mae:
        fig = go.Figure()
        for m in display_models:
            fig.add_trace(go.Scatter(
                x=_HORIZONS, y=_MAE[m],
                mode="lines+markers",
                name=m,
                line=dict(color=_MODEL_COLORS[m], width=2),
                marker=dict(size=7),
            ))
        fig.update_layout(
            title="MAE Across Horizons (H1→H24)",
            xaxis=dict(title="Horizon (h)", tickvals=_HORIZONS),
            yaxis_title="MAE (µg/m³)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.25),
            margin=dict(l=40, r=20, t=50, b=80),
            height=320,
        )
        st.plotly_chart(fig, use_container_width=True, key=_unique_key("mae_chart"))

    # ── Residual analysis ─────────────────────────────────────────────────────
    st.markdown("#### 📊 Residual Analysis (H1 vs H24)")
    models_res = display_models   # follow selection

    col_bias, col_std = st.columns(2, gap="medium")

    with col_bias:
        bias_h1  = [_RESIDUALS[m]["H1"][0] or 0 for m in models_res]
        bias_h24 = [_RESIDUALS[m]["H24"][0] or 0 for m in models_res]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="H1 µ (bias)",  x=models_res, y=bias_h1,
                             marker_color="#5865f2"))
        fig.add_trace(go.Bar(name="H24 µ (bias)", x=models_res, y=bias_h24,
                             marker_color="#eb459e"))
        fig.add_hline(y=0, line_color="rgba(255,255,255,0.3)", line_width=1)
        fig.update_layout(
            title="Systematic Bias µ (µg/m³)",
            barmode="group", template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.25),
            margin=dict(l=40, r=20, t=50, b=70), height=300,
            yaxis_title="µ (µg/m³)",
        )
        st.plotly_chart(fig, use_container_width=True, key=_unique_key("bias_chart"))

    with col_std:
        std_h1  = [_RESIDUALS[m]["H1"][1]  for m in models_res]
        std_h24 = [_RESIDUALS[m]["H24"][1] for m in models_res]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="H1 σ (spread)",  x=models_res, y=std_h1,
                             marker_color="#43b581"))
        fig.add_trace(go.Bar(name="H24 σ (spread)", x=models_res, y=std_h24,
                             marker_color="#fee75c"))
        fig.update_layout(
            title="Error Spread σ (µg/m³)",
            barmode="group", template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.25),
            margin=dict(l=40, r=20, t=50, b=70), height=300,
            yaxis_title="σ (µg/m³)",
        )
        st.plotly_chart(fig, use_container_width=True, key=_unique_key("std_chart"))

    # ── Spike MAE + DM test ───────────────────────────────────────────────────
    col_spike, col_dm = st.columns([3, 2], gap="medium")

    with col_spike:
        st.markdown("#### ⚡ Spike MAE @ H1 (Top-10% Events)")
        spike_pool   = {m: _SPIKE_MAE[m] for m in display_models if m in _SPIKE_MAE}
        spike_models = sorted(spike_pool, key=spike_pool.get)
        spike_vals   = [spike_pool[m] for m in spike_models]
        colors       = ["#4ade80" if m == spike_models[0] else
                        "#f59e0b" if len(spike_models) > 1 and m == spike_models[1] else
                        "#a3a3a3" for m in spike_models]
        fig = go.Figure(go.Bar(
            x=spike_models, y=spike_vals,
            marker_color=colors,
            text=[f"{v:.2f}" for v in spike_vals],
            textposition="outside",
        ))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="Spike MAE (µg/m³)",
            yaxis=dict(range=[0, max(spike_vals) * 1.25]) if spike_vals else {},
            margin=dict(l=40, r=20, t=20, b=40), height=280,
        )
        st.plotly_chart(fig, use_container_width=True, key=_unique_key("spike"))

    with col_dm:
        st.markdown("#### 🔬 DM Test Significance")
        st.markdown("""
        <div class="dm-card">
            <div class="dm-card-title">H1 — LSTM vs XGBoost</div>
            <div class="dm-stat">
                LSTM wins <b>51.63%</b> of time steps<br>
                Mean diff: <b>0.0933 µg/m³</b><br>
                DM stat: <b>4.69</b> &nbsp;|&nbsp;
                p-value: <span class="dm-sig">2.67×10⁻⁶ ✓</span><br>
                <span class="dm-sig">Significant at 0.1% level</span>
            </div>
        </div>
        <div class="dm-card">
            <div class="dm-card-title">H24 — PatchTST vs LSTM</div>
            <div class="dm-stat">
                PatchTST wins <b>51.47%</b> of time steps<br>
                Mean diff: <b>−0.0385 µg/m³</b><br>
                DM stat: <b>−0.937</b> &nbsp;|&nbsp;
                p-value: <span class="dm-nosig">0.3488 ✗</span><br>
                <span class="dm-nosig">Not statistically significant</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


def _render_historical_tab(df: pd.DataFrame, station: int,
                            horizon: int, selected_models: list, all_models: dict):
    col_name = f"pm25_{station}"
    if col_name not in df.columns:
        st.error(f"Cột '{col_name}' không có trong dataset.")
        return

    _primary = selected_models[0] if selected_models else "LSTM"

    st.markdown("##### 🗓️ Select Date Range")
    ts_series = df["ts"].dropna()
    min_date = ts_series.min().date()
    max_date = ts_series.max().date()

    date_col1, date_col2, n_col = st.columns([1, 1, 1])
    with date_col1:
        start_date = st.date_input("From", value=max_date - pd.Timedelta(days=14),
                                   min_value=min_date, max_value=max_date,
                                   key="hist_start")
    with date_col2:
        end_date   = st.date_input("To",   value=max_date,
                                   min_value=min_date, max_value=max_date,
                                   key="hist_end")
    with n_col:
        show_band = st.toggle("Show ±MAE error band", value=True, key="hist_band")

    mask   = (df["ts"].dt.date >= start_date) & (df["ts"].dt.date <= end_date)
    df_sel = df.loc[mask].copy()

    if df_sel.empty:
        st.warning("Không có dữ liệu trong khoảng ngày đã chọn.")
        return

    # Compute predictions for all selected models
    h_idx = _HORIZONS.index(horizon)
    for m in selected_models:
        df_sel[f"Pred_{m}"] = predict_pm25(m, df_sel, horizon, all_models)
        df_sel[f"Pred_{m}"] = df_sel[f"Pred_{m}"].clip(lower=0)

    fig = go.Figure()
    fig.add_hline(y=_WHO_DAILY, line_dash="dash",
                  line_color="rgba(251,191,36,0.4)",
                  annotation_text="WHO 24h 15 µg/m³",
                  annotation_font_size=10,
                  annotation_font_color="#fbbf24")

    # ±MAE band — only when at least one model selected
    if show_band and selected_models:
        mae_val      = _MAE[_primary][h_idx]
        primary_pred = df_sel[f"Pred_{_primary}"]
        fig.add_trace(go.Scatter(
            x=pd.concat([df_sel["ts"], df_sel["ts"].iloc[::-1]]),
            y=pd.concat([
                primary_pred + mae_val,
                (primary_pred - mae_val).iloc[::-1]
            ]),
            fill="toself",
            fillcolor="rgba(88,101,242,0.10)",
            line=dict(width=0),
            hoverinfo="skip",
            name=f"±MAE {_primary} ({mae_val:.3f})",
        ))

    # Observed — off-white, always shown
    fig.add_trace(go.Scatter(
        x=df_sel["ts"], y=df_sel[col_name],
        mode="lines", name="Observed PM2.5",
        line=dict(color="#e2e8f0", width=2),
    ))

    # One trace per selected model
    for m in selected_models:
        mae_m = _MAE[m][h_idx]
        fig.add_trace(go.Scatter(
            x=df_sel["ts"], y=df_sel[f"Pred_{m}"],
            mode="lines", name=f"{m} (MAE={mae_m:.3f})",
            line=dict(color=_MODEL_COLORS.get(m, "#fee75c"), width=2),
        ))

    # Spike markers (above WHO daily threshold)
    spikes = df_sel[df_sel[col_name] > _WHO_DAILY]
    if not spikes.empty:
        fig.add_trace(go.Scatter(
            x=spikes["ts"], y=spikes[col_name],
            mode="markers", name="⚠️ High PM2.5 (>15 µg/m³)",
            marker=dict(color="#ef4444", size=6, symbol="circle"),
        ))

    n_label_h  = " · ".join(selected_models) if selected_models else "Observed only"
    fig.update_layout(
        title=f"Historical PM2.5 — Station {station} | H{horizon} | {n_label_h}",
        xaxis_title="Time", yaxis_title="PM2.5 (µg/m³)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=40, r=20, t=55, b=40),
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True, key=_unique_key("hist_chart"))

    # Summary stats — use primary model if available, else show observed stats only
    actual_sel = df_sel[col_name].dropna()
    pct_high   = float((actual_sel > _WHO_DAILY).mean() * 100)

    if selected_models:
        pred_sel  = df_sel[f"Pred_{_primary}"]
        mae_live  = float(np.mean(np.abs(actual_sel.values - pred_sel.values[:len(actual_sel)])))
        r2_live   = float(1 - np.sum((actual_sel.values - pred_sel.values[:len(actual_sel)])**2)
                          / max(np.sum((actual_sel.values - actual_sel.mean())**2), 1e-9))
        rmse_live = float(np.sqrt(np.mean(
            (actual_sel.values - pred_sel.values[:len(actual_sel)])**2)))
    else:
        mae_live = rmse_live = r2_live = float("nan")

    s1, s2, s3, s4, s5 = st.columns(5)
    for col_w, label, val in [
        (s1, "📅 Hours",          f"{len(df_sel):,}"),
        (s2, "📉 Live MAE",       f"{mae_live:.3f} µg/m³"),
        (s3, "📐 Live RMSE",      f"{rmse_live:.3f} µg/m³"),
        (s4, "📈 Live R²",        f"{r2_live:.3f}"),
        (s5, "⚠️ >15 µg/m³",     f"{pct_high:.1f}%"),
    ]:
        with col_w:
            st.metric(label, val)

    # Environmental Context for selected range
    st.markdown("---")
    env_left, env_right = st.columns([1, 2])
    with env_left:
        _render_env_panel(df_sel, window_df=df_sel)
    with env_right:
        # Mini sparklines for temp + wind over selected range
        if "temp_33" in df_sel.columns and "wsp_33" in df_sel.columns:
            fig_env = go.Figure()
            fig_env.add_trace(go.Scatter(
                x=df_sel["ts"], y=df_sel["temp_33"],
                name="Temp (°C)", line=dict(color="#fbbf24", width=1.5),
                yaxis="y1",
            ))
            fig_env.add_trace(go.Scatter(
                x=df_sel["ts"], y=df_sel["wsp_33"],
                name="Wind (m/s)", line=dict(color="#60a5fa", width=1.5),
                yaxis="y2",
            ))
            if "humid_33" in df_sel.columns:
                fig_env.add_trace(go.Scatter(
                    x=df_sel["ts"], y=df_sel["humid_33"],
                    name="Humidity (%)", line=dict(color="#a78bfa", width=1.5,
                    dash="dot"), yaxis="y2",
                ))
            fig_env.update_layout(
                title="Environmental Conditions — Selected Period",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=220,
                margin=dict(l=40, r=60, t=40, b=30),
                yaxis=dict(
                    title=dict(text="Temp (°C)",
                               font=dict(color="#fbbf24")),
                    tickfont=dict(color="#fbbf24"),
                ),
                yaxis2=dict(
                    title=dict(text="Wind / Humid",
                               font=dict(color="#60a5fa")),
                    overlaying="y", side="right",
                    tickfont=dict(color="#60a5fa"),
                ),
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_env, use_container_width=True,
                            key=_unique_key("env_spark"))


# ── Folium map ───────────────────────────────────────────────────────────────

_STATIONS = {
    33:  {"name": "Randwick",  "lat": -33.93175, "lon": 151.24278,
          "role": "🎯 Forecast Target", "color": "red"},
    39:  {"name": "Rozelle",   "lat": -33.86433, "lon": 151.16395,
          "role": "📥 Exogenous Input", "color": "blue"},
    206: {"name": "Earlwood",  "lat": -33.91619, "lon": 151.13577,
          "role": "📥 Exogenous Input", "color": "blue"},
}

def _render_folium_map(df: pd.DataFrame):
    if not _FOLIUM_OK:
        st.info(
            "📦 Cài `streamlit-folium` để xem bản đồ: "
            "`pip install streamlit-folium folium`"
        )
        return

    # Last PM2.5 value for each station
    last_vals = {}
    for sid in [33, 39, 206]:
        col = f"pm25_{sid}"
        if col in df.columns:
            v = df[col].dropna()
            last_vals[sid] = float(v.iloc[-1]) if len(v) else None
        else:
            last_vals[sid] = None

    m = folium.Map(
        location=[-33.895, 151.17],
        zoom_start=11,
        tiles="CartoDB dark_matter",
    )

    for sid, info in _STATIONS.items():
        pm_val = last_vals.get(sid)
        pm_str = f"{pm_val:.2f} µg/m³" if pm_val is not None else "N/A"

        # Circle radius proportional to PM2.5
        radius = max(400, (pm_val or 5) * 80)
        folium.Circle(
            location=[info["lat"], info["lon"]],
            radius=radius,
            color=info["color"],
            fill=True,
            fill_opacity=0.15,
            weight=1,
        ).add_to(m)

        folium.Marker(
            location=[info["lat"], info["lon"]],
            popup=folium.Popup(
                f"<b>Station {sid} — {info['name']}</b><br>"
                f"{info['role']}<br>"
                f"Latest PM2.5: <b>{pm_str}</b>",
                max_width=220,
            ),
            tooltip=f"St.{sid} {info['name']} | PM2.5: {pm_str}",
            icon=folium.Icon(color=info["color"], icon="cloud", prefix="fa"),
        ).add_to(m)

    st_folium(m, width="100%", height=380, returned_objects=[])


# ── Main entry point ──────────────────────────────────────────────────────────

def render_performance(df_dashboard: pd.DataFrame) -> None:
    """Called from app.py when active tab == Performance Dashboard."""
    st.markdown(_CSS, unsafe_allow_html=True)
    st.title("🚀 Prediction Insight")

    if df_dashboard.empty:
        st.warning("⚠️ Không có dữ liệu để hiển thị Dashboard.")
        return

    # ── Controls ──────────────────────────────────────────────────────────────
    # Station fixed to 33 — the ONLY forecast target.
    # Stations 39 & 206 are exogenous input features only (no prediction available).
    selected_station = 33

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(
            '<div style="font-size:.75rem;color:#666;font-weight:600;'
            'text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px;">'
            'Monitoring Station</div>'
            '<div style="font-size:1.1rem;font-weight:700;color:#ff7b00;">'
            '📍 Station 33 — Randwick</div>'
            '<div style="font-size:.7rem;color:#555;margin-top:2px;">'
            'Only forecast target · St.39 & St.206 = exogenous inputs</div>',
            unsafe_allow_html=True,
        )
        selected_horizon = st.select_slider(
            "Forecast Horizon (Hours)", options=[1, 3, 6, 12, 24], value=1
        )
    with c2:
        _sel = st.multiselect(
            "Models to Compare",
            options=["LSTM", "XGBoost", "PatchTST", "DLinear", "Linear"],
            default=st.session_state.get("selected_models", ["LSTM"]),
            key="global_model_select",
            help="Select models to overlay on Forecasting Chart and Historical Explorer.",
        )
        selected_models = _sel  # empty = show Observed only
        st.session_state["selected_models"] = selected_models

    h_idx_cap = _HORIZONS.index(selected_horizon)
    best_cap  = min(_MODELS, key=lambda m: _MAE[m][h_idx_cap])
    models_str = " · ".join(selected_models) if selected_models else "— none (Observed only)"
    st.caption(
        f"Station **33** · Horizon **H{selected_horizon}** · Models: **{models_str}** "
        f"&nbsp;|&nbsp; Paper best @ H{selected_horizon}: **{best_cap}** "
        f"MAE={_MAE[best_cap][h_idx_cap]:.3f} · "
        f"RMSE={_RMSE[best_cap][h_idx_cap]:.3f} · "
        f"R²={_R2[best_cap][h_idx_cap]:.3f}"
    )

    # ── Load models ───────────────────────────────────────────────────────────
    all_models = load_models(f"{selected_horizon}h")

    # ── Sub-tabs ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📈 Forecasting Chart",
        "📊 Performance Analysis",
        "🗓️ Historical Explorer",
    ])

    with tab1:
        _render_forecast_tab(df_dashboard, selected_station,
                             selected_horizon, selected_models, all_models)
    with tab2:
        _render_performance_tab(selected_horizon, selected_models, df=df_dashboard)
    with tab3:
        _render_historical_tab(df_dashboard, selected_station,
                               selected_horizon, selected_models, all_models)
