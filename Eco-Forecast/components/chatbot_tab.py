import os, json
import streamlit as st
import streamlit.components.v1 as components

from visuals.charts import (
    show_model_chart, dataset_columns_table, show_pm25_hist,
    show_pm25_timeseries, show_hourly_heatmap, show_acf_pacf,
)

CATEGORIES = {
    "🎯 Objective": [
        {"q": "What is the research objective?",
         "a": (
             "This study develops a multi-horizon forecasting framework to predict hourly PM2.5 concentrations "
             "at Station 33 (Randwick, Sydney) across horizons H ∈ {1, …, 24} hours. A direct forecasting "
             "strategy is used — ŷₜ₊ₕ = f(Xₜ₋ₗ₊₁:ₜ) with input window L=168 hours — to avoid recursive "
             "error propagation. Accurate short-term forecasts support early-warning systems and assist "
             "environmental authorities in air-quality management and public health protection."
         )},
        {"q": "Which station is the target and which are exogenous?",
         "a": (
             "Station 33 (Randwick) is the primary forecast target. Stations 39 (Rozelle) and 206 (Earlwood) "
             "serve as exogenous predictors, contributing air quality observations (PM2.5, PM10, NO2, O3) "
             "and meteorological variables. All three stations are located in Sydney East, Australia."
         )},
        {"q": "What forecasting strategy is used and why?",
         "a": (
             "A direct multi-horizon strategy: one independent model is trained per horizon H. This avoids "
             "recursive error propagation (where errors compound step-by-step in iterative forecasting). "
             "All models use the same 168-hour input window. Horizons evaluated: H1, H3, H6, H12, H24."
         )},
        {"q": "Can the model be used for real-time alerts?",
         "a": (
             "Yes, but with caveats. Short-term horizons (H1–H6) show meaningful predictive skill "
             "(LSTM H1: R²=0.733, H6: R²=0.253). Beyond H12, R² drops sharply — LSTM H12: R²=0.155, "
             "H24: R²=0.002. A real-time pipeline would need streaming data from the NSW Air Quality API, "
             "regular model retraining, and threshold-based alert rules."
         )},
    ],
    "📦 Dataset": [
        {"q": "Where does the data come from?",
         "a": (
             "The dataset was obtained from the NSW Department of Planning and Environment via the official "
             "Air Quality API. It contains hourly air quality and meteorological observations from 2021–2025 "
             "across three Sydney East stations: 33 (Randwick), 39 (Rozelle), 206 (Earlwood). "
             "The raw dataset comprised 1,136,304 long-format records before reshaping."
         )},
        {"q": "What are the key dataset statistics? 📊",
         "a": (
             "Final dataset for Station 33: 37,711 hourly observations. PM2.5 is strongly right-skewed — "
             "Mean=6.14 µg/m³, Std=7.04, Median=5.13, P99=23.78, Max=556.29 µg/m³ (Spring spike). "
             "An ADF test yielded statistic=−17.86 (p<0.001), confirming the series is stationary. "
             "Top Pearson correlations: PM10 St.33 (r=0.581), PM10 St.206 (r=0.581), NO2 St.39 (r=0.199). "
             "Wind speed (r=−0.103) and ozone (r=−0.099) show negative correlations."
         ), "visual": "pm25_hist"},
        {"q": "What features are used for forecasting? 📊",
         "a": (
             "Multivariate input matrix X includes: air quality (PM2.5, PM10, NO2, O3) from all 3 stations; "
             "meteorological variables (temperature, humidity, rainfall, wind speed); wind direction encoded "
             "as sin/cos pairs; cyclical temporal encodings for hour-of-day, day-of-week, day-of-year "
             "(all via sin/cos to preserve cyclical continuity). Total window: L=168 hours per sample."
         ), "visual": "dataset_columns"},
        {"q": "What preprocessing was applied?",
         "a": (
             "1) Reshaped from long→wide format via timestamp pivot. "
             "2) Removed 95 duplicate records. "
             "3) Addressed 101,699 missing values: rainfall → zero-filled; other variables → "
             "time-based interpolation (max 6h gap), then forward-fill for remaining gaps. "
             "4) Clipped all pollutant values to non-negative. "
             "5) Wind direction and temporal features (hour, day, year) → sine-cosine encoding. "
             "6) StandardScaler fitted strictly on training set only (no leakage). "
             "Final dataset: 37,735 observations with 165 minor temporal gaps."
         )},
        {"q": "How is the data split and why chronologically?",
         "a": (
             "Strict chronological split: 70% train / 15% validation / 15% test. "
             "Temporal windows (L=168) are constructed after splitting to prevent information leakage. "
             "All preprocessing parameters (StandardScaler mean/std) are derived solely from the training "
             "distribution and applied to validation and test sets."
         )},
        {"q": "What seasonal patterns exist in PM2.5?",
         "a": (
             "Seasonal analysis reveals significant variance, especially in Spring. "
             "Spring: Mean=6.29, Std=10.64, Max=556.29 µg/m³ (highest extreme). "
             "Summer: Mean=6.52, Std=5.26, Max=58.53. "
             "Autumn: Mean=5.85, Std=4.71, Max=66.93. "
             "Winter: Mean=5.93, Std=5.44, Max=77.54."
         )},
    ],
    "🤖 Models": [
        {"q": "Which models are compared?",
         "a": (
             "Six models across four categories: "
             "(1) Baseline — Persistence (ŷₜ₊ₕ = yₜ, zero-parameter benchmark). "
             "(2) Statistical — Linear Regression (OLS on lagged window features). "
             "(3) Ensemble — XGBoost (300 trees, max_depth=6, gradient-boosted decision trees). "
             "(4) Deep Learning — DLinear (decomposition-linear); LSTM (hidden_size=128, recurrent); "
             "PatchTST (patch_len=12, d_model=48, Transformer with patch embeddings). "
             "All models trained independently per horizon H ∈ {1,3,6,12,24}."
         )},
        {"q": "Which model performs best overall? 📊",
         "a": (
             "LSTM achieves best short-term performance — H1: MAE=1.725, RMSE=2.385, R²=0.733; "
             "H3: MAE=2.326, R²=0.463; H6: MAE=2.812, R²=0.253. "
             "PatchTST is most stable at long horizons — H24: MAE=3.119, R²=0.028 (only positive R² at H24 "
             "besides LSTM R²=0.002). XGBoost is competitive at H1 (R²=0.646) but degrades sharply. "
             "Linear/DLinear fail at H12 with negative R² (−0.127 and −0.134 respectively)."
         ), "visual": "model_chart"},
        {"q": "How do all models perform on pollution spikes?",
         "a": (
             "Evaluated at H1 on top-10% PM2.5 events (above 90th percentile). Spike MAE: "
             "LSTM: 3.23 µg/m³ (best — lowest error on extremes). "
             "XGBoost: 3.26 µg/m³ (close second). "
             "Linear: 3.55 µg/m³. DLinear: 3.58 µg/m³. "
             "PatchTST: 5.94 µg/m³ (worst — low responsiveness to abrupt pollution surges)."
         )},
        {"q": "What do residual distributions reveal?",
         "a": (
             "Residual PDF analysis at H1 and H24: "
             "H1 — LSTM: µ=0.29, σ=2.37 (most precise). XGBoost: µ=−0.17, σ=2.74 (lowest bias). "
             "PatchTST: µ=0.67, σ=3.24. DLinear: µ=0.29, σ=2.71. Linear: µ=0.42, σ=2.75. "
             "H24 — LSTM: µ=1.39, σ=4.40 (develops underestimation bias). "
             "XGBoost: µ=−0.04, σ=4.64 (maintains lowest bias)."
         )},
        {"q": "Is LSTM significantly better than XGBoost at H1?",
         "a": (
             "Yes — Diebold–Mariano (DM) test at H1: "
             "LSTM outperforms XGBoost in 51.63% of time steps. "
             "Mean loss differential: 0.0933 µg/m³. DM statistic: 4.69, p-value: 2.67×10⁻⁶. "
             "Null hypothesis of equal predictive accuracy rejected at 0.1% significance level."
         )},
        {"q": "Is PatchTST significantly better than LSTM at H24?",
         "a": (
             "No — DM test at H24: PatchTST achieves lower errors in 51.47% of time steps. "
             "Mean loss differential: −0.0385 µg/m³. DM statistic: −0.937, p-value: 0.3488. "
             "Conclusion: PatchTST and LSTM show statistically comparable performance at H24."
         )},
        {"q": "How to reproduce results?",
         "a": (
             "Data: NSW Air Quality API, stations 33/39/206, 2021–2025. "
             "Preprocessing: long→wide pivot, interpolation (max 6h), StandardScaler on train only. "
             "Window: L=168 hours, direct strategy (one model per horizon). "
             "Model configs: LSTM hidden_size=128; PatchTST patch_len=12, d_model=48; "
             "XGBoost n_estimators=300, max_depth=6. "
             "Split: 70% train / 15% val / 15% test (chronological)."
         )},
    ],
    "📊 Metrics": [
        {"q": "What evaluation metrics are used and why?",
         "a": (
             "Three metrics, all computed on the original scale (µg/m³) on the held-out test set: "
             "MAE (Mean Absolute Error) — robust to outliers, directly interpretable. "
             "RMSE (Root Mean Square Error) — penalises large errors more heavily. "
             "R² (coefficient of determination) — measures variance explained; R²<0 means model worse than mean. "
             "Diebold–Mariano (DM) test — formal statistical test for equal predictive accuracy."
         )},
        {"q": "Show full performance table (Table 3) 📊",
         "a": (
             "Test-set performance across all models and horizons (MAE / RMSE / R²):\n\n"
             "**Linear**   — H1: 2.099/2.781/0.638 | H3: 2.836/3.906/0.285 | H6: 3.205/4.387/0.099 | H12: 3.538/4.906/−0.127 | H24: 3.656/5.091/−0.213\n"
             "**DLinear**  — H1: 2.049/2.728/0.651 | H3: 2.865/3.930/0.277 | H6: 3.242/4.418/0.086 | H12: 3.550/4.921/−0.134 | H24: 3.665/5.088/−0.211\n"
             "**LSTM**     — H1: 1.725/2.385/0.733 | H3: 2.326/3.387/0.463 | H6: 2.812/3.996/0.253 | H12: 2.902/4.249/0.155 | H24: 3.157/4.619/0.002\n"
             "**PatchTST** — H1: 2.316/3.311/0.486 | H3: 2.619/3.699/0.359 | H6: 2.915/4.137/0.199 | H12: 3.005/4.410/0.089 | H24: 3.119/4.558/0.028\n"
             "**XGBoost**  — H1: 1.819/2.750/0.646 | H3: 2.571/4.063/0.227 | H6: 2.847/4.160/0.190 | H12: 3.161/4.584/0.016 | H24: 3.284/4.644/−0.009"
         ), "visual": "model_chart"},
        {"q": "Why does accuracy degrade at longer horizons?",
         "a": (
             "Multiple compounding factors: "
             "(1) Temporal autocorrelation weakens with lead time — PM2.5 has strong lag-1 dependence (PACF). "
             "(2) Non-linear atmospheric variability increases — wind, temperature, humidity effects compound. "
             "(3) Linear models (R²<0 at H12) fail because non-linear dynamics dominate. "
             "(4) LSTM H1→H24: R² drops from 0.733→0.002, σ inflates from 2.37→4.40 µg/m³. "
             "ADF test (statistic=−17.86, p<0.001) confirms stationarity — degradation is purely from "
             "loss of temporal predictability, not distributional drift."
         )},
        {"q": "Which model has the best bias (lowest systematic error)?",
         "a": (
             "XGBoost maintains the lowest systematic bias across horizons: "
             "H1: µ=−0.17 µg/m³ (slight underestimation). H24: µ=−0.04 µg/m³ (remarkably stable). "
             "LSTM, despite best overall accuracy at H1 (µ=0.29), develops a pronounced systematic "
             "underestimation bias at H24 (µ=1.39 µg/m³)."
         )},
    ],
    "📈 Visuals": [
        {"q": "PM2.5 concentration distribution 📊",
         "a": (
             "Distribution of hourly PM2.5 at Station 33 (37,711 observations). Right-skewed: "
             "Mean=6.14 µg/m³, Median=5.13, Std=7.04, P99=23.78, Max=556.29 µg/m³. "
             "Most observations occur at low concentrations; occasional extreme pollution events "
             "(particularly Spring) create the long right tail."
         ), "visual": "pm25_hist"},
        {"q": "PM2.5 time series (last 90 days) 📊",
         "a": (
             "Hourly PM2.5 at Station 33 over the most recent 90 days, with 24-hour rolling average overlay. "
             "The rolling average reveals diurnal cycles and multi-day pollution episodes."
         ), "visual": "pm25_timeseries"},
        {"q": "Diurnal & weekly heatmap 📊",
         "a": (
             "Standardised mean PM2.5 by hour-of-day × day-of-week (z-score). "
             "Clear diurnal pattern: peak concentrations at 05:00–07:00 (traffic/morning inversion layer). "
             "Weekly variation is comparatively weak — no strong weekday vs. weekend signal."
         ), "visual": "heatmap"},
        {"q": "ACF & PACF autocorrelation 📊",
         "a": (
             "ACF reveals a clear 24-hour periodicity, reflecting the diurnal cycle. "
             "PACF shows a dominant spike at lag 1 and a second notable spike at lag 2. "
             "ADF test: statistic=−17.86, p<0.001 — series is stationary."
         ), "visual": "acf_pacf"},
        {"q": "Model performance chart 📊",
         "a": (
             "Performance comparison across all models at key horizons. "
             "LSTM dominates H1 (MAE=1.725, R²=0.733). PatchTST leads at H24 (R²=0.028). "
             "Linear and DLinear reach negative R² at H12 and H24."
         ), "visual": "model_chart"},
        {"q": "Dataset feature columns 📊",
         "a": (
             "Full list of input features: air quality measurements from 3 stations (PM2.5, PM10, NO2, O3), "
             "meteorological variables, and cyclical temporal encodings. "
             "All features standardised using parameters from training set only."
         ), "visual": "dataset_columns"},
    ],
    "❓ Help / FAQ": [
        {"q": "Why only predict Station 33, not 39 or 206?",
         "a": (
             "The study focuses on Station 33 (Randwick) as the single forecast target. "
             "Stations 39 (Rozelle) and 206 (Earlwood) contribute as exogenous input features — "
             "their PM2.5, PM10, NO2, O3 readings are part of the 168-hour input window X that "
             "the model uses to predict Station 33's future PM2.5. "
             "Training separate models for stations 39 and 206 was out of scope for this study."
         )},
        {"q": "Why can predictions sometimes be 0 or very low?",
         "a": (
             "Machine learning models can produce negative outputs since they are not constrained "
             "to non-negative values by default. However, PM2.5 concentrations cannot be negative "
             "in physical reality. In our pipeline, all negative predictions are automatically "
             "clipped to 0 (clip lower=0) before display and metric computation. "
             "This is a standard post-processing step in air quality forecasting."
         )},
        {"q": "Why does accuracy drop so much after H12?",
         "a": (
             "PM2.5 dynamics have strong short-term autocorrelation (dominant PACF spike at lag 1) "
             "but this signal decays rapidly. Beyond H12, atmospheric variability from wind shifts, "
             "temperature inversions, and boundary layer dynamics dominates over predictable patterns. "
             "LSTM H1: R²=0.733 → H12: R²=0.155 → H24: R²=0.002."
         )},
        {"q": "Why use a 168-hour (7-day) input window?",
         "a": (
             "The 168-hour window captures a full weekly cycle of PM2.5 patterns. "
             "ACF analysis reveals a clear 24-hour periodicity (diurnal cycle) and "
             "significant autocorrelation up to 48 hours. A 7-day window ensures the model "
             "sees at least one full weekly pattern and multiple diurnal cycles."
         )},
        {"q": "What does the Environmental Context panel show?",
         "a": (
             "The Environmental Context panel shows average meteorological conditions at Station 33 "
             "for the time window currently being viewed. Metrics: Temperature (°C), Humidity (%), "
             "Wind Speed (m/s), Rainfall (mm), PM10 (µg/m³), NO₂ (µg/m³). "
             "Color coding: green = healthy/normal, yellow = moderate, orange/red = elevated. "
             "In Forecasting Chart and Historical Explorer, the panel updates based on selected date range."
         )},
        {"q": "How is the ±MAE error band on the forecast chart calculated?",
         "a": (
             "The shaded band around the prediction line represents ±MAE uncertainty, "
             "where MAE is taken from the paper's test-set results (Table 3). "
             "For example, LSTM H1 MAE=1.725 µg/m³ means the band spans ±1.725 µg/m³ "
             "around each predicted value. This is a fixed offline metric, not a live confidence interval."
         )},
    ],
}

INITIAL_MESSAGE = {
    "role": "assistant",
    "content": "Hello! I'm the Research Assistant for **Eco-Forecast**. Select a category below or type your question.",
}

def _render_visual(key):
    if key == "dataset_columns":   dataset_columns_table()
    elif key == "model_chart":     show_model_chart()
    elif key == "pm25_hist":       show_pm25_hist()
    elif key == "pm25_timeseries": show_pm25_timeseries()
    elif key == "heatmap":         show_hourly_heatmap()
    elif key == "acf_pacf":        show_acf_pacf()

def _find_answer(prompt):
    p = prompt.strip().lower()
    for items in CATEGORIES.values():
        for item in items:
            if p == item["q"].strip().lower():
                return item["a"], item.get("visual")
    for items in CATEGORIES.values():
        for item in items:
            if any(k in p for k in item["q"].lower().split() if len(k) > 3):
                return item["a"], item.get("visual")
    return (
        "**Welcome to Eco-Forecast** — a PM2.5 forecasting research project by FPT University HCMC.\n\n"
        "**What we do:** Predict hourly PM2.5 concentrations at Station 33 (Randwick, Sydney) "
        "for horizons H1–H24 using a 168-hour multivariate input window.\n\n"
        "**Models evaluated:** Persistence (baseline), Linear Regression, XGBoost, DLinear, LSTM, PatchTST — "
        "trained independently per horizon on NSW Air Quality API data (2021–2025).\n\n"
        "**Key input variables:** PM2.5, PM10, NO₂, O₃ from 3 stations; temperature, humidity, "
        "wind speed/direction, rainfall; cyclical temporal encodings (hour, day-of-week, day-of-year).\n\n"
        "**Pipeline:** Data collection → Cleaning & feature engineering → "
        "Temporal window construction (L=168h) → Chronological split (70/15/15%) → "
        "Model training → Evaluation (MAE, RMSE, R²).\n\n"
        "**Best results:** LSTM H1: MAE=1.725, R²=0.733. PatchTST best stability at H24 (R²=0.028).\n\n"
        "Try selecting a category below, or ask about a specific model, metric, or finding.",
        None,
    )


def _build_bar_html(cat_names: list, cat_data: dict) -> str:
    """
    Full self-contained HTML for the category bar.
    Rendered inside st.components.v1.html() → real iframe → JS runs fully.
    Communicates with parent Streamlit window via postMessage.
    The iframe itself is made invisible (height=0); the bar is injected into
    window.parent.document.body so it appears over the main page.
    """
    cat_json = json.dumps(cat_data)
    buttons_html = "".join(
        f'<button class="eco-cat-btn" data-cat="{c}" onclick="handleCat(this)">{c}</button>'
        for c in cat_names
    )
    return f"""<!DOCTYPE html>
<html>
<head>
<style>
  html, body {{ margin:0; padding:0; overflow:hidden; background:transparent; }}

  /* These styles target elements we inject into PARENT document */
  #eco-bar {{
    position: fixed;
    bottom: 0; left: 0; right: 0;
    z-index: 999999;
    background: rgba(10,10,10,0.97);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-top: 1px solid rgba(255,255,255,0.07);
    padding: 10px 2.5rem 16px;
    font-family: 'Inter', sans-serif;
  }}
  .eco-label {{
    font-size: 0.7rem; font-weight: 800; color: #555570;
    letter-spacing: 0.08em; margin-bottom: 8px;
  }}
  .eco-cat-row {{ display:flex; gap:8px; }}
  .eco-cat-btn {{
    flex:1; padding:9px 4px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 8px;
    color: #b0b0c0; font-size: 0.82rem; font-weight: 500;
    cursor: pointer; text-align: center;
    transition: all 0.15s ease;
    font-family: inherit;
  }}
  .eco-cat-btn:hover {{
    background: rgba(255,123,0,0.12);
    border-color: rgba(255,123,0,0.35); color: #fff;
  }}
  .eco-cat-btn.active {{
    background: rgba(255,123,0,0.18);
    border-color: rgba(255,123,0,0.6);
    color: #ff7b00; font-weight: 700;
  }}
  #eco-popover {{
    position: fixed;
    left: 2.5rem; right: 2.5rem;
    bottom: 90px;
    z-index: 999998;
    background: rgba(14,14,18,0.98);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px;
    padding: 14px 18px 14px;
    box-shadow: 0 -8px 40px rgba(0,0,0,0.7);
    display: none;
    font-family: 'Inter', sans-serif;
    transform-origin: bottom center;
  }}
  #eco-popover.open {{
    display: block;
    animation: popIn .22s cubic-bezier(.22,1,.36,1) forwards;
  }}
  #eco-popover.closing {{
    display: block;
    animation: popOut .18s ease forwards;
  }}
  @keyframes popIn {{
    from {{ opacity:0; transform:translateY(10px) scaleY(.94); }}
    to   {{ opacity:1; transform:translateY(0) scaleY(1); }}
  }}
  @keyframes popOut {{
    from {{ opacity:1; transform:translateY(0) scaleY(1); }}
    to   {{ opacity:0; transform:translateY(8px) scaleY(.95); }}
  }}
  .pop-title {{
    font-size:.68rem; font-weight:800; color:#50506a;
    letter-spacing:.08em; margin-bottom:10px;
  }}
  .pop-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:6px; }}
  .pop-q-btn {{
    padding:8px 12px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius:8px; color:#ccccdd;
    font-size:.81rem; cursor:pointer;
    text-align:left; line-height:1.4;
    font-family:inherit;
    transition: all .15s ease;
  }}
  .pop-q-btn:hover {{
    background: rgba(255,123,0,0.1);
    border-color: rgba(255,123,0,0.35); color:#fff;
  }}
</style>
</head>
<body>
<script>
(function() {{
  var CAT_DATA   = {cat_json};
  var currentCat = '';
  var bar, popover;

  /* ── Wait for parent DOM then inject our elements ── */
  function inject() {{
    var pdoc = window.parent.document;
    if (!pdoc || !pdoc.body) {{ setTimeout(inject, 80); return; }}

    /* Remove any leftover from previous render */
    ['eco-bar','eco-popover'].forEach(function(id) {{
      var old = pdoc.getElementById(id);
      if (old) old.remove();
    }});

    /* Inject <style> into parent head once */
    if (!pdoc.getElementById('eco-styles')) {{
      var styleEl = pdoc.createElement('style');
      styleEl.id = 'eco-styles';
      styleEl.textContent = getCSS();
      pdoc.head.appendChild(styleEl);
    }}

    /* Build bar */
    bar = pdoc.createElement('div');
    bar.id = 'eco-bar';
    bar.innerHTML = `
      <div class="eco-label">SELECT CATEGORY</div>
      <div class="eco-cat-row">{buttons_html}</div>`;
    pdoc.body.appendChild(bar);

    /* Attach button listeners */
    bar.querySelectorAll('.eco-cat-btn').forEach(function(btn) {{
      btn.addEventListener('click', function() {{ handleCat(btn); }});
    }});

    /* Build popover */
    popover = pdoc.createElement('div');
    popover.id = 'eco-popover';
    popover.innerHTML = '<div class="pop-title" id="eco-pop-title"></div><div class="pop-grid" id="eco-pop-grid"></div>';
    pdoc.body.appendChild(popover);

    /* Click outside to close */
    pdoc.addEventListener('click', function(e) {{
      if (!popover.classList.contains('open')) return;
      if (bar.contains(e.target) || popover.contains(e.target)) return;
      closePopover();
    }}, true);

    /* Keep bar in body if Streamlit tries to remove it */
    var obs = new MutationObserver(function() {{
      if (!pdoc.body.contains(bar))     pdoc.body.appendChild(bar);
      if (!pdoc.body.contains(popover)) pdoc.body.appendChild(popover);
    }});
    obs.observe(pdoc.body, {{ childList: true }});
  }}

  function handleCat(btn) {{
    var cat = btn.getAttribute('data-cat');
    if (currentCat === cat) {{ closePopover(); return; }}
    var pdoc = window.parent.document;
    pdoc.querySelectorAll('.eco-cat-btn').forEach(function(b) {{
      b.classList.remove('active');
    }});
    btn.classList.add('active');
    currentCat = cat;
    openPopover(cat);
  }}

  function openPopover(cat) {{
    var pdoc  = window.parent.document;
    var title = pdoc.getElementById('eco-pop-title');
    var grid  = pdoc.getElementById('eco-pop-grid');
    if (!title || !grid) return;
    title.textContent = 'QUESTIONS — ' + cat;
    grid.innerHTML = '';
    (CAT_DATA[cat] || []).forEach(function(q) {{
      var b = pdoc.createElement('button');
      b.className = 'pop-q-btn';
      b.textContent = q;
      b.addEventListener('click', function() {{ submitQuestion(q); }});
      grid.appendChild(b);
    }});
    popover.classList.remove('closing');
    popover.classList.add('open');
  }}

  function closePopover() {{
    if (!popover || !popover.classList.contains('open')) return;
    popover.classList.remove('open');
    popover.classList.add('closing');
    setTimeout(function() {{ popover.classList.remove('closing'); }}, 220);
    currentCat = '';
    var pdoc = window.parent.document;
    pdoc.querySelectorAll('.eco-cat-btn').forEach(function(b) {{
      b.classList.remove('active');
    }});
  }}

  function submitQuestion(q) {{
    closePopover();
    var pdoc = window.parent.document;
    var ta   = pdoc.querySelector('[data-testid="stChatInput"] textarea');
    if (!ta) return;
    var setter = Object.getOwnPropertyDescriptor(
      window.parent.HTMLTextAreaElement.prototype, 'value').set;
    setter.call(ta, q);
    ta.dispatchEvent(new window.parent.Event('input', {{ bubbles: true }}));
    setTimeout(function() {{
      var btn = pdoc.querySelector('[data-testid="stChatInput"] button');
      if (btn) btn.click();
    }}, 80);
  }}

  function getCSS() {{
    /* CSS for elements injected into parent document */
    return `
      #eco-bar {{
        position:fixed!important; bottom:0!important;
        left:0!important; right:0!important;
        z-index:999999!important;
        background:rgba(10,10,10,0.97);
        backdrop-filter:blur(14px);
        border-top:1px solid rgba(255,255,255,0.07);
        padding:10px 2.5rem 16px;
        font-family:'Inter',sans-serif;
        box-sizing:border-box;
      }}
      .eco-label{{font-size:.7rem;font-weight:800;color:#555570;letter-spacing:.08em;margin-bottom:8px;}}
      .eco-cat-row{{display:flex;gap:8px;}}
      .eco-cat-btn{{
        flex:1;padding:9px 4px;
        background:rgba(255,255,255,0.04);
        border:1px solid rgba(255,255,255,0.09);
        border-radius:8px;color:#b0b0c0;font-size:.82rem;
        font-weight:500;cursor:pointer;text-align:center;
        transition:all .15s ease;font-family:inherit;
      }}
      .eco-cat-btn:hover{{background:rgba(255,123,0,.12);border-color:rgba(255,123,0,.35);color:#fff;}}
      .eco-cat-btn.active{{background:rgba(255,123,0,.18);border-color:rgba(255,123,0,.6);color:#ff7b00;font-weight:700;}}
      #eco-popover{{
        position:fixed!important;
        left:2.5rem!important;right:2.5rem!important;bottom:90px!important;
        z-index:999998!important;
        background:rgba(14,14,18,0.98);
        border:1px solid rgba(255,255,255,0.1);
        border-radius:14px;padding:14px 18px;
        box-shadow:0 -8px 40px rgba(0,0,0,0.7);
        display:none;font-family:'Inter',sans-serif;
        transform-origin:bottom center;
      }}
      #eco-popover.open{{display:block;animation:ecoPopIn .22s cubic-bezier(.22,1,.36,1) forwards;}}
      #eco-popover.closing{{display:block;animation:ecoPopOut .18s ease forwards;}}
      @keyframes ecoPopIn{{from{{opacity:0;transform:translateY(10px) scaleY(.94);}}to{{opacity:1;transform:translateY(0) scaleY(1);}}}}
      @keyframes ecoPopOut{{from{{opacity:1;transform:translateY(0) scaleY(1);}}to{{opacity:0;transform:translateY(8px) scaleY(.95);}}}}
      .pop-title{{font-size:.68rem;font-weight:800;color:#50506a;letter-spacing:.08em;margin-bottom:10px;}}
      .pop-grid{{display:grid;grid-template-columns:1fr 1fr;gap:6px;}}
      .pop-q-btn{{
        padding:8px 12px;
        background:rgba(255,255,255,0.03);
        border:1px solid rgba(255,255,255,0.07);
        border-radius:8px;color:#ccccdd;font-size:.81rem;
        cursor:pointer;text-align:left;line-height:1.4;
        font-family:inherit;transition:all .15s ease;
      }}
      .pop-q-btn:hover{{background:rgba(255,123,0,.1);border-color:rgba(255,123,0,.35);color:#fff;}}
    `;
  }}

  inject();
}})();
</script>
</body>
</html>"""


def render_chatbot() -> None:
    st.title("🤖 AI Research Assistant")

    bot_avatar = os.path.join("static", "bot_icon.png")
    if not os.path.exists(bot_avatar):
        bot_avatar = "🤖"

    if "messages"        not in st.session_state: st.session_state.messages        = [INITIAL_MESSAGE]
    if "active_category" not in st.session_state: st.session_state.active_category = None

    cat_names = list(CATEGORIES.keys())
    cat_data  = {cat: [item["q"] for item in items] for cat, items in CATEGORIES.items()}

    # ── CSS for Streamlit content padding ─────────────────────────────────────
    st.markdown("""
    <style>
    /* Pad content so last message not hidden by fixed bar */
    .main .block-container { padding-bottom: 160px !important; }
    /* Push Streamlit chat_input above our fixed bar */
    [data-testid="stBottom"] { bottom: 72px !important; }
    </style>
    """, unsafe_allow_html=True)

    # ── Category bar rendered in iframe (JS runs fully, injects into parent) ──
    components.html(
        _build_bar_html(cat_names, cat_data),
        height=0,   # invisible iframe; bar is injected into parent document
        scrolling=False,
    )

    # ── Chat history ──────────────────────────────────────────────────────────
    for message in st.session_state.messages:
        avatar = bot_avatar if message["role"] == "assistant" else "👤"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message.get("visual"):
                _render_visual(message["visual"])

    if len(st.session_state.messages) > 1:
        _, btn_col = st.columns([7, 1])
        with btn_col:
            if st.button("🗑️ Clear", key="clear_chat", use_container_width=True):
                st.session_state.messages = [INITIAL_MESSAGE]
                st.session_state.active_category = None
                st.rerun()

    # ── Chat input ────────────────────────────────────────────────────────────
    user_input = st.chat_input("Type your question here…")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        response, visual = _find_answer(user_input)
        st.session_state.messages.append({
            "role": "assistant", "content": response, "visual": visual,
        })
        st.rerun()
