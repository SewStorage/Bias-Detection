# components/chatbot_tab.py
# Chứa toàn bộ logic của menu "🤖 AI Assistant" từ app.py gốc.
# Bao gồm: preset Q&A (16 câu), render_visual(), chat history, chat input.

import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


# ── Hàm render biểu đồ inline trong chat (giữ nguyên từ app.py gốc) ──────────
def _render_visual(visual_key: str) -> None:
    """Render biểu đồ tương ứng với visual_key trong khung chat."""

    if visual_key == "dataset_columns":
        data = {
            "Feature Group": [
                "Timestamp", "PM2.5", "PM10", "NO2", "Ozone",
                "Temperature", "Humidity", "Rainfall", "Wind Speed",
                "Wind Direction", "Hour Encoding", "Day of Week Encoding", "Day of Year Encoding",
            ],
            "Example Columns": [
                "ts",
                "pm25_33, pm25_39, pm25_206",
                "pm10_33, pm10_39, pm10_206",
                "no2_33, no2_39, no2_206",
                "ozone_33, ozone_39, ozone_206",
                "temp_33, temp_39, temp_206",
                "humid_33, humid_39, humid_206",
                "rain_33, rain_39, rain_206",
                "wsp_33, wsp_39, wsp_206",
                "wdr_33_sin, wdr_33_cos",
                "hour_sin, hour_cos",
                "dow_sin, dow_cos",
                "doy_sin, doy_cos",
            ],
            "Meaning": [
                "Timestamp of the observation",
                "Fine particulate matter concentration (main prediction target)",
                "Particulate matter under 10 micrometers",
                "Nitrogen dioxide air pollutant",
                "Ground-level ozone concentration",
                "Air temperature measurement",
                "Relative humidity level",
                "Rainfall amount",
                "Wind speed measurement",
                "Wind direction encoded using sine/cosine",
                "Cyclical encoding for hour of day",
                "Cyclical encoding for day of week",
                "Cyclical encoding for day of year",
            ],
        }
        st.write("### Dataset Feature Explanation")
        st.dataframe(pd.DataFrame(data), use_container_width=True)

    elif visual_key == "model_chart":
        models = ["LSTM", "PatchTST", "XGBoost", "DLinear"]
        mae    = [1.72,   2.10,      1.81,      2.35]
        fig, ax = plt.subplots()
        ax.bar(models, mae)
        ax.set_title("Model Performance Comparison")
        ax.set_ylabel("MAE")
        st.pyplot(fig)
        plt.close(fig)

    elif visual_key == "pm25_distribution":
        try:
            df = pd.read_csv("data/nsw_air_quality_2021_2025_full_True.csv")
            fig, ax = plt.subplots()
            ax.hist(df["pm25_33"].dropna(), bins=50)
            ax.set_title("PM2.5 Distribution (Station 33)")
            ax.set_xlabel("PM2.5")
            ax.set_ylabel("Frequency")
            st.pyplot(fig)
            plt.close(fig)
        except Exception:
            st.warning("Dataset not found.")


# ── Preset Q&A (giữ nguyên toàn bộ 16 câu từ app.py gốc) ────────────────────
QA = [
    {
        "q": "What is the research objective?",
        "a": "Objective: Forecast hourly PM2.5 at Station 33 for horizons 1–24 hours using a history window L = 168 hours.",
    },
    {
        "q": "Where does the data come from and what is the timeframe?",
        "a": "Data source: NSW Air Quality open data (hourly). Timeframe in the paper: 2021–2025.",
    },
    {
        "q": "Which station is targeted and are other stations used as exogenous variables?",
        "a": "Target: Station 33. The pipeline uses exogenous variables from nearby stations (e.g., PM2.5 from stations 39 and 206) and meteorological variables.",
    },
    {
        "q": "Which features are used for forecasting?",
        "a": "Features: PM2.5, PM10, NO2, O3 (from multiple stations), temperature, humidity, rainfall, wind speed/direction, and cyclic time encodings (hour/day) via sin/cos.",
    },
    {
        "q": "What are the main preprocessing steps?",
        "a": (
            "The dataset is cleaned by aligning timestamps, handling missing values, "
            "removing abnormal values, and generating time-based features before training models."
        ),
        "visual": "dataset_columns",
    },
    {
        "q": "How is the data split for training/validation/testing?",
        "a": "Chronological split is used (no shuffling). Typical split in the paper: train 70%, validation 15%, test 15%. Window creation (L=168) happens after the split to avoid leakage.",
    },
    {
        "q": "Which models were compared?",
        "a": "Models compared: Persistence baseline, Linear Regression, XGBoost, DLinear, LSTM, and PatchTST (a transformer patch model).",
    },
    {
        "q": "Which model is best for short-term and long-term horizons?",
        "a": (
            "Deep learning models such as LSTM perform well for short-term forecasting, "
            "while PatchTST performs competitively for longer horizons."
        ),
        "visual": "model_chart",
    },
    {
        "q": "What evaluation metrics are used and any example numbers?",
        "a": "Metrics: MAE, RMSE, R². Example (paper): LSTM H1: MAE≈1.725, RMSE≈2.385, R²≈0.733. PatchTST H24: MAE≈3.119, R²≈0.028 (illustrative).",
    },
    {
        "q": "How do models handle pollution spikes (high PM2.5 events)?",
        "a": "Spike behavior: LSTM had the lowest spike MAE at H1 in the experiments (~3.2 µg/m³). Tree-based methods (XGBoost) were close. Transformer models were less reactive to sharp short spikes at H1 but more stable across longer horizons.",
    },
    {
        "q": "What do residuals say about model reliability?",
        "a": "Residual variance grows with forecast horizon (uncertainty increases). Example: residual std for LSTM increased substantially between H1 and H24, indicating decreasing reliability for longer leads.",
    },
    {
        "q": "What are the main limitations and recommendations?",
        "a": "Limitations: forecasting skill drops with lead time; presence of outliers and right-skewed distribution; models trained on Station 33 require retraining for other sites. Recommendation: retrain or fine-tune models when transferring to new stations and add outlier-robust preprocessing.",
    },
    {
        "q": "How to reproduce results (key hyperparameters)?",
        "a": "Reproducibility hints: use window L=168, StandardScaler fit only on train, example hyperparams — LSTM hidden_size=128; PatchTST patch_len=12, d_model=48; XGBoost n_estimators=300, max_depth=6. Use chronological split and log seed/state.",
    },
    {
        "q": "How to adapt the model to forecast at another station?",
        "a": "To predict another station: collect that station's hourly data and required exogenous variables, run the same preprocessing pipeline, and retrain or fine-tune the model. Directly using Station 33's model is not recommended.",
    },
    {
        "q": "Can the model be used for real-time alerts?",
        "a": "Yes for short-term alerts (1–6 hours) if you implement a streaming pipeline, handle missing data, and schedule regular retraining to maintain performance. Also implement thresholding and conservative rules for alerting.",
    },
    {
        "q": "Show PM2.5 distribution",
        "a": "This chart shows the distribution of PM2.5 concentrations in the dataset.",
        "visual": "pm25_distribution",
    },
]

INITIAL_MESSAGE = {
    "role": "assistant",
    "content": (
        "Hello! I'm the AI Assistant for the Eco-Forecast project. "
        "Ask me about the dataset, models, preprocessing steps, or how to reproduce results."
    ),
}


def _find_answer(prompt: str) -> tuple[str, str | None]:
    """Tìm câu trả lời từ QA list. Trả về (response, visual_key)."""
    p_lower = prompt.strip().lower()

    # 1. Exact match
    for item in QA:
        if p_lower == item["q"].strip().lower():
            return item["a"], item.get("visual")

    # 2. Keyword fallback
    for item in QA:
        keywords = item["q"].lower().split()
        if any(k in p_lower for k in keywords if len(k) > 3):
            return item["a"], item.get("visual")

    # 3. Default fallback
    return (
        "I can explain the forecasting models, dataset, or pipeline. "
        "Try asking about 'LSTM', 'PatchTST', 'XGBoost', 'dataset source', or 'preprocessing steps'.",
        None,
    )


# ── Entry point ───────────────────────────────────────────────────────────────
def render_chatbot() -> None:
    """Được gọi từ app.py khi menu == '🤖 AI Assistant'."""

    st.title("🤖 AI Research Assistant")
    st.markdown("---")

    bot_avatar = os.path.join("static", "bot_icon.png")
    if not os.path.exists(bot_avatar):
        bot_avatar = "🤖"

    # Khởi tạo session state
    if "messages" not in st.session_state:
        st.session_state.messages = [INITIAL_MESSAGE]

    # ── Preset question buttons (3 cột, giữ nguyên layout gốc) ───────────────
    st.markdown(
        "<p style='color:#72767d; font-size:0.9rem; font-weight:bold;'>💡 FREQUENT QUESTIONS (click to ask)</p>",
        unsafe_allow_html=True,
    )
    cols = [st.columns(3) for _ in range((len(QA) + 2) // 3)]
    preset_question = None
    for row_idx, row in enumerate(cols):
        for col_idx, col in enumerate(row):
            idx = row_idx * 3 + col_idx
            if idx < len(QA):
                if col.button(QA[idx]["q"], key=f"preset_{idx}"):
                    preset_question = QA[idx]["q"]

    st.markdown("---")

    # ── Render chat history ───────────────────────────────────────────────────
    for message in st.session_state.messages:
        avatar = bot_avatar if message["role"] == "assistant" else "👤"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])

    # ── Chat input + clear ────────────────────────────────────────────────────
    user_input = st.chat_input("Type your question here...")
    prompt = preset_question or user_input

    if st.button("Clear chat", key="clear_chat"):
        st.session_state.messages = [INITIAL_MESSAGE]
        st.rerun()

    # ── Xử lý prompt ─────────────────────────────────────────────────────────
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        response, visual = _find_answer(prompt)

        with st.chat_message("assistant", avatar=bot_avatar):
            st.write(response)
            if visual:
                _render_visual(visual)

        st.session_state.messages.append({"role": "assistant", "content": response})
