# pipeline/data_pipeline.py
# Load chỉ những cột cần thiết cho dashboard — không load toàn bộ 37 cột.
# Bao gồm: PM2.5 target + exogenous, + meteorological cho Environmental Context.

import pandas as pd
import streamlit as st
import os

# Tập cột cần thiết cho dashboard (subset có chủ đích):
#   - ts                  : timestamp
#   - pm25_33             : target (Station 33 — Randwick, forecast output)
#   - pm25_39, pm25_206   : exogenous PM2.5 (input features only, không predict)
#   - pm10_33             : particulate context cho Env panel
#   - no2_33              : nitrogen dioxide cho Env panel
#   - ozone_33            : ozone cho Env panel
#   - temp_33             : nhiệt độ cho Env panel
#   - humid_33            : độ ẩm cho Env panel
#   - wsp_33              : wind speed cho Env panel
#   - rain_33             : rainfall cho Env panel
_DASHBOARD_COLS = [
    "ts",
    "pm25_33", "pm25_39", "pm25_206",
    "pm10_33", "no2_33", "ozone_33",
    "temp_33", "humid_33", "wsp_33", "rain_33",
]


@st.cache_data
def load_and_clean_data() -> pd.DataFrame:
    """
    Load và trả về DataFrame với các cột cần thiết cho dashboard.
    Chỉ Station 33 là forecast target; 39 & 206 là exogenous input features.
    """
    file_path = os.path.join("data", "nsw_air_quality_2021_2025_full_True.csv")

    if not os.path.exists(file_path):
        st.error(f"⚠️ Không tìm thấy file dữ liệu tại: {file_path}")
        return pd.DataFrame()

    # Chỉ đọc cột có trong file (tránh lỗi nếu tên cột thay đổi)
    all_cols_in_file = pd.read_csv(file_path, nrows=0).columns.tolist()
    cols_to_load = [c for c in _DASHBOARD_COLS if c in all_cols_in_file]

    df = pd.read_csv(file_path, usecols=cols_to_load, parse_dates=["ts"])
    df = df.sort_values("ts").reset_index(drop=True)

    # Clip PM2.5 âm → 0 (giá trị âm không có nghĩa vật lý)
    for col in ["pm25_33", "pm25_39", "pm25_206"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    return df
