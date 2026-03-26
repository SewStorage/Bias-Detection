# components/overview_tab.py
# Chứa toàn bộ logic của menu "🗂️ Dataset Analytics" từ app.py gốc.
# Nhận df_dashboard từ app.py.

import streamlit as st
import pandas as pd


def render_overview(df_dashboard: pd.DataFrame) -> None:
    """Được gọi từ app.py khi menu == '🗂️ Dataset Analytics'."""

    st.title("🗂️ Dataset Explorer")

    if df_dashboard.empty:
        st.error("Dữ liệu trống.")
        return

    # ── 1. Station filter ─────────────────────────────────────────────────────
    pm25_cols         = [c for c in df_dashboard.columns if c.startswith("pm25_")]
    stations_available = [int(c.split("_")[1]) for c in pm25_cols]
    selected_stations  = st.multiselect(
        "Filter stations", stations_available, default=stations_available
    )

    # ── 2. Date range filter ──────────────────────────────────────────────────
    min_date   = df_dashboard['ts'].min().date()
    max_date   = df_dashboard['ts'].max().date()
    date_range = st.date_input(
        "Date range", [min_date, max_date],
        min_value=min_date, max_value=max_date
    )

    # ── 3. Apply filters ──────────────────────────────────────────────────────
    # Guard: date_input returns a tuple with 1 element if user picks only start
    if len(date_range) < 2:
        st.info("Hãy chọn ngày kết thúc để lọc dữ liệu.")
        return

    df_filtered = df_dashboard.copy()
    start_date  = pd.to_datetime(date_range[0])
    end_date    = pd.to_datetime(date_range[1])
    df_filtered = df_filtered[
        (df_filtered['ts'] >= start_date) & (df_filtered['ts'] <= end_date)
    ]

    selected_cols = ['ts'] + [
        f"pm25_{s}" for s in selected_stations
        if f"pm25_{s}" in df_filtered.columns
    ]

    if len(selected_cols) <= 1:
        st.warning("Không có cột trạm nào phù hợp với lựa chọn - hãy chọn trạm khác.")
        return

    # ── 4. Display ────────────────────────────────────────────────────────────
    st.dataframe(
        df_filtered[selected_cols].reset_index(drop=True),
        use_container_width=True
    )
    st.markdown("---")
    st.markdown("Tổng quan nhanh:")
    st.write(df_filtered[selected_cols].describe())
