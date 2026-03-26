# Eco-Forecast — PM2.5 Research Dashboard

**Station 33, Sydney · NSW Air Quality · FPT University**

---

## Project Structure

```
Eco-Forecast/
│
├── app.py                      ← Main router (set_page_config, CSS, sidebar, routing)
│
├── components/                 ← Mỗi file = 1 màn hình, export render_*()
│   ├── chatbot_tab.py          ← 🤖 AI Assistant  (preset Q&A + chat)
│   ├── performance_tab.py      ← 📊 Performance Dashboard  (forecast chart + MAE)
│   ├── overview_tab.py         ← 🗂️ Dataset Analytics  (filter + dataframe)
│   └── about_tab.py            ← 👥 About Us  (team + model architectures)
│
├── visuals/
│   └── charts.py               ← Tất cả hàm vẽ biểu đồ (show_pm25_hist, ...)
│
├── pipeline/
│   └── data_pipeline.py        ← load_and_clean_data() với @st.cache_data
│
├── inference/
│   └── model_inference.py      ← load_models(), predict_pm25(), plot_cumulative_mae_advantage()
│
├── data/                       ← nsw_air_quality_2021_2025_full_True.csv
├── models/
|     └── 1h/                   ← models chạy predict 1h {dlinear,linear,lstm_model,patchtst,xgboost}/*.pth,.json
|     └── 3h/                   ← models chạy predict 3h {dlinear3,linear3,lstm_model3,patchtst3,xgboost3}/*.pth,.json
|     └── 6h/                   ← models chạy predict 6h {dlinear6,linear6,lstm_model6,patchtst6,xgboost6}/*.pth,.json
|     └── 12h/                  ← như trên
|     └── 24h/                  ← như trên
├── static/                     ← logo_fpt.png, bot_icon.png
└── notebooks/                  ← EDA, training notebooks
```

---

## Import Map

```
app.py
  ├── pipeline.data_pipeline    → load_and_clean_data()
  ├── components.chatbot_tab    → render_chatbot()
  ├── components.performance_tab→ render_performance(df)
  ├── components.overview_tab   → render_overview(df)
  └── components.about_tab      → render_about()

components/performance_tab.py
  └── inference.model_inference → load_models(), predict_pm25(), plot_cumulative_mae_advantage()

components/chatbot_tab.py
  └── (standalone — không import module nội bộ)

visuals/charts.py
  └── (standalone — import trực tiếp DATA_PATH)
```

---

## Quy tắc khi mở rộng

| Muốn thêm gì | Làm ở đâu |
|---|---|
| Tab / màn hình mới | Tạo `components/new_tab.py`, export `render_new()`, đăng ký trong `app.py` |
| Biểu đồ mới | Thêm hàm vào `visuals/charts.py` |
| Tiền xử lý dữ liệu mới | Thêm hàm vào `pipeline/data_pipeline.py` |
| Model mới | Thêm vào `inference/model_inference.py`, đặt file `.pth` vào `models/{horizon}h/` |
| Câu hỏi chatbot mới | Thêm dict vào list `QA` trong `components/chatbot_tab.py` |

---

## Chạy Dashboard

```bash
cd Eco-Forecast
streamlit run app.py
```

## Models

Đặt model file theo cấu trúc:
```
models/
  1h/lstm_model.pth
  1h/xgboost.pth
  ...
  24h/patchtst.pth
```

---

*Research Project — FPT University HCMC*
