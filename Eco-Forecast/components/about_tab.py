# components/about_tab.py
# Chứa toàn bộ logic của menu "👥 About Us" từ app.py gốc.
# Không cần dữ liệu, không cần tham số.

import streamlit as st


def render_about() -> None:
    """Được gọi từ app.py khi menu == '👥 About Us'."""

    st.markdown(
        "<h1 style='text-align: center; color: white; margin-bottom: 10px;'> About Us & Architecture</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<h1 style='text-align: center; color: white; margin-bottom: 10px;'>🗣️🔥🔥🔥</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center; color: #a3a3a3; margin-bottom: 40px;'>PM2.5 Concentration Forecasting Project</p>",
        unsafe_allow_html=True,
    )

    # ── Instructor card ───────────────────────────────────────────────────────
    st.markdown("""
    <div class="instructor-card">
        <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Supervisor" alt="Supervisor">
        <h2 style="margin: 0; color: #ffffff;">Ms. Lê Võ Minh Thư</h2>
        <p style="color: #ffba59; font-weight: 600; font-size: 1.1rem; margin-top: 5px;">Project Supervisor / Instructor</p>
        <p style="color: #a3a3a3; max-width: 600px; margin: 15px auto 0;">
            Guiding the research team through the complexities of Machine Learning, Time-Series Forecasting, and model deployment.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Team members ──────────────────────────────────────────────────────────
    st.markdown(
        "<h3 style='color: white; margin-top: 30px; margin-bottom: 20px;'>👨‍💻 Project Members</h3>",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown("""
        <div class="team-card">
            <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Kiet" alt="Avatar">
            <h4 style="margin: 0; color: white;">Trần Gia Kiệt</h4>
            <p style="color: #4ade80; font-size: 0.85rem; font-weight: 600; margin-top: 5px;">Data Engineer</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="team-card">
            <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Member2" alt="Avatar">
            <h4 style="margin: 0; color: white;">Lê Phú Cường</h4>
            <p style="color: #4ade80; font-size: 0.85rem; margin-top: 5px;">AI Researcher</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="team-card">
            <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Member3" alt="Avatar">
            <h4 style="margin: 0; color: white;">Châu Trần Mạnh Tiến</h4>
            <p style="color: #4ade80; font-size: 0.85rem; margin-top: 5px;">Frontend / Analyst</p>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="team-card">
            <img src="https://api.dicebear.com/7.x/avataaars/svg?seed=Member4" alt="Avatar">
            <h4 style="margin: 0; color: white;">Hồ Nguyễn Trọng Nghĩa</h4>
            <p style="color: #4ade80; font-size: 0.85rem; margin-top: 5px;">Backend / QA</p>
        </div>
        """, unsafe_allow_html=True)

    # ── Model architectures ───────────────────────────────────────────────────
    st.markdown(
        "<hr style='border: 1px solid rgba(255,255,255,0.05); margin: 40px 0;'>",
        unsafe_allow_html=True,
    )

    # Header row: title + active models badge
    head_col, badge_col = st.columns([3, 1])
    with head_col:
        st.markdown(
            "<h3 style='color: white; margin-bottom: 4px;'>🧠 Model Architectures</h3>",
            unsafe_allow_html=True,
        )
    with badge_col:
        st.markdown("""
        <div style="
            display:flex; align-items:center; justify-content:flex-end;
            gap:8px; margin-top:6px;
        ">
            <div style="
                background:rgba(74,222,128,0.12);
                border:1px solid rgba(74,222,128,0.3);
                border-radius:20px;
                padding:5px 14px;
                display:flex; align-items:center; gap:7px;
            ">
                <span style="
                    display:inline-block; width:8px; height:8px;
                    background:#4ade80; border-radius:50%;
                    box-shadow: 0 0 6px #4ade80;
                "></span>
                <span style="color:#4ade80; font-size:.82rem; font-weight:700;
                             letter-spacing:.04em;">
                    5 / 5 Models Active
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:20px'></div>", unsafe_allow_html=True)
    m1, m2 = st.columns(2)

    with m1:
        st.markdown("""
        <div class="model-box" style="
            background: linear-gradient(135deg, rgba(255,123,0,0.10), rgba(255,180,0,0.06), rgba(30,30,40,0.6));
            border-color: rgba(255,150,0,0.35);
            position: relative;
        ">
            <div style="
                position:absolute; top:12px; right:14px;
                font-size:1.6rem; line-height:1;
                filter: drop-shadow(0 0 6px rgba(255,180,0,0.7));
            ">🥇</div>
            <h4 style="color:#ffd166;">🔵 Long Short-Term Memory (LSTM)
                <span style="font-size:.72rem;font-weight:700;color:#ff7b00;
                      background:rgba(255,123,0,0.18);border-radius:8px;
                      padding:2px 8px;margin-left:8px;vertical-align:middle;">
                    #1 Overall
                </span>
            </h4>
            <p style="color:#a3a3a3; line-height:1.65;">
                A recurrent neural network architecture designed to learn long-range temporal
                dependencies via gated memory cells (input, forget, output gates).
                In this project, a 2-layer stacked LSTM with hidden size 128 and dropout 0.2
                is trained using a 168-hour lookback window. It achieves the best H1 performance
                (<b style="color:#4ade80;">MAE = 1.725, R² = 0.733</b>) and consistently ranks
                first at short horizons, making it the primary benchmark model.
            </p>
            <div style="margin-top:10px; display:flex; gap:8px; flex-wrap:wrap;">
                <span style="background:rgba(88,101,242,0.2);color:#818cf8;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;font-weight:600;">Deep Learning</span>
                <span style="background:rgba(255,180,0,0.2);color:#ffd166;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;font-weight:600;">🥇 Best @ H1</span>
                <span style="background:rgba(255,255,255,0.07);color:#aaa;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;">Recurrent</span>
            </div>
        </div>

        <div class="model-box">
            <h4>🟡 XGBoost</h4>
            <p style="color:#a3a3a3; line-height:1.65;">
                Extreme Gradient Boosting — an ensemble of shallow decision trees trained
                sequentially to correct residual errors. Applied here in a direct multi-output
                fashion: one separate model is trained per forecast horizon. Features include
                lagged PM2.5 values, meteorological inputs from all three stations, and
                cyclical time encodings (hour, day-of-week, day-of-year).
                H1 results: <b style="color:#fbbf24;">MAE = 1.819, R² = 0.646</b>.
            </p>
            <div style="margin-top:10px; display:flex; gap:8px; flex-wrap:wrap;">
                <span style="background:rgba(251,191,36,0.15);color:#fbbf24;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;font-weight:600;">Gradient Boosting</span>
                <span style="background:rgba(255,255,255,0.07);color:#aaa;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;">Tabular</span>
                <span style="background:rgba(255,255,255,0.07);color:#aaa;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;">Direct Strategy</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown("""
        <div class="model-box">
            <h4>🩷 PatchTST</h4>
            <p style="color:#a3a3a3; line-height:1.65;">
                A Transformer-based model that segments the input time series into fixed-size
                patches (patch length 16, stride 8) before feeding them into a standard
                Transformer encoder. Patching reduces sequence length and helps the model
                capture local temporal patterns efficiently. Despite moderate H1 accuracy
                (<b style="color:#f472b6;">MAE = 2.316, R² = 0.486</b>), PatchTST shows
                the <b>best stability at H24</b> (R² = 0.028) — the only model maintaining
                a positive R² at the longest horizon.
            </p>
            <div style="margin-top:10px; display:flex; gap:8px; flex-wrap:wrap;">
                <span style="background:rgba(236,72,153,0.15);color:#f472b6;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;font-weight:600;">Transformer</span>
                <span style="background:rgba(74,222,128,0.15);color:#4ade80;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;font-weight:600;">Best @ H24</span>
                <span style="background:rgba(255,255,255,0.07);color:#aaa;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;">Patching</span>
            </div>
        </div>

        <div class="model-box">
            <h4>🟢 DLinear &amp; ⚪ Linear</h4>
            <p style="color:#a3a3a3; line-height:1.65;">
                Two lightweight baselines that challenge the assumption that complex models
                are always better. <b style="color:#43b581;">DLinear</b> decomposes the
                input into trend and remainder components using a moving average, then
                applies a separate linear layer to each. <b style="color:#e2e8f0;">Linear</b>
                is a single fully-connected layer applied directly to the flattened input.
                Both models are trained end-to-end with the same lookback window.
                At H1, DLinear achieves MAE = 2.049 (R² = 0.651) and Linear MAE = 2.099
                (R² = 0.638) — competitive with deeper models at short horizons, but
                degrade significantly beyond H6.
            </p>
            <div style="margin-top:10px; display:flex; gap:8px; flex-wrap:wrap;">
                <span style="background:rgba(67,181,129,0.15);color:#43b581;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;font-weight:600;">DLinear</span>
                <span style="background:rgba(226,232,240,0.12);color:#e2e8f0;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;font-weight:600;">Linear</span>
                <span style="background:rgba(255,255,255,0.07);color:#aaa;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;">Decomposition</span>
                <span style="background:rgba(255,255,255,0.07);color:#aaa;padding:2px 9px;
                      border-radius:10px;font-size:.72rem;">Lightweight</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── GitHub ────────────────────────────────────────────────────────────────
    st.markdown(
        "<hr style='border: 1px solid rgba(255,255,255,0.05); margin: 40px 0;'>",
        unsafe_allow_html=True,
    )
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, rgba(36,41,47,0.95), rgba(13,17,23,0.98));
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 28px 36px;
        display: flex;
        align-items: center;
        gap: 24px;
        margin-bottom: 20px;
    ">
        <div style="font-size:2.8rem; flex-shrink:0;">🐙</div>
        <div>
            <div style="font-size:1.1rem;font-weight:700;color:#fff;margin-bottom:6px;">
                Source Code — GitHub
            </div>
            <div style="font-size:.82rem;color:#888;line-height:1.6;margin-bottom:12px;">
                The full codebase — data pipeline, model training scripts, and this dashboard —
                is publicly available on GitHub. Clone the repo, open an issue, or ⭐ star
                the project to follow updates.
            </div>
            <a href="https://github.com/YappingBurger-ai/Eco-Forecast" target="_blank"
               style="
                   display:inline-block;
                   background:#238636;
                   color:#fff;
                   text-decoration:none;
                   padding:8px 20px;
                   border-radius:8px;
                   font-size:.84rem;
                   font-weight:600;
                   letter-spacing:.02em;
               ">
                ⭐ &nbsp;YappingBurger-ai / Eco-Forecast
            </a>
        </div>
    </div>
    """, unsafe_allow_html=True)
