# app.py — Main router cho Eco-Forecast Dashboard

import streamlit as st
import os
import base64

# ── 1. PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Eco-Forecast AI", layout="wide")

# ── 2. ROUTING — đọc query param TRƯỚC KHI render ────────────────────────────
_NAV_MAP = {
    "ai":    "🤖 AI Assistant",
    "perf":  "📊 Performance Dashboard",
    "data":  "🗂️ Dataset Analytics",
    "about": "👥 About Us",
}
if "menu" not in st.session_state:
    st.session_state.menu = "🤖 AI Assistant"

_p = st.query_params
if "nav" in _p and _p["nav"] in _NAV_MAP:
    st.session_state.menu = _NAV_MAP[_p["nav"]]
    st.query_params.clear()
    st.rerun()

active = st.session_state.menu

# ── 3. LOGO → base64 ──────────────────────────────────────────────────────────
def _img_to_b64(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return ""

logo_b64  = _img_to_b64(os.path.join("static", "logo_fpt.png"))
logo_html = (
    f'<img src="data:image/png;base64,{logo_b64}" class="nav-logo" alt="logo">'
    if logo_b64 else
    '<div class="nav-logo-fallback">&#127807;</div>'
)

# ── 4. BUILD NAV LINKS HTML ────────────────────────────────────────────────────
_NAV_ITEMS = [
    ("🤖 AI Assistant",          "ai",    "🤖&nbsp;Ai Assistant"),
    ("📊 Performance Dashboard",  "perf",  "📊&nbsp;Performance"),
    ("🗂️ Dataset Analytics",     "data",  "🗂️&nbsp;Dataset Analytics"),
    ("👥 About Us",               "about", "👥&nbsp;About Us"),
]

_links = ""
for key, param, label in _NAV_ITEMS:
    cls = "nav-link active" if active == key else "nav-link"
    _links += f'<a class="{cls}" href="?nav={param}" target="_self">{label}</a>'

NAV_H = 86

# ── 5. CSS ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif !important;
        background-color: #0a0a0a !important;
    }}

    /* Ẩn toàn bộ chrome Streamlit */
    #MainMenu                        {{ display: none !important; }}
    footer                           {{ display: none !important; }}
    header[data-testid="stHeader"]   {{ display: none !important; }}
    [data-testid="stSidebar"]        {{ display: none !important; }}
    [data-testid="collapsedControl"] {{ display: none !important; }}
    [data-testid="stToolbar"]        {{ display: none !important; }}
    [data-testid="stDecoration"]     {{ display: none !important; }}
    [data-testid="stStatusWidget"]   {{ display: none !important; }}

    /* Content bù cho fixed nav */
    [data-testid="stAppViewContainer"] > .main {{
        padding-top: 0 !important;
        background: radial-gradient(circle at 50% 0%, rgba(255,123,0,0.05) 0%, #0a0a0a 60%);
    }}
    .block-container {{
        padding-top: {NAV_H + 20}px !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
        max-width: 100% !important;
    }}

    /* Scrollbar */
    ::-webkit-scrollbar       {{ width: 6px; height: 6px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: rgba(255,123,0,0.2); border-radius: 10px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: rgba(255,123,0,0.5); }}

    /* ── FIXED TOP NAV ── */
    .topnav {{
        position: fixed;
        top: 0; left: 0; right: 0;
        height: {NAV_H}px;
        z-index: 99999;
        display: flex;
        align-items: center;
        padding: 0 28px;
        background: rgba(10,10,10,0.97);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-bottom: 1px solid rgba(255,255,255,0.07);
    }}

    /* Brand */
    .nav-brand {{
        display: flex;
        align-items: center;
        gap: 14px;
        margin-right: 32px;
        flex-shrink: 0;
    }}
    .nav-logo {{
        width: 54px; height: 54px;
        border-radius: 11px;
        object-fit: cover;
    }}
    .nav-logo-fallback {{
        width: 54px; height: 54px;
        border-radius: 11px;
        background: rgba(255,123,0,0.15);
        display: flex; align-items: center; justify-content: center;
        font-size: 1.6rem;
    }}
    .nav-brand-text {{
        display: flex;
        flex-direction: column;
        gap: 5px;
    }}
    .nav-title {{
        font-size: 1.35rem;
        font-weight: 800;
        color: #ff7b00;
        line-height: 1;
        white-space: nowrap;
        letter-spacing: -0.01em;
    }}
    .nav-badge {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(34,197,94,0.12);
        border: 1px solid rgba(34,197,94,0.3);
        border-radius: 99px;
        padding: 2px 9px;
        font-size: 0.7rem;
        font-weight: 600;
        color: #4ade80;
        width: fit-content;
    }}
    .nav-badge-dot {{
        width: 6px; height: 6px;
        border-radius: 50%;
        background: #4ade80;
        animation: pulse-dot 2s infinite;
        flex-shrink: 0;
    }}
    @keyframes pulse-dot {{
        0%, 100% {{ opacity: 1; }}
        50%       {{ opacity: 0.4; }}
    }}

    /* Nav links */
    .nav-links {{
        display: flex;
        align-items: stretch;
        height: 100%;
        gap: 2px;
        flex: 1;
    }}
    .nav-link {{
        display: inline-flex;
        align-items: center;
        padding: 0 24px;
        height: 100%;
        font-size: 1.02rem;
        font-weight: 500;
        color: #a3a3a3;
        text-decoration: none !important;
        border-bottom: 3px solid transparent;
        border-top: 3px solid transparent;
        transition: color 0.18s ease, background 0.18s ease, border-color 0.18s ease;
        white-space: nowrap;
        box-sizing: border-box;
    }}
    .nav-link:hover {{
        color: #ffffff;
        background: rgba(255,255,255,0.05);
        text-decoration: none !important;
    }}
    .nav-link.active {{
        color: #ff7b00 !important;
        background: rgba(255,123,0,0.08);
        border-bottom: 3px solid #ff7b00;
        font-weight: 600;
        text-decoration: none !important;
    }}

    /* Page title */
    h1 {{
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        margin-bottom: 0.5rem !important;
    }}

    /* Component cards */
    .instructor-card {{
        background: linear-gradient(145deg, rgba(255,123,0,0.15) 0%, rgba(20,20,20,0.8) 100%);
        border: 1px solid rgba(255,123,0,0.4);
        border-radius: 16px; padding: 30px; text-align: center;
        margin-bottom: 40px; box-shadow: 0 10px 30px rgba(255,123,0,0.05);
    }}
    .instructor-card img {{ border-radius: 50%; width: 120px; margin-bottom: 15px; border: 3px solid rgba(255,123,0,0.3); }}
    .team-card {{ background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 16px; padding: 25px 15px; text-align: center; transition: all 0.3s ease; margin-bottom: 20px; }}
    .team-card:hover {{ transform: translateY(-5px); border-color: rgba(255,123,0,0.4); box-shadow: 0 10px 20px rgba(0,0,0,0.3); background: rgba(255,123,0,0.02); }}
    .team-card img {{ width: 90px; border-radius: 50%; margin-bottom: 12px; }}
    .model-box {{ background: rgba(20,20,20,0.6); border-left: 4px solid #ff7b00; border-radius: 8px; padding: 20px; margin-bottom: 16px; border-top: 1px solid rgba(255,255,255,0.03); border-right: 1px solid rgba(255,255,255,0.03); border-bottom: 1px solid rgba(255,255,255,0.03); transition: all 0.3s ease; }}
    .model-box:hover {{ background: rgba(255,123,0,0.05); transform: translateX(5px); border-right: 1px solid rgba(255,123,0,0.2); }}
    .model-box h4 {{ margin: 0 0 8px 0; color: #ffffff; font-size: 1.1rem; }}
    .model-box p {{ margin: 0; color: #a3a3a3; font-size: 0.9rem; line-height: 1.5; }}
</style>
""", unsafe_allow_html=True)

# ── 6. RENDER NAV (pure HTML) ──────────────────────────────────────────────────
st.markdown(f"""
<div class="topnav">
    <div class="nav-brand">
        {logo_html}
        <div class="nav-brand-text">
            <span class="nav-title">Eco Forecast</span>
            <span class="nav-badge">
                <span class="nav-badge-dot"></span>Online
            </span>
        </div>
    </div>
    <nav class="nav-links">{_links}</nav>
</div>
""", unsafe_allow_html=True)

# ── 7. LOAD DATA ───────────────────────────────────────────────────────────────
from pipeline.data_pipeline import load_and_clean_data
df_dashboard = load_and_clean_data()

# ── 8. IMPORT COMPONENTS ───────────────────────────────────────────────────────
from components.chatbot_tab     import render_chatbot
from components.performance_tab import render_performance
from components.overview_tab    import render_overview
from components.about_tab       import render_about

# ── 9. ROUTER ──────────────────────────────────────────────────────────────────
if active == "🤖 AI Assistant":
    render_chatbot()
elif active == "📊 Performance Dashboard":
    render_performance(df_dashboard)
elif active == "🗂️ Dataset Analytics":
    render_overview(df_dashboard)
elif active == "👥 About Us":
    render_about()
