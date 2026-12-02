"""
ui/theme.py
-----------
Global SaaS Design System for SeasonWise – Retail Intelligence.
Defines exact palette tokens, Inter typography, dark navy sidebar styling,
light main canvas, responsive rules, and Plotly chart theme helpers.
"""

import streamlit as st

PALETTE = {
    "bg_primary": "#F5F7F9",
    "sidebar_bg": "#101827",
    "sidebar_surface": "#1D2A3B",
    "text_primary": "#172033",
    "text_secondary": "#758195",
    "accent": "#258C83",
    "accent_hover": "#1D746D",
    "border": "#E3E8EE",
    "card_bg": "#FFFFFF",
    "success": "#23866F",
    "warning": "#D99A35",
    "danger": "#D65C5C",
    "slate_line": "#64748B",
}

SAAS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

.stApp {
    background-color: #F5F7F9;
    color: #172033;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    padding-left: 2.25rem;
    padding-right: 2.25rem;
    max-width: 1440px;
}

/* Dark Navy Sidebar */
section[data-testid="stSidebar"] {
    background-color: #101827 !important;
    border-right: 1px solid #1D2A3B;
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small {
    color: #94A3B8 !important;
}

section[data-testid="stSidebar"] hr {
    border-color: #1D2A3B !important;
    margin: 0.9rem 0;
}

/* Sidebar Navigation Radio Styling */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 4px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background-color: transparent;
    border-radius: 8px;
    padding: 8px 12px !important;
    margin: 0 !important;
    border-left: 3px solid transparent;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: #1D2A3B;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: #1D2A3B;
    border-left: 3px solid #258C83;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Hide radio circle dot in sidebar nav */
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
    display: none;
}

/* Sidebar inputs & buttons */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] input {
    background-color: #1D2A3B !important;
    border-color: #2D3E55 !important;
    color: #F8FAFC !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] .stButton > button {
    background-color: #1D2A3B;
    color: #F8FAFC;
    border: 1px solid #2D3E55;
    border-radius: 8px;
    font-weight: 500;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #258C83;
    border-color: #258C83;
    color: #FFFFFF;
}

/* Main Area Typography & Labels */
.main h1, .main h2, .main h3, .main h4,
label, .stTextInput label, .stSelectbox label, .stNumberInput label, .stSlider label, .stMultiSelect label {
    color: #172033 !important;
}

/* Page Header */
.sw-page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 16px;
    margin-bottom: 20px;
    border-bottom: 1px solid #E3E8EE;
}

.sw-page-title {
    font-size: 28px;
    font-weight: 600;
    color: #172033;
    line-height: 1.25;
    margin: 0;
    letter-spacing: -0.02em;
}

.sw-page-subtitle {
    font-size: 14px;
    font-weight: 400;
    color: #758195;
    margin: 4px 0 0 0;
}

.sw-context-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: #FFFFFF;
    border: 1px solid #E3E8EE;
    color: #172033;
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    font-weight: 500;
}

.sw-context-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #258C83;
    display: inline-block;
}

/* Section Heading */
.sw-section-title {
    font-size: 19px;
    font-weight: 600;
    color: #172033;
    margin: 8px 0 12px 0;
    letter-spacing: -0.01em;
}

/* KPI Card */
.sw-kpi-card {
    background-color: #FFFFFF;
    border: 1px solid #E3E8EE;
    border-radius: 10px;
    padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(23, 32, 51, 0.03);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
    height: 100%;
}

.sw-kpi-card:hover {
    border-color: #CBD5E1;
    box-shadow: 0 4px 12px rgba(23, 32, 51, 0.05);
}

.sw-kpi-label {
    font-size: 12px;
    font-weight: 600;
    color: #758195;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 6px;
}

.sw-kpi-value {
    font-size: 28px;
    font-weight: 600;
    color: #172033;
    line-height: 1.2;
    margin: 0;
}

.sw-kpi-sub {
    font-size: 12.5px;
    color: #758195;
    margin-top: 6px;
}

/* Surface Panel */
.sw-panel {
    background-color: #FFFFFF;
    border: 1px solid #E3E8EE;
    border-radius: 10px;
    padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(23, 32, 51, 0.03);
}

/* Status Badges */
.sw-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
.sw-badge-success { background-color: #E6F4F1; color: #23866F; border: 1px solid #BFE3DA; }
.sw-badge-warning { background-color: #FDF5E6; color: #B47818; border: 1px solid #F5DFB5; }
.sw-badge-danger  { background-color: #FCEAEA; color: #C14242; border: 1px solid #F3C4C4; }
.sw-badge-neutral { background-color: #EEF2F6; color: #475569; border: 1px solid #DCE3EC; }

/* Main Buttons */
.main .stButton > button[kind="primary"] {
    background-color: #258C83 !important;
    border-color: #258C83 !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}
.main .stButton > button[kind="primary"]:hover {
    background-color: #1D746D !important;
    border-color: #1D746D !important;
}
.main .stButton > button,
.main .stDownloadButton > button {
    border-radius: 8px !important;
    border: 1px solid #E3E8EE !important;
    font-weight: 500 !important;
}

/* Inputs, Selectboxes, Expanders, Dataframes */
.main div[data-baseweb="select"] > div,
.main input,
.main textarea {
    border-radius: 8px !important;
    border-color: #E3E8EE !important;
}

.main div[data-baseweb="select"] > div:focus-within,
.main input:focus {
    border-color: #258C83 !important;
    box-shadow: 0 0 0 1px #258C83 !important;
}

div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E8EE !important;
    border-radius: 10px !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E3E8EE;
    border-radius: 10px;
    overflow: hidden;
}

/* Brand Mark in Sidebar */
.sw-brand {
    padding: 4px 4px 10px 4px;
}
.sw-brand-name {
    font-size: 20px;
    font-weight: 700;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    margin: 0;
}
.sw-brand-accent {
    color: #258C83 !important;
}
.sw-brand-sub {
    font-size: 12px;
    color: #94A3B8 !important;
    margin: 2px 0 0 0;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
    }
    .sw-page-title {
        font-size: 22px;
    }
    .sw-kpi-value {
        font-size: 22px;
    }
}
</style>
"""


def inject_saas_theme():
    """Injects the SeasonWise SaaS CSS into the Streamlit app."""
    st.markdown(SAAS_CSS, unsafe_allow_html=True)


def apply_plotly_theme(fig, title: str = "", height: int = 380):
    """Applies a restrained, consistent SaaS analytics style to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#172033", family="Inter, sans-serif")) if title else None,
        font=dict(family="Inter, sans-serif", size=12, color="#475569"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=16, r=16, t=44 if title else 24, b=16),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12, color="#475569"),
        ),
        xaxis=dict(
            showgrid=False,
            linecolor="#E3E8EE",
            tickfont=dict(color="#758195"),
            title_font=dict(color="#475569", size=12),
        ),
        yaxis=dict(
            gridcolor="#F1F5F9",
            zerolinecolor="#E3E8EE",
            tickfont=dict(color="#758195"),
            title_font=dict(color="#475569", size=12),
        ),
    )
    return fig
