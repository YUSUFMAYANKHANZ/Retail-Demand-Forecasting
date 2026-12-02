"""
ui/components.py
----------------
Reusable HTML-escaped UI components for SeasonWise SaaS pages.
"""

import html
import streamlit as st


def render_page_header(title: str, subtitle: str, context_label: str = ""):
    """Renders a clean SaaS page header with optional context pill."""
    t_safe = html.escape(title)
    s_safe = html.escape(subtitle)
    pill_html = ""
    if context_label:
        c_safe = html.escape(context_label)
        pill_html = (
            f'<div class="sw-context-pill">'
            f'<span class="sw-context-dot"></span>{c_safe}'
            f"</div>"
        )
    st.markdown(
        f"""
        <div class="sw-page-header">
            <div>
                <h1 class="sw-page-title">{t_safe}</h1>
                <p class="sw-page-subtitle">{s_safe}</p>
            </div>
            {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", value_color: str = "#172033"):
    """Renders a minimalist SaaS KPI card."""
    l_safe = html.escape(label)
    v_safe = html.escape(value)
    s_safe = html.escape(subtext)
    st.markdown(
        f"""
        <div class="sw-kpi-card">
            <div class="sw-kpi-label">{l_safe}</div>
            <div class="sw-kpi-value" style="color: {value_color};">{v_safe}</div>
            <div class="sw-kpi-sub">{s_safe}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    """Returns a styled status badge span for Healthy / Low Stock / Critical."""
    upper = status.upper()
    if "CRITICAL" in upper or "SHORTAGE" in upper:
        cls = "sw-badge-danger"
    elif "OVERSTOCK" in upper or "EXCESS" in upper or "LOW" in upper:
        cls = "sw-badge-warning"
    elif "OPTIMAL" in upper or "HEALTHY" in upper:
        cls = "sw-badge-success"
    else:
        cls = "sw-badge-neutral"
    return f'<span class="sw-badge {cls}">{html.escape(status)}</span>'
