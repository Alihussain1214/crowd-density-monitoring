"""CROWDVISION dark navy CCTV Command Center styling & HTML component helpers."""

from __future__ import annotations

import html

LEVEL_COLORS = {
    "Low": "#22c55e",
    "Medium": "#eab308",
    "High": "#f97316",
    "Critical": "#ef4444",
    "N/A": "#64748b",
}

COMMAND_CENTER_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

    /* Hide default Streamlit chrome & sidebar clutter */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: transparent;
        height: 0.4rem;
    }
    [data-testid="collapsedControl"],
    section[data-testid="stSidebar"] {
        display: none !important;
    }

    /* Deep navy command-center canvas */
    .stApp {
        background-color: #070d19;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .block-container {
        padding-top: 1.0rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1440px !important;
    }

    h1, h2, h3, h4 {
        color: #f8fafc !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.015em;
    }

    /* Top Command Bar */
    .cv-topbar {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.85rem 1.25rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 0.65rem;
        flex-wrap: wrap;
    }
    .cv-brand-group {
        display: flex;
        align-items: center;
        gap: 0.9rem;
    }
    .cv-logo-box {
        width: 44px;
        height: 44px;
        background-color: #0b1629;
        border: 1px solid #0ea5e9;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .cv-brand-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #22d3ee;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        line-height: 1;
        margin-bottom: 0.18rem;
    }
    .cv-heading {
        font-size: 1.28rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
        margin: 0;
    }
    .cv-subtitle {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.12rem;
    }
    .cv-status-group {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .cv-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background-color: #0b1220;
        border: 1px solid #1e293b;
        border-radius: 999px;
        padding: 0.32rem 0.78rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        font-weight: 600;
        color: #cbd5e1;
        letter-spacing: 0.04em;
    }
    .cv-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Horizontal Top Navigation Bar (styled Streamlit radio) */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.32rem;
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 0.25rem;
        margin-bottom: 0.85rem;
        width: 100%;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        flex: 1 1 auto;
        justify-content: center;
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 0.5rem 0.85rem !important;
        margin: 0 !important;
        cursor: pointer;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
        background-color: #162033;
        border-color: #334155;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
        margin: 0 !important;
        white-space: nowrap;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background-color: #0c233a !important;
        border: 1px solid #06b6d4 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
        color: #22d3ee !important;
    }

    /* Section Header Bar */
    .cv-section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.25rem 0 0.15rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .cv-section-bar {
        width: 3px;
        height: 16px;
        background-color: #06b6d4;
        border-radius: 2px;
        display: inline-block;
    }
    .cv-section-desc {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 0.75rem;
    }

    /* KPI Telemetry Cards */
    .cv-kpi {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.85rem 1.0rem;
        margin-bottom: 0.65rem;
        height: 100%;
    }
    .cv-kpi-label {
        font-size: 0.69rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
    }
    .cv-kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.42rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .cv-kpi-sub {
        font-size: 0.72rem;
        color: #64748b;
        margin-top: 0.28rem;
    }

    /* Generic Navy Card / Panel */
    .cv-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .cv-card-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 0.4rem;
    }

    /* Selectable Processing Mode Cards */
    .cv-mode-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 1rem 1.05rem;
        min-height: 158px;
        margin-bottom: 0.45rem;
    }
    .cv-mode-card.active {
        background-color: #0c1f35;
        border: 1.5px solid #06b6d4;
    }
    .cv-mode-icon {
        font-size: 1.35rem;
        margin-bottom: 0.35rem;
    }
    .cv-mode-name {
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.15rem;
    }
    .cv-mode-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        color: #38bdf8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.45rem;
    }
    .cv-mode-desc {
        font-size: 0.78rem;
        color: #94a3b8;
        line-height: 1.4;
    }

    /* Status badge */
    .cv-badge {
        display: inline-block;
        padding: 0.16rem 0.56rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }

    /* Activity rows */
    .cv-activity-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.52rem 0.25rem;
        border-bottom: 1px solid #1e293b;
        font-size: 0.82rem;
    }
    .cv-activity-row:last-child {
        border-bottom: none;
    }

    /* Upload panel styling */
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #0f172a !important;
        border: 1.5px dashed #0ea5e9 !important;
        border-radius: 10px !important;
        padding: 1.25rem !important;
    }
    section[data-testid="stFileUploaderDropzone"]:hover {
        background-color: #132038 !important;
        border-color: #22d3ee !important;
    }

    /* Buttons */
    .stButton > button[kind="primary"] {
        background-color: #0284c7 !important;
        color: #f8fafc !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        letter-spacing: 0.03em;
        padding: 0.6rem 1.25rem !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #0369a1 !important;
        border-color: #22d3ee !important;
    }
    .stButton > button[kind="secondary"] {
        background-color: #0f172a !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #162033 !important;
        border-color: #06b6d4 !important;
        color: #22d3ee !important;
    }
    .stDownloadButton > button {
        background-color: #0f172a !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stDownloadButton > button:hover {
        border-color: #06b6d4 !important;
        color: #22d3ee !important;
    }

    /* Tables / Expanders */
    div[data-testid="stExpander"] {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
    }
</style>
"""

LOGO_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="12" cy="12" r="9" stroke="#22d3ee" stroke-width="1.8" stroke-opacity="0.9"/>'
    '<circle cx="12" cy="12" r="4.5" stroke="#38bdf8" stroke-width="1.6"/>'
    '<circle cx="12" cy="12" r="1.8" fill="#22d3ee"/>'
    '<line x1="12" y1="1.5" x2="12" y2="5" stroke="#38bdf8" stroke-width="1.6"/>'
    '<line x1="12" y1="19" x2="12" y2="22.5" stroke="#38bdf8" stroke-width="1.6"/>'
    '<line x1="1.5" y1="12" x2="5" y2="12" stroke="#38bdf8" stroke-width="1.6"/>'
    '<line x1="19" y1="12" x2="22.5" y2="12" stroke="#38bdf8" stroke-width="1.6"/>'
    '</svg>'
)


def render_top_bar(system_online: bool, proc_status_label: str, proc_color: str = "#38bdf8") -> str:
    sys_color = "#22c55e" if system_online else "#f97316"
    sys_text = "SYSTEMS ONLINE" if system_online else "PARTIAL READY"
    return (
        '<div class="cv-topbar">'
        '  <div class="cv-brand-group">'
        f'    <div class="cv-logo-box">{LOGO_SVG}</div>'
        '    <div>'
        '      <div class="cv-brand-tag">CROWDVISION // COMMAND CENTER</div>'
        '      <div class="cv-heading">Crowd Density Monitoring System</div>'
        '      <div class="cv-subtitle">AI-Powered Crowd Analytics &amp; Hybrid Parallel Processing</div>'
        '    </div>'
        '  </div>'
        '  <div class="cv-status-group">'
        f'    <span class="cv-pill"><span class="cv-dot" style="background:{sys_color};"></span>{sys_text}</span>'
        f'    <span class="cv-pill"><span class="cv-dot" style="background:{proc_color};"></span>{html.escape(proc_status_label)}</span>'
        '  </div>'
        '</div>'
    )


def render_section_header(title: str, description: str = "") -> str:
    desc_html = f'<div class="cv-section-desc">{html.escape(description)}</div>' if description else ""
    return (
        f'<div class="cv-section-title"><span class="cv-section-bar"></span>{html.escape(title)}</div>'
        f"{desc_html}"
    )


def render_kpi_card(label: str, value: str, subtext: str = "", accent: str = "#f8fafc") -> str:
    sub_html = f'<div class="cv-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    return (
        '<div class="cv-kpi">'
        f'<div class="cv-kpi-label">{html.escape(label)}</div>'
        f'<div class="cv-kpi-value" style="color:{accent};">{html.escape(value)}</div>'
        f"{sub_html}"
        "</div>"
    )


def render_status_badge(level: str) -> str:
    color = LEVEL_COLORS.get(level, "#64748b")
    bg = f"{color}20"
    border = f"{color}66"
    return (
        f'<span class="cv-badge" style="color:{color};background:{bg};'
        f'border:1px solid {border};">{html.escape(level)}</span>'
    )


def render_mode_card(
    icon: str,
    name: str,
    tag: str,
    description: str,
    ready: bool,
    active: bool,
) -> str:
    cls = "cv-mode-card active" if active else "cv-mode-card"
    badge = render_status_badge("Low" if ready else "High")
    badge_txt = (
        '<span class="cv-badge" style="color:#22c55e;background:#22c55e20;border:1px solid #22c55e66;">READY</span>'
        if ready
        else '<span class="cv-badge" style="color:#f97316;background:#f9731620;border:1px solid #f9731666;">BUILD NEEDED</span>'
    )
    sel_txt = (
        ' &nbsp;<span class="cv-badge" style="color:#22d3ee;background:#06b6d422;border:1px solid #06b6d488;">SELECTED</span>'
        if active
        else ""
    )
    _ = badge
    return (
        f'<div class="{cls}">'
        f'  <div class="cv-mode-icon">{icon}</div>'
        f'  <div class="cv-mode-name">{html.escape(name)}</div>'
        f'  <div class="cv-mode-tag">{html.escape(tag)}</div>'
        f'  <div class="cv-mode-desc">{html.escape(description)}</div>'
        f'  <div style="margin-top:0.65rem;">{badge_txt}{sel_txt}</div>'
        '</div>'
    )


def apply_plotly_dark_layout(fig, title: str = "", xaxis_title: str = "", yaxis_title: str = ""):
    fig.update_layout(
        title=dict(text=title, font=dict(color="#f8fafc", size=13, family="Inter")),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#091120",
        font=dict(color="#cbd5e1", size=11, family="Inter"),
        xaxis=dict(title=xaxis_title, gridcolor="#1e293b", zerolinecolor="#334155"),
        yaxis=dict(title=yaxis_title, gridcolor="#1e293b", zerolinecolor="#334155"),
        legend=dict(
            bgcolor="rgba(15,23,42,0.88)",
            bordercolor="#1e293b",
            borderwidth=1,
            font=dict(size=10),
        ),
        margin=dict(l=46, r=18, t=42, b=46),
    )
    return fig
