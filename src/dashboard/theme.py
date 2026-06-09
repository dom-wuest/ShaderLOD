"""Dashboard color palette, shared inline styles, and external link bases."""

from __future__ import annotations

# ── UI color palette — change these to retheme the entire dashboard ────────
C_BG = "#f8f9fa"  # header / section chrome background
C_BG_WHITE = "#ffffff"  # card / table backgrounds
C_BG_SUBTLE = "#fafafa"  # accordion inner fill
C_BORDER = "#dee2e6"  # primary border
C_BORDER_LIGHT = "#e5e7eb"  # light card borders
C_TEXT = "#1f2937"  # primary text
C_TEXT_SEC = "#374151"  # secondary text
C_TEXT_MUTED = "#555"  # tertiary text
C_TEXT_FAINT = "#888"  # labels / hints
C_ACCENT = "#2563eb"  # link / accent blue
C_ACCENT_GREEN = "#16a34a"  # speedup / positive
C_HIST_REF = "#a78bfa"  # reference histogram bar color
C_HIST_OPT = "#60a5fa"  # optimized histogram bar color
C_HIST_SPEEDUP = "#16a34a"  # speedup annotation color

_SHADERTOY_BASE = "https://www.shadertoy.com/view"
_WANDB_BASE = "https://wandb.ai"


def _action_button_style(*, accent: str = "#fff") -> dict[str, str]:
    return {
        "display": "inline-flex",
        "alignItems": "center",
        "justifyContent": "center",
        "padding": "6px 10px",
        "border": "1px solid #cfd4dc",
        "borderRadius": "999px",
        "background": accent,
        "fontSize": "12px",
        "fontWeight": "600",
        "color": "#1f2937",
        "cursor": "pointer",
        "textDecoration": "none",
        "lineHeight": "1.2",
    }


# Header chrome styles, toggled by the navigation callbacks.
_BACK_HIDDEN: dict = {
    "display": "none",
    "background": "none",
    "border": "none",
    "fontSize": "20px",
    "cursor": "pointer",
    "color": C_TEXT_SEC,
    "padding": "0 10px 0 0",
    "lineHeight": "1",
    "flexShrink": "0",
}
_BACK_VISIBLE: dict = {
    "display": "inline-flex",
    "alignItems": "center",
    "background": "none",
    "border": "none",
    "fontSize": "20px",
    "cursor": "pointer",
    "color": C_TEXT_SEC,
    "padding": "0 10px 0 0",
    "lineHeight": "1",
    "flexShrink": "0",
}
_HDR_LIST_SHOW: dict = {"display": "flex", "alignItems": "center", "flex": "1"}
_HDR_LIST_HIDE: dict = {"display": "none"}
_HDR_RUN_SHOW: dict = {
    "display": "flex",
    "alignItems": "center",
    "gap": "8px",
    "flex": "1",
    "minWidth": "0",
}
_HDR_RUN_HIDE: dict = {"display": "none"}
_HDR_ACTIONS_SHOW: dict = {
    "display": "flex",
    "alignItems": "center",
    "gap": "6px",
    "flexShrink": "0",
}
