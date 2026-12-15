"""Colours, Plotly template and small layout components shared by every page."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
from dash import dcc, html

# ---- palette (validated reference palette, light mode) -------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]

INK, INK2, GRID, AXIS, SURFACE, PAGE = "#141a26", "#5b6475", "#edf0f4", "#c2c7d0", "#ffffff", "#f4f6fa"
NEUTRAL = "#b9bec7"          # de-emphasised marks
MID_GRAY = "#efefef"         # diverging midpoint

STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}

# Meaning-bound colours used across the whole app
SHORT_C, LONG_C = BLUE, ORANGE                      # under 6 days / 6+ days
FAC_COLORS = dict(zip("ABCDE", [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]))
UP_C, DOWN_C = RED, BLUE                            # pushes stay longer / shorter
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0, BLUE], [0.5, MID_GRAY], [1, RED]]

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

_axis = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True,
             tickfont=dict(color=INK2, size=11), title=dict(font=dict(color=INK2, size=12), standoff=8))
pio.templates["los"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=12, color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=CATEGORICAL,
    margin=dict(l=8, r=12, t=10, b=8),
    xaxis=dict(_axis, showline=True, showgrid=False),
    yaxis=dict(_axis, showline=False, showgrid=True),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                font=dict(color=INK2, size=11), bgcolor="rgba(0,0,0,0)", title=dict(text="")),
    hoverlabel=dict(bgcolor="white", bordercolor="#dfe3ea", font=dict(family=FONT, color=INK, size=12)),
    bargap=0.28, barcornerradius=4,
    coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=10, tickfont=dict(color=INK2, size=11))),
))
pio.templates.default = "plotly_white+los"

GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}


def fig_base(height=300, **layout) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(height=height, **layout)
    return fig


def graph(id_, height=300, figure=None, **kw):
    return dcc.Graph(id=id_, figure=figure if figure is not None else fig_base(height),
                     config=GRAPH_CONFIG, style={"height": f"{height}px"}, **kw)


def empty_fig(msg="No data for this selection", height=300):
    fig = fig_base(height)
    fig.add_annotation(text=msg, showarrow=False, font=dict(color=INK2, size=13), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


# ---- layout components ----------------------------------------------------------------------------
def page_header(title, subtitle, right=None, icon=None):
    heading = ([html.I(className=f"bi {icon} page-icon")] if icon else []) + [title]
    return html.Div(className="page-header", children=[
        html.Div([html.H1(heading), html.P(subtitle, className="page-subtitle")]),
        html.Div(right, className="page-header-right") if right is not None else None,
    ])


def kpi(label, value, sub=None, icon=None, id_=None, tone=None):
    """Stat tile. value/sub can be updated through ids f'{id_}-value' and f'{id_}-sub'."""
    vid = {"id": f"{id_}-value"} if id_ else {}
    sid = {"id": f"{id_}-sub"} if id_ else {}
    return html.Div(className=f"kpi {('kpi-' + tone) if tone else ''}", children=[
        html.Div(className="kpi-top", children=[
            html.Div([html.I(className=f"bi {icon}")] if icon else [], className="kpi-icon"),
            html.Div(label, className="kpi-label")]),
        html.Div(value, className="kpi-value", **vid),
        html.Div(sub or "", className="kpi-sub", **sid),
    ])


def card(children, title=None, subtitle=None, right=None, className="", body_class=""):
    head = None
    if title or right:
        head = html.Div(className="card-head", children=[
            html.Div([html.H3(title, className="card-title") if title else None,
                      html.P(subtitle, className="card-subtitle") if subtitle else None]),
            html.Div(right, className="card-head-right") if right is not None else None,
        ])
    return html.Div(className=f"panel {className}", children=[head, html.Div(children, className=f"panel-body {body_class}")])


def status_badge(label, tone, icon):
    return html.Span([html.I(className=f"bi {icon}"), label], className=f"status status-{tone}")


def insight(icon, title, text, tone="info"):
    return html.Div(className=f"insight insight-{tone}", children=[
        html.I(className=f"bi {icon} insight-icon"),
        html.Div([html.Div(title, className="insight-title"), html.Div(text, className="insight-text")]),
    ])


def field(label, control, hint=None):
    return html.Div(className="field", children=[
        html.Label(label, className="field-label"), control,
        html.Div(hint, className="field-hint") if hint else None,
    ])


def fmt_money(v, digits=1):
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1e6:
        return f"{sign}${v / 1e6:,.{digits}f}M"
    if v >= 1e3:
        return f"{sign}${v / 1e3:,.0f}K"
    return f"{sign}${v:,.0f}"
