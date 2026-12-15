"""Hospital Length-of-Stay Intelligence: Plotly Dash app.

    pip install -r requirements.txt
    python app.py                 # then open http://127.0.0.1:8050

Models are trained by train.py (already done if models/ is populated).
"""
from __future__ import annotations

import os

import dash
import dash_bootstrap_components as dbc
import pandas as pd
from dash import Input, Output, dcc, html
from flask import jsonify, request

from src import core, data
from src.theme import PAGE  # noqa: F401  (registers the Plotly template)

app = dash.Dash(
    __name__,
    use_pages=True,
    pages_folder="pages",
    suppress_callback_exceptions=True,
    title="LOS Intelligence",
    update_title=None,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server

NAV_SECTIONS = [
    ("Overview", [
        ("/", "Command Center", "bi-grid-1x2"),
        ("/explorer", "Data Explorer", "bi-search"),
    ]),
    ("Real-time", [
        ("/live", "Live Admissions", "bi-broadcast"),
        ("/calculator", "Risk Calculator", "bi-person-vcard"),
        ("/batch", "Batch Scoring", "bi-cloud-arrow-up"),
    ]),
    ("Models & impact", [
        ("/performance", "Model Performance", "bi-bullseye"),
        ("/value", "Business Value", "bi-cash-coin"),
    ]),
]
NAV = [item for _, items in NAV_SECTIONS for item in items]
LINKEDIN_URL = "https://www.linkedin.com/in/benson-chiro/"


def _nav_link(href, label, icon):
    return dcc.Link([html.I(className=f"bi {icon}"), html.Span(label),
                     html.Span(className="live-dot") if href == "/live" else None],
                    href=href, className="nav-item", id=f"nav-{href.strip('/') or 'home'}")


def sidebar():
    m = data.META["metrics"]
    nav = []
    for section, items in NAV_SECTIONS:
        nav.append(html.Div(section, className="nav-section"))
        nav.extend(_nav_link(*item) for item in items)
    return html.Aside(className="sidebar", children=[
        html.Div(className="brand", children=[
            html.Div(html.I(className="bi bi-hospital"), className="brand-mark"),
            html.Div([html.Div("LOS Intelligence", className="brand-name"),
                      html.Div("Length-of-stay analytics", className="brand-sub")]),
        ]),
        html.Nav(className="nav-list", children=nav),
        html.Div(className="model-card", children=[
            html.Div([html.Span(className="dot-ok"), "Models online"], className="model-card-title"),
            html.Div([html.Span("Stay length", className="mc-k"), html.Span("CatBoost", className="mc-v")]),
            html.Div([html.Span("Average error", className="mc-k"), html.Span(f"±{m['los']['MAE']:.2f} days", className="mc-v")]),
            html.Div([html.Span("Overstay flag", className="mc-k"), html.Span("LightGBM", className="mc-v")]),
            html.Div([html.Span("Overstays caught", className="mc-k"), html.Span(f"{m['stay']['recall']:.1%}", className="mc-v")]),
            html.Div([html.Span("Flag cut-off", className="mc-k"), html.Span(f"{data.THR:.2f}", className="mc-v")]),
            html.Div(f"Trained {data.META['trained_at'][:10]} on {len(data.DF):,} admissions", className="mc-foot"),
        ]),
        html.A([html.I(className="bi bi-linkedin"), html.Span(["Built by ", html.B("Benson Chiro")])],
               href=LINKEDIN_URL, target="_blank", rel="noopener", className="side-link"),
    ])


app.layout = html.Div(className="shell", children=[
    dcc.Location(id="url"),
    sidebar(),
    html.Main(dash.page_container, className="main"),
])


@app.callback([Output(f"nav-{h.strip('/') or 'home'}", "className") for h, _, _ in NAV], Input("url", "pathname"))
def highlight_nav(path):
    return ["nav-item active" if (path or "/") == h else "nav-item" for h, _, _ in NAV]


# ---- JSON API: real-time scoring for other systems -------------------------------------------------
@server.get("/api/health")
def api_health():
    return jsonify(status="ok", threshold=data.THR, trained_at=data.META["trained_at"],
                   features=core.RAW_REQUIRED)


@server.post("/api/predict")
def api_predict():
    """POST one patient (object) or many (list) in the LengthOfStay.csv column format."""
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="Send JSON: one patient object or a list of them."), 400
    rows = payload if isinstance(payload, list) else [payload]
    raw = pd.DataFrame(rows)
    problems = core.validate_upload(raw)
    if problems:
        return jsonify(error=problems), 400
    df = core.clean(raw.assign(glucose=raw["glucose"].clip(lower=0)))
    X = core.to_features(df)
    days, prob = core.predict(X)
    contrib, _ = core.explain_stay(X)
    out = []
    for i in range(len(X)):
        label, tone, _ = core.status_for(prob[i], data.THR)
        out.append({
            "eid": rows[i].get("eid"),
            "predicted_los_days": round(float(days[i]), 2),
            "overstay_probability": round(float(prob[i]), 4),
            "flag_overstay": bool(prob[i] >= data.THR),
            "risk_level": label,
            "top_reasons": [t for t, _ in core.top_reasons(contrib[i], X.iloc[i])],
        })
    return jsonify(threshold=data.THR, predictions=out)


if __name__ == "__main__":
    app.run(debug=os.environ.get("DASH_DEBUG", "0") == "1",
            host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8050)))
