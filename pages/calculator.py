from datetime import date, timedelta

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from src import core, data
from src import theme as T

dash.register_page(__name__, path="/calculator", name="Risk Calculator", order=3)

LAB_STEP = {"hematocrit": 0.1, "neutrophils": 0.1, "sodium": 0.1, "glucose": 1, "bloodureanitro": 1,
            "creatinine": 0.01, "bmi": 0.1, "pulse": 1, "respiration": 0.1}
SWEEPABLE = ["rcount", "secondarydiagnosisnonicd9"] + core.LAB_COLS
_rng = np.random.default_rng()


def _btn_group(id_, options, value):
    return dbc.RadioItems(id=id_, value=value, className="btn-group",
                          inputClassName="btn-check", labelClassName="btn btn-sm btn-outline-secondary",
                          labelCheckedClassName="active", options=options)


def layout(**_):
    t = data.TYPICAL
    form = html.Div(className="calc-form", children=[
        html.Div("Admission", className="section-title"),
        html.Div(className="grid g-2", style={"gap": "12px", "marginBottom": "6px"}, children=[
            T.field("Facility", _btn_group("calc-facid", [{"label": f, "value": f} for f in core.FACILITIES], t["facid"])),
            T.field("Gender", _btn_group("calc-gender", [{"label": "Female", "value": "F"}, {"label": "Male", "value": "M"}], t["gender"])),
        ]),
        T.field("Readmissions in the past 180 days",
                dcc.Slider(id="calc-rcount", min=0, max=5, step=1, value=t["rcount"],
                           marks={i: ("5+" if i == 5 else str(i)) for i in range(6)}, allow_direct_input=False)),
        T.field("Secondary diagnoses",
                dcc.Slider(id="calc-sec", min=0, max=10, step=1, value=t["secondarydiagnosisnonicd9"],
                           marks={i: str(i) for i in range(0, 11)}, allow_direct_input=False)),
        html.Div("Conditions during the stay", className="section-title"),
        dbc.Checklist(id="calc-flags", switch=True, className="flag-grid", value=[],
                      options=[{"label": core.LABELS[c], "value": c} for c in core.FLAG_COLS]),
        html.Div("Labs and vitals (encounter averages)", className="section-title"),
        html.Div(className="lab-grid", children=[
            T.field(core.LABELS[c], dbc.Input(id=f"calc-{c}", type="number", value=t[c], step=LAB_STEP[c], size="sm", debounce=True),
                    hint=f"typical {data.LAB_RANGE[c][0]:.4g}–{data.LAB_RANGE[c][1]:.4g}")
            for c in core.LAB_COLS
        ]),
    ])
    buttons = [
        html.Button([html.I(className="bi bi-shuffle"), "Random real patient"], id="calc-random", n_clicks=0, className="btn-app"),
        html.Button([html.I(className="bi bi-exclamation-triangle"), "High-risk example"], id="calc-high", n_clicks=0, className="btn-app"),
        html.Button([html.I(className="bi bi-arrow-counterclockwise"), "Baseline patient"], id="calc-typical", n_clicks=0, className="btn-app"),
    ]
    return html.Div([
        T.page_header("Patient Risk Calculator",
                      "Enter a patient's details on admission to get both models' predictions, an explanation, and a what-if analysis.",
                      icon="bi-person-vcard", right=buttons),
        dcc.Store(id="calc-source"),
        html.Div(className="grid g-5-7", children=[
            T.card(form, title="Patient details", subtitle="Every change re-scores the patient instantly"),
            html.Div([
                html.Div(id="calc-results", className="result-grid"),
                T.card([T.graph("calc-waterfall", 380), html.Div(id="calc-reasons", className="footnote")],
                       title="Why this prediction", subtitle="How each factor moves the predicted stay away from the average patient"),
                html.Div(style={"height": "18px"}),
                T.card(T.graph("calc-whatif", 280), title="What if?",
                       subtitle="Change one factor, keep everything else about this patient the same",
                       right=dcc.Dropdown(id="calc-sweep", value="rcount", clearable=False, style={"width": "230px"},
                                          options=[{"label": core.LABELS[c], "value": c} for c in SWEEPABLE])),
            ]),
        ]),
    ])


LAB_INPUTS = [Output(f"calc-{c}", "value") for c in core.LAB_COLS]


@callback([Output("calc-facid", "value"), Output("calc-gender", "value"), Output("calc-rcount", "value"),
           Output("calc-sec", "value"), Output("calc-flags", "value")] + LAB_INPUTS + [Output("calc-source", "data")],
          Input("calc-random", "n_clicks"), Input("calc-high", "n_clicks"), Input("calc-typical", "n_clicks"),
          prevent_initial_call=True)
def preset(*_):
    if ctx.triggered_id == "calc-typical":
        r, src = data.TYPICAL, None
    else:
        pool = data.DF.loc[data.LIVE_POOL]
        if ctx.triggered_id == "calc-high":
            pool = pool[(pool["p_overstay"] > 0.9) & (pool["rcount"].between(2, 4))]
        r = pool.loc[_rng.choice(pool.index)]
        src = {"eid": int(r["eid"]), "actual": int(r["lengthofstay"])}
    flags = [c for c in core.FLAG_COLS if int(r[c]) == 1]
    labs = [round(float(r[c]), 2) for c in core.LAB_COLS]
    return [r["facid"], r["gender"], int(r["rcount"]), int(r["secondarydiagnosisnonicd9"]), flags] + labs + [src]


def _row(facid, gender, rcount, sec, flags, labs) -> pd.DataFrame:
    raw = {"facid": facid or "E", "gender": gender or "F", "rcount": int(rcount or 0),
           "secondarydiagnosisnonicd9": int(sec or 0)}
    raw.update({c: int(c in (flags or [])) for c in core.FLAG_COLS})
    for c, v in zip(core.LAB_COLS, labs):
        raw[c] = float(v) if v is not None else data.TYPICAL[c]
    return core.to_features(pd.DataFrame([raw]))


@callback(Output("calc-results", "children"), Output("calc-waterfall", "figure"), Output("calc-reasons", "children"),
          Output("calc-whatif", "figure"),
          Input("calc-facid", "value"), Input("calc-gender", "value"), Input("calc-rcount", "value"),
          Input("calc-sec", "value"), Input("calc-flags", "value"),
          *[Input(f"calc-{c}", "value") for c in core.LAB_COLS],
          Input("calc-sweep", "value"), Input("calc-source", "data"))
def score(facid, gender, rcount, sec, flags, *rest):
    labs, sweep, src = rest[:-2], rest[-2], rest[-1]
    X = _row(facid, gender, rcount, sec, flags, labs)
    days, prob = core.predict(X)
    d, p = float(days[0]), float(prob[0])
    label, tone, icon = core.status_for(p, data.THR)
    color = T.STATUS[tone]

    # if the form no longer matches the loaded patient, drop the "actual" comparison
    actual_note = None
    if src and "calc-source.data" in ctx.triggered_prop_ids:
        actual_note = html.Div(["Loaded patient #", str(src["eid"]), f" actually stayed {src['actual']} days."], className="result-note")

    today = date.today()
    results = [
        html.Div([html.Div("Predicted length of stay", className="hero-label"),
                  html.Div([html.Span(f"{d:.1f}", className="hero-value"), html.Span("days", className="hero-unit")], className="hero"),
                  html.Div(f"If admitted today, expected discharge around {(today + timedelta(days=round(d))):%a %d %b}.", className="result-note"),
                  actual_note]),
        html.Div([html.Div("Chance of a 6+ day stay", className="hero-label"),
                  html.Div([html.Span(f"{p:.0%}", className="hero-value")], className="hero"),
                  html.Div(className="meter", children=[html.Span(style={"width": f"{p * 100:.1f}%", "background": color}),
                                                        html.I(style={"left": f"{data.THR * 100:.1f}%"})]),
                  html.Div([html.Span("0%"), html.Span(f"cut-off {data.THR:.0%}"), html.Span("100%")], className="meter-scale")]),
        html.Div([html.Div("Recommendation", className="hero-label"),
                  T.status_badge(label, tone, icon),
                  html.Div("Start discharge planning on admission." if p >= data.THR
                           else ("Re-check after day 2; close to the cut-off." if p >= data.THR / 2
                                 else "No early planning needed."), className="result-note", style={"color": T.INK, "fontWeight": 600}),
                  html.Div(f"Expected cost about {T.fmt_money(d * core.COST_PER_DAY)} at ${core.COST_PER_DAY:,} per bed-day.",
                           className="result-note")]),
    ]

    # ---- waterfall (CatBoost SHAP, days) ----
    contrib, base = core.explain_los(X)
    s = pd.Series(contrib[0], index=core.FEATURES)
    x0 = X.iloc[0]
    fac_col = f"facid_{facid or 'E'}"
    merged = s.drop(core.FAC_COLS)
    merged[fac_col] = s[core.FAC_COLS].sum()
    names = {f: core.describe_value(f, x0[f]) for f in merged.index}
    names[fac_col] = core.LABELS[fac_col]
    order = merged.abs().sort_values(ascending=False)
    top = order.index[:8]
    other = merged.drop(top).sum()
    labels = ["Average patient"] + [names[f] for f in top] + ["All other factors", "This patient"]
    vals = [float(base[0])] + [float(merged[f]) for f in top] + [float(other), 0]
    wf = T.fig_base(380)
    wf.add_trace(go.Waterfall(
        orientation="h", y=labels, x=vals, measure=["absolute"] + ["relative"] * (len(top) + 1) + ["total"],
        text=[f"{base[0]:.2f} d"] + [f"{v:+.2f} d" for v in vals[1:-1]] + [f"{d:.2f} d"], textposition="outside",
        textfont=dict(size=11, color=T.INK2), cliponaxis=False,
        increasing=dict(marker=dict(color=T.UP_C)), decreasing=dict(marker=dict(color=T.DOWN_C)),
        totals=dict(marker=dict(color="#5b6472")), connector=dict(line=dict(color=T.AXIS, width=1)),
        hovertemplate="%{y}: %{x:+.2f} days<extra></extra>"))
    wf.update_yaxes(autorange="reversed", showgrid=False)
    wf.update_xaxes(title="Days", showgrid=True, range=[0, max(np.cumsum(vals[:-1]).max(), d) * 1.22])
    wf.update_layout(showlegend=False, margin=dict(l=8, r=40, t=10, b=8))

    # ---- overstay reasons (LightGBM SHAP) ----
    sc, _ = core.explain_stay(X)
    ups = core.top_reasons(sc[0], x0, k=3)
    downs = core.top_reasons(-sc[0], x0, k=2)
    reasons = [html.Span("Overstay model: ", className="fw-semibold"),
               "raises the risk: " + (", ".join(t for t, _ in ups) if ups else "nothing notable"),
               " · lowers the risk: " + (", ".join(t for t, _ in downs) if downs else "nothing notable"), "."]

    # ---- what-if sweep ----
    if sweep == "rcount":
        grid = np.arange(6)
    elif sweep == "secondarydiagnosisnonicd9":
        grid = np.arange(11)
    else:
        lo, hi = data.LAB_RANGE[sweep]
        grid = np.linspace(lo, hi, 30)
    Xs = pd.concat([X] * len(grid), ignore_index=True)
    Xs[sweep] = grid
    sd, sp = core.predict(Xs)
    cur = float(X.iloc[0][sweep])
    wi = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                       subplot_titles=("Predicted stay (days)", "Chance of a 6+ day stay"))
    wi.add_trace(go.Scatter(x=grid, y=sd, mode="lines+markers" if len(grid) < 12 else "lines",
                            line=dict(color=T.BLUE, width=2), marker=dict(size=8, line=dict(width=1.5, color="white")),
                            hovertemplate=f"{core.LABELS[sweep]} %{{x:.4g}}<br>%{{y:.2f}} days<extra></extra>"), 1, 1)
    wi.add_trace(go.Scatter(x=grid, y=sp, mode="lines+markers" if len(grid) < 12 else "lines",
                            line=dict(color=T.ORANGE, width=2), marker=dict(size=8, line=dict(width=1.5, color="white")),
                            hovertemplate=f"{core.LABELS[sweep]} %{{x:.4g}}<br>%{{y:.0%}}<extra></extra>"), 1, 2)
    wi.add_trace(go.Scatter(x=[cur], y=[d], mode="markers", marker=dict(size=12, color=T.INK, line=dict(width=2, color="white")),
                            hovertemplate="This patient: %{y:.2f} days<extra></extra>"), 1, 1)
    wi.add_trace(go.Scatter(x=[cur], y=[p], mode="markers", marker=dict(size=12, color=T.INK, line=dict(width=2, color="white")),
                            hovertemplate="This patient: %{y:.0%}<extra></extra>"), 1, 2)
    wi.add_hline(y=data.THR, row=1, col=2, line=dict(color=T.INK2, width=1, dash="dash"))
    wi.update_layout(height=280, showlegend=False, margin=dict(l=8, r=12, t=28, b=8))
    wi.update_annotations(font=dict(size=12, color=T.INK2))
    wi.update_yaxes(rangemode="tozero", gridcolor=T.GRID)
    wi.update_yaxes(tickformat=".0%", range=[-0.03, 1.05], row=1, col=2)
    wi.update_xaxes(title=core.LABELS[sweep], showline=True, linecolor=T.AXIS)
    if sweep == "rcount":
        wi.update_xaxes(tickvals=list(range(6)), ticktext=["0", "1", "2", "3", "4", "5+"])
    return results, wf, reasons, wi
