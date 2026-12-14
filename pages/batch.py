"""Batch scoring: upload a CSV of new admissions, score them with both models, download the results."""
import base64
import io
import uuid
from collections import OrderedDict

import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dash_table, dcc, html, no_update

from src import core, data
from src import theme as T

dash.register_page(__name__, path="/batch", name="Batch Scoring", order=4)

MAX_ROWS = 50_000
CACHE: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
TIERS = [("Low risk", "good", "bi-check-circle-fill"), ("Watch", "warning", "bi-eye-fill"),
         ("Flagged", "serious", "bi-flag-fill"), ("High risk", "critical", "bi-exclamation-octagon-fill")]
TEMPLATE_COLS = ["eid", "vdate"] + core.RAW_REQUIRED


def layout(**_):
    return html.Div([
        T.page_header("Batch Scoring",
                      "Upload a CSV of new admissions in the same format as LengthOfStay.csv. Every patient is scored by both "
                      "models, ranked by overstay risk, and returned as a file you can download.",
                      icon="bi-cloud-arrow-up"),
        dcc.Store(id="bt-token"),
        html.Div(className="grid g-8-4", children=[
            T.card(dcc.Upload(id="bt-upload", accept=".csv,text/csv", multiple=False, children=html.Div(className="upload-zone", children=[
                html.I(className="bi bi-cloud-arrow-up"),
                html.Div("Drop a CSV here, or click to choose a file", className="upload-title"),
                html.Div(f"Up to {MAX_ROWS:,} rows. Needs the 24 input columns; lengthofstay is optional and turns on an accuracy check.",
                         className="small-note")])), title="Upload admissions"),
            T.card([
                html.P("No file to hand? Try 500 real 2012 patients that the models never trained on, or download a blank template.",
                       className="muted", style={"fontSize": "13px"}),
                html.Div(className="d-flex flex-wrap gap-2", children=[
                    html.Button([html.I(className="bi bi-play-circle"), "Score a sample file"], id="bt-sample", n_clicks=0,
                                className="btn-app btn-primary-app"),
                    html.Button([html.I(className="bi bi-file-earmark-spreadsheet"), "Download template"], id="bt-template-btn",
                                n_clicks=0, className="btn-app"),
                ]),
                dcc.Download(id="bt-template"),
            ], title="Try it"),
        ]),
        dcc.Loading(type="dot", color=T.BLUE, children=html.Div(id="bt-results")),
        dcc.Download(id="bt-download"),
    ])


def _score(raw: pd.DataFrame, source: str):
    problems = core.validate_upload(raw)
    if problems:
        return None, problems, []
    notes = []
    if len(raw) > MAX_ROWS:
        notes.append(f"Only the first {MAX_ROWS:,} of {len(raw):,} rows were scored.")
        raw = raw.head(MAX_ROWS)
    if "eid" not in raw.columns:
        raw = raw.assign(eid=np.arange(1, len(raw) + 1))
    n0 = len(raw)
    try:
        df = core.clean(raw)
    except Exception as e:  # noqa: BLE001
        return None, [f"Could not read the values: {e}"], []
    if len(df) < n0:
        notes.append(f"{n0 - len(df)} row(s) with a negative glucose reading were skipped (same rule as training).")
    X = core.to_features(df)
    days, prob = core.predict(X)
    contrib, _ = core.explain_stay(X)
    out = pd.DataFrame({
        "eid": df["eid"].values,
        "facid": df["facid"].values,
        "gender": df["gender"].values,
        "rcount": df["rcount"].values,
        "conditions": df["num_conditions"].values,
        "predicted_los_days": days.round(2),
        "overstay_probability": prob.round(4),
        "flag_overstay": (prob >= data.THR),
    })
    out["risk_level"] = [core.status_for(p, data.THR)[0] for p in prob]
    out["top_reasons"] = core.reasons_bulk(contrib, X)
    if "vdate" in df.columns and df["vdate"].notna().any():
        out.insert(1, "admitted", df["vdate"].dt.strftime("%Y-%m-%d").values)
        out["expected_discharge"] = (df["vdate"] + pd.to_timedelta(np.round(days), unit="D")).dt.strftime("%Y-%m-%d").values
    if "lengthofstay" in df.columns:
        out["actual_los_days"] = df["lengthofstay"].values
    out = out.sort_values("overstay_probability", ascending=False).reset_index(drop=True)
    out.attrs["source"] = source
    return out, [], notes


@callback(Output("bt-template", "data"), Input("bt-template-btn", "n_clicks"), prevent_initial_call=True)
def template(_):
    t = data.DF.loc[data.LIVE_POOL[:3], TEMPLATE_COLS].copy()
    t["vdate"] = t["vdate"].dt.strftime("%m/%d/%Y")
    return dcc.send_data_frame(t.to_csv, "admissions_template.csv", index=False)


@callback(Output("bt-token", "data"), Output("bt-results", "children"),
          Input("bt-upload", "contents"), Input("bt-sample", "n_clicks"), State("bt-upload", "filename"),
          prevent_initial_call=True)
def run(contents, _, filename):
    if ctx.triggered_id == "bt-sample":
        idx = np.random.default_rng(7).choice(data.LIVE_POOL, 500, replace=False)
        raw = data.DF.loc[idx, TEMPLATE_COLS + ["lengthofstay"]].copy()
        raw["vdate"] = raw["vdate"].dt.strftime("%m/%d/%Y")
        source = "Sample: 500 unseen 2012 patients"
    else:
        if not contents:
            return no_update, no_update
        try:
            _, b64 = contents.split(",", 1)
            raw = pd.read_csv(io.StringIO(base64.b64decode(b64).decode("utf-8-sig")))
        except Exception as e:  # noqa: BLE001
            return None, _notice("error", f"Could not read {filename} as CSV: {e}")
        source = filename or "uploaded file"
    out, problems, notes = _score(raw, source)
    if problems:
        return None, html.Div([_notice("error", p) for p in problems] +
                              [_notice("info", "Expected columns: " + ", ".join(core.RAW_REQUIRED))])
    token = str(uuid.uuid4())
    CACHE[token] = out
    while len(CACHE) > 20:
        CACHE.popitem(last=False)
    return token, _results(out, notes)


def _notice(kind, text):
    icon = {"error": "bi-x-octagon-fill", "ok": "bi-check-circle-fill", "info": "bi-info-circle-fill"}[kind]
    return html.Div([html.I(className=f"bi {icon}"), html.Span(text)], className=f"notice notice-{kind}")


def _results(out: pd.DataFrame, notes):
    n = len(out)
    flagged = int(out["flag_overstay"].sum())
    head = [_notice("ok", f"Scored {n:,} patients from {out.attrs['source']}.")] + [_notice("info", t) for t in notes]
    kpis = html.Div(className="kpi-row", children=[
        T.kpi("Patients scored", f"{n:,}", icon="bi-people"),
        T.kpi("Flagged for discharge planning", f"{flagged:,}", f"{flagged / n:.0%} of the file", icon="bi-flag", tone="orange"),
        T.kpi("Predicted bed-days", f"{out['predicted_los_days'].sum():,.0f}",
              f"about {T.fmt_money(out['predicted_los_days'].sum() * core.COST_PER_DAY)} at ${core.COST_PER_DAY:,}/day",
              icon="bi-calendar2-week"),
        T.kpi("Average predicted stay", f"{out['predicted_los_days'].mean():.2f} days", icon="bi-hourglass-split"),
        T.kpi("High-risk patients", f"{int((out['risk_level'] == 'High risk').sum()):,}", "overstay risk of 80% or more",
              icon="bi-exclamation-octagon", tone="critical"),
    ])

    acc = None
    if "actual_los_days" in out.columns:
        a = out["actual_los_days"]
        long_ = a >= 6
        tp = int((out["flag_overstay"] & long_).sum())
        acc = T.card(html.Div(className="monitor-row", children=[
            html.Div([html.Div("Average error", className="monitor-k"),
                      html.Div(f"{(out['predicted_los_days'] - a).abs().mean():.2f} days", className="monitor-v"),
                      html.Div(f"test set {data.META['metrics']['los']['MAE']:.2f}", className="monitor-s")], className="monitor"),
            html.Div([html.Div("Overstays caught", className="monitor-k"),
                      html.Div(f"{tp / long_.sum():.0%}" if long_.sum() else "–", className="monitor-v"),
                      html.Div(f"{tp} of {int(long_.sum())} actual 6+ day stays", className="monitor-s")], className="monitor"),
            html.Div([html.Div("Flags that were right", className="monitor-k"),
                      html.Div(f"{tp / flagged:.0%}" if flagged else "–", className="monitor-v"),
                      html.Div(f"{tp} of {flagged} flags", className="monitor-s")], className="monitor"),
            html.Div([html.Div("Within 1 day", className="monitor-k"),
                      html.Div(f"{((out['predicted_los_days'] - a).abs() <= 1).mean():.0%}", className="monitor-v"),
                      html.Div("of predicted stays", className="monitor-s")], className="monitor"),
        ]), title="Accuracy on this file", subtitle="The file includes lengthofstay, so predictions are checked against it")

    # charts
    vc = out["predicted_los_days"].round().clip(1, 15).astype(int)
    hist = T.fig_base(280)
    for name, m, color in (("Not flagged", ~out["flag_overstay"], T.SHORT_C), ("Flagged", out["flag_overstay"], T.LONG_C)):
        c = vc[m].value_counts().sort_index()
        hist.add_trace(go.Bar(x=c.index, y=c.values, name=name, marker_color=color,
                              hovertemplate=f"{name}<br>~%{{x}} days: %{{y:,}} patients<extra></extra>"))
    hist.update_layout(barmode="stack", bargap=0.18)
    hist.update_xaxes(title="Predicted stay (days, rounded)", dtick=1)
    hist.update_yaxes(title="Patients")

    tc = out["risk_level"].value_counts().reindex([t[0] for t in TIERS], fill_value=0)
    tiers = T.fig_base(280)
    tiers.add_trace(go.Bar(x=[t[0] for t in TIERS], y=tc.values, marker_color=[T.STATUS[t[1]] for t in TIERS],
                           text=[f"{v:,}" for v in tc.values], textposition="outside", cliponaxis=False,
                           textfont=dict(color=T.INK2, size=11), hovertemplate="%{x}: %{y:,} patients<extra></extra>"))
    tiers.update_yaxes(title="Patients", range=[0, tc.max() * 1.18 + 1])
    tiers.update_layout(showlegend=False)

    fb = out.groupby("facid")["predicted_los_days"].sum().reindex(core.FACILITIES).dropna()
    fac = T.fig_base(280)
    fac.add_trace(go.Bar(x=[f"Facility {f}" for f in fb.index], y=fb.values, marker_color=[T.FAC_COLORS[f] for f in fb.index],
                         hovertemplate="%{x}: %{y:,.0f} predicted bed-days<extra></extra>"))
    fac.update_yaxes(title="Predicted bed-days")
    fac.update_layout(showlegend=False)

    cols = [c for c in ["eid", "admitted", "facid", "rcount", "conditions", "predicted_los_days", "expected_discharge",
                        "overstay_probability", "risk_level", "top_reasons", "actual_los_days"] if c in out.columns]
    names = {"eid": "Patient", "admitted": "Admitted", "facid": "Facility", "rcount": "Readmits", "conditions": "Conditions",
             "predicted_los_days": "Pred. stay", "expected_discharge": "Exp. discharge", "overstay_probability": "Overstay risk",
             "risk_level": "Risk level", "top_reasons": "Main reasons", "actual_los_days": "Actual stay"}
    table = dash_table.DataTable(
        data=out[cols].head(2000).to_dict("records"),
        columns=[{"name": names[c], "id": c, **({"type": "numeric", "format": dash_table.FormatTemplate.percentage(0)}
                                                 if c == "overstay_probability" else {})} for c in cols],
        page_size=12, sort_action="native", filter_action="native", style_as_list_view=True,
        style_table={"overflowX": "auto"},
        style_header={"fontWeight": 600, "color": T.INK2, "fontSize": "12px", "backgroundColor": "white",
                      "borderBottom": f"1px solid {T.GRID}"},
        style_cell={"fontSize": "13px", "padding": "7px 10px", "border": "none", "borderBottom": "1px solid #f0f0f0",
                    "textAlign": "left", "maxWidth": "360px", "whiteSpace": "normal"},
        style_data_conditional=[
            {"if": {"filter_query": '{risk_level} = "High risk"', "column_id": "risk_level"}, "color": "#b42324", "fontWeight": 700},
            {"if": {"filter_query": '{risk_level} = "Flagged"', "column_id": "risk_level"}, "color": "#a8481c", "fontWeight": 700},
            {"if": {"filter_query": '{risk_level} = "Watch"', "column_id": "risk_level"}, "color": "#7a5600", "fontWeight": 600},
            {"if": {"filter_query": '{risk_level} = "Low risk"', "column_id": "risk_level"}, "color": "#006c10"},
        ],
    )
    return html.Div([
        html.Div(head, style={"marginTop": "18px"}), kpis,
        acc, html.Div(style={"height": "18px"}) if acc else None,
        html.Div(className="grid g-3", children=[
            T.card(T.graph("bt-hist", 280, hist), title="Predicted length of stay"),
            T.card(T.graph("bt-tiers", 280, tiers), title="Patients by risk level"),
            T.card(T.graph("bt-fac", 280, fac), title="Predicted bed-days by facility"),
        ]),
        T.card([table, html.Div(className="d-flex justify-content-between align-items-center mt-2", children=[
            html.Span("Sorted by overstay risk. The download contains every scored row." +
                      (" The table shows the first 2,000." if len(out) > 2000 else ""), className="small-note"),
            html.Button([html.I(className="bi bi-download"), "Download scored CSV"], id="bt-dl-btn", className="btn-app btn-primary-app"),
        ])], title="Scored patients", subtitle="Highest overstay risk first, with the main reasons from the overstay model"),
    ])


@callback(Output("bt-download", "data"), Input("bt-dl-btn", "n_clicks"), State("bt-token", "data"), prevent_initial_call=True)
def download(n, token):
    if not n or token not in CACHE:
        return no_update
    return dcc.send_data_frame(CACHE[token].to_csv, "scored_admissions.csv", index=False)
