import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dash_table, dcc, html

from src import core, data
from src import theme as T

dash.register_page(__name__, path="/explorer", name="Data Explorer", order=1)

NUMERIC = core.LAB_COLS + ["rcount", "secondarydiagnosisnonicd9", "num_conditions"]
NUM_LABELS = {**core.LABELS, "num_conditions": "Number of conditions"}
TABLE_COLS = ["eid", "vdate", "facid", "gender", "rcount", "num_conditions", "lengthofstay", "pred_los", "p_overstay",
              "hematocrit", "bloodureanitro", "glucose", "sodium", "creatinine", "pulse", "bmi"]
TAB = dict(className="app-tab", selected_className="app-tab--selected")


def _opts(cols):
    return [{"label": NUM_LABELS[c], "value": c} for c in cols]


def layout(**_):
    filters = html.Div(className="filter-bar", children=[
        T.field("Facilities", dcc.Dropdown(id="ex-fac", options=[{"label": f"Facility {f}", "value": f} for f in core.FACILITIES],
                                           value=[], multi=True, placeholder="All")),
        T.field("Gender", dcc.Dropdown(id="ex-gender", options=[{"label": "Female", "value": "F"}, {"label": "Male", "value": "M"}],
                                       placeholder="Both", clearable=True, style={"width": "130px"})),
        html.Div(T.field("Readmissions", dcc.RangeSlider(id="ex-rc", min=0, max=5, step=1, value=[0, 5], allow_direct_input=False,
                                                         marks={i: ("5+" if i == 5 else str(i)) for i in range(6)})),
                 style={"minWidth": "220px"}),
        html.Div(T.field("Has all of these conditions", dcc.Dropdown(
            id="ex-cond", multi=True, placeholder="Any", options=[{"label": core.LABELS[c], "value": c} for c in core.FLAG_COLS])),
            className="field wide"),
        T.field("Outcome", dcc.Dropdown(id="ex-group", placeholder="All stays", clearable=True, style={"width": "150px"},
                                        options=[{"label": "Under 6 days", "value": "short"}, {"label": "6+ days", "value": "long"}])),
        html.Div(id="ex-count", className="match-count"),
    ])
    return html.Div([
        T.page_header("Data Explorer", "Slice the 100k admissions any way you like. Every chart and table below follows the filters.",
                      icon="bi-search"),
        filters,
        dcc.Tabs(id="ex-tabs", value="dist", className="app-tabs", children=[
            dcc.Tab(label="Distributions", value="dist", **TAB, children=[
                html.Div(className="grid g-2", style={"marginTop": "16px"}, children=[
                    T.card(T.graph("ex-hist", 320), title="Distribution by outcome",
                           subtitle="Share of each group's patients at each value",
                           right=dcc.Dropdown(id="ex-feat", value="hematocrit", clearable=False, options=_opts(NUMERIC),
                                              style={"width": "230px"})),
                    T.card(T.graph("ex-trend", 320), title="Average stay across the range",
                           subtitle="Patients split into ten equal-sized groups by the selected feature"),
                ]),
            ]),
            dcc.Tab(label="Conditions", value="cond", **TAB, children=[
                html.Div(className="grid g-2", style={"marginTop": "16px"}, children=[
                    T.card(T.graph("ex-dumbbell", 420), title="Average stay with and without each condition",
                           subtitle="Sorted by how many days the condition adds"),
                    T.card(T.graph("ex-prev", 420), title="How common each condition is",
                           subtitle="Share of patients in the current selection"),
                ]),
            ]),
            dcc.Tab(label="Relationships", value="rel", **TAB, children=[
                html.Div(className="grid g-7-5", style={"marginTop": "16px"}, children=[
                    T.card(T.graph("ex-scatter", 420), title="Two features against each other",
                           subtitle="A random sample of up to 3,000 patients from the selection",
                           right=html.Div([
                               dcc.Dropdown(id="ex-x", value="hematocrit", clearable=False, options=_opts(core.LAB_COLS), style={"width": "170px"}),
                               dcc.Dropdown(id="ex-y", value="bloodureanitro", clearable=False, options=_opts(core.LAB_COLS), style={"width": "170px"}),
                           ], style={"display": "flex", "gap": "8px"})),
                    T.card(T.graph("ex-corr", 420), title="Correlation with length of stay",
                           subtitle="Pearson correlation of each feature with the stay, in this selection"),
                ]),
            ]),
            dcc.Tab(label="Records", value="rec", **TAB, children=[
                html.Div(style={"marginTop": "16px"}, children=[
                    T.card([
                        dash_table.DataTable(
                            id="ex-table", page_size=15, sort_action="native", filter_action="native",
                            style_as_list_view=True,
                            style_table={"overflowX": "auto"},
                            style_header={"fontWeight": 600, "color": T.INK2, "fontSize": "12px", "backgroundColor": "white",
                                          "borderBottom": f"1px solid {T.GRID}"},
                            style_cell={"fontSize": "13px", "padding": "7px 10px", "border": "none",
                                        "borderBottom": "1px solid #f0f0f0", "textAlign": "right"},
                            style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"} for c in ("eid", "vdate", "facid", "gender")],
                            style_data_conditional=[
                                {"if": {"filter_query": "{p_overstay} >= " + str(data.THR), "column_id": "p_overstay"},
                                 "color": "#a8481c", "fontWeight": 700},
                                {"if": {"filter_query": "{lengthofstay} >= 6", "column_id": "lengthofstay"},
                                 "color": "#a8481c", "fontWeight": 700},
                            ],
                        ),
                        html.Div(className="d-flex justify-content-between align-items-center mt-2", children=[
                            html.Span("Showing up to 5,000 rows of the selection. Use the header row to sort; type in the filter row to search.",
                                      className="small-note"),
                            html.Button([html.I(className="bi bi-download"), "Download selection (CSV)"], id="ex-dl-btn",
                                        className="btn-app"),
                        ]),
                        dcc.Download(id="ex-dl"),
                    ], title="Admission records", subtitle="Includes both models' stored predictions for each patient"),
                ]),
            ]),
        ]),
    ])


def _filtered(fac, gender, rc, cond, group):
    return data.filter_df(data.DF, facilities=fac, gender=gender, rcount=rc, conditions=cond, group=group)


FILTERS = [Input("ex-fac", "value"), Input("ex-gender", "value"), Input("ex-rc", "value"), Input("ex-cond", "value"),
           Input("ex-group", "value")]


@callback(Output("ex-count", "children"), *FILTERS)
def count(*f):
    n = len(_filtered(*f))
    return html.Span([html.B(f"{n:,}"), f" of {len(data.DF):,} admissions"])


@callback(Output("ex-hist", "figure"), Output("ex-trend", "figure"), Input("ex-feat", "value"), Input("ex-tabs", "value"), *FILTERS)
def dist(feat, tab, *f):
    d = _filtered(*f)
    if tab != "dist" or len(d) < 20:
        e = T.empty_fig(height=320)
        return e, e
    discrete = feat in ("rcount", "secondarydiagnosisnonicd9", "num_conditions")
    lo, hi = d[feat].quantile([0.005, 0.995])
    h = T.fig_base(320, barmode="overlay")
    for name, grp, color in (("Under 6 days", 0, T.SHORT_C), ("6+ days", 1, T.LONG_C)):
        v = d.loc[d["long_stay"] == grp, feat]
        if len(v) == 0:
            continue
        if discrete:
            vc = v.value_counts(normalize=True).sort_index()
            h.add_trace(go.Bar(x=vc.index, y=vc.values, name=name, marker_color=color, opacity=0.85,
                               hovertemplate=f"{name}<br>%{{x}}: %{{y:.1%}}<extra></extra>"))
        else:
            cnt, edges = np.histogram(v.clip(lo, hi), bins=40, range=(lo, hi))
            mids = (edges[:-1] + edges[1:]) / 2
            h.add_trace(go.Scatter(x=mids, y=cnt / cnt.sum(), name=name, mode="lines", line=dict(color=color, width=2, shape="hvh"),
                                   fill="tozeroy", fillcolor=("rgba(37,125,224,0.10)" if grp == 0 else "rgba(244,114,48,0.10)"),
                                   hovertemplate=f"{name}<br>%{{x:.3g}}: %{{y:.1%}}<extra></extra>"))
    h.update_layout(barmode="group" if discrete else "overlay", bargap=0.15 if discrete else 0.03)
    h.update_xaxes(title=NUM_LABELS[feat])
    h.update_yaxes(title="Share of group", tickformat=".0%")

    if discrete:
        g = d.groupby(feat).agg(avg=("lengthofstay", "mean"), over=("long_stay", "mean"), n=("eid", "size")).reset_index()
        x = g[feat]
    else:
        bins = pd.qcut(d[feat], 10, duplicates="drop")
        g = d.groupby(bins, observed=True).agg(avg=("lengthofstay", "mean"), over=("long_stay", "mean"), n=("eid", "size"),
                                               mid=(feat, "median")).reset_index()
        x = g["mid"]
    t = T.fig_base(320)
    t.add_trace(go.Scatter(x=x, y=g["avg"], mode="lines+markers", line=dict(color=T.BLUE, width=2),
                           marker=dict(size=8, line=dict(width=1.5, color="white")),
                           customdata=np.c_[g["over"], g["n"]],
                           hovertemplate=f"{NUM_LABELS[feat]} %{{x:.4g}}<br>Average stay %{{y:.2f}} days"
                                         f"<br>%{{customdata[0]:.0%}} stay 6+ days<br>%{{customdata[1]:,}} patients<extra></extra>"))
    t.update_xaxes(title=NUM_LABELS[feat] + (" (group median)" if not discrete else ""))
    t.update_yaxes(title="Average stay (days)", rangemode="tozero")
    t.update_layout(showlegend=False)
    return h, t


@callback(Output("ex-dumbbell", "figure"), Output("ex-prev", "figure"), Input("ex-tabs", "value"), *FILTERS)
def conditions(tab, *f):
    d = _filtered(*f)
    if tab != "cond" or len(d) < 20:
        e = T.empty_fig(height=420)
        return e, e
    rows = []
    for c in core.FLAG_COLS:
        w, wo = d.loc[d[c] == 1, "lengthofstay"], d.loc[d[c] == 0, "lengthofstay"]
        rows.append({"c": core.LABELS[c], "with": w.mean() if len(w) >= 10 else np.nan,
                     "without": wo.mean() if len(wo) >= 10 else np.nan, "prev": d[c].mean(), "n": len(w)})
    g = pd.DataFrame(rows)
    g["diff"] = g["with"] - g["without"]
    g = g.sort_values("diff", na_position="first")
    db = T.fig_base(420)
    for _, r in g.iterrows():
        db.add_trace(go.Scatter(x=[r["without"], r["with"]], y=[r["c"]] * 2, mode="lines",
                                line=dict(color=T.AXIS, width=2), hoverinfo="skip", showlegend=False))
    db.add_trace(go.Scatter(x=g["without"], y=g["c"], mode="markers", name="Without the condition",
                            marker=dict(size=10, color=T.SHORT_C, line=dict(width=2, color="white")),
                            hovertemplate="%{y}<br>Without: %{x:.2f} days<extra></extra>"))
    db.add_trace(go.Scatter(x=g["with"], y=g["c"], mode="markers+text", name="With the condition",
                            marker=dict(size=10, color=T.LONG_C, line=dict(width=2, color="white")),
                            text=[f"  +{v:.1f} d" if v == v else "" for v in g["diff"]], textposition="middle right",
                            textfont=dict(size=11, color=T.INK2), customdata=g["n"],
                            hovertemplate="%{y}<br>With: %{x:.2f} days<br>%{customdata:,} patients<extra></extra>"))
    db.update_xaxes(title="Average stay (days)", showgrid=True,
                    range=[min(g["without"].min(), g["with"].min()) - 0.4, g["with"].max() + 1.0])
    db.update_yaxes(showgrid=False, ticklabelstandoff=6)

    p = g.sort_values("prev")
    pv = T.fig_base(420)
    pv.add_trace(go.Bar(y=p["c"], x=p["prev"], orientation="h", marker_color=T.BLUE,
                        text=[f"{v:.1%}" for v in p["prev"]], textposition="outside", cliponaxis=False,
                        textfont=dict(size=11, color=T.INK2), hovertemplate="%{y}: %{x:.1%} of patients<extra></extra>"))
    pv.update_xaxes(tickformat=".0%", range=[0, p["prev"].max() * 1.25], showgrid=True, showline=False)
    pv.update_yaxes(showgrid=False, ticklabelstandoff=6)
    pv.update_layout(showlegend=False, bargap=0.35)
    return db, pv


@callback(Output("ex-scatter", "figure"), Output("ex-corr", "figure"), Input("ex-x", "value"), Input("ex-y", "value"),
          Input("ex-tabs", "value"), *FILTERS)
def relationships(xc, yc, tab, *f):
    d = _filtered(*f)
    if tab != "rel" or len(d) < 20:
        e = T.empty_fig(height=420)
        return e, e
    s = d.sample(min(3000, len(d)), random_state=1)
    sc = T.fig_base(420)
    for name, grp, color in (("Under 6 days", 0, T.SHORT_C), ("6+ days", 1, T.LONG_C)):
        v = s[s["long_stay"] == grp]
        sc.add_trace(go.Scattergl(x=v[xc], y=v[yc], mode="markers", name=name,
                                  marker=dict(size=6, color=color, opacity=0.55, line=dict(width=0)),
                                  customdata=v["lengthofstay"],
                                  hovertemplate=f"{core.LABELS[xc]} %{{x:.3g}}<br>{core.LABELS[yc]} %{{y:.3g}}"
                                                f"<br>Stayed %{{customdata}} days<extra></extra>"))
    for ax, c in (("x", xc), ("y", yc)):
        lo, hi = s[c].quantile([0.002, 0.998])
        pad = (hi - lo) * 0.04
        getattr(sc, f"update_{ax}axes")(title=core.LABELS[c], range=[lo - pad, hi + pad], showgrid=True)

    cols = core.LAB_COLS + ["rcount", "secondarydiagnosisnonicd9", "num_conditions"] + core.FLAG_COLS
    corr = d[cols + ["lengthofstay"]].corr()["lengthofstay"].drop("lengthofstay").dropna().sort_values()
    cf = T.fig_base(420)
    cf.add_trace(go.Bar(y=[NUM_LABELS[c] for c in corr.index], x=corr.values, orientation="h",
                        marker=dict(color=corr.values, colorscale=T.DIVERGING, cmin=-0.8, cmax=0.8),
                        hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    cf.update_xaxes(title="Correlation with length of stay (r)", range=[min(-0.1, corr.min() - 0.05), max(0.1, corr.max() + 0.05)],
                    showgrid=True, zeroline=True, zerolinecolor=T.AXIS)
    cf.update_yaxes(showgrid=False, tickfont=dict(size=10.5), ticklabelstandoff=4)
    cf.update_layout(showlegend=False, bargap=0.25)
    return sc, cf


@callback(Output("ex-table", "data"), Output("ex-table", "columns"), Input("ex-tabs", "value"), *FILTERS)
def table(tab, *f):
    if tab != "rec":
        return [], []
    d = _filtered(*f).head(5000)[TABLE_COLS].copy()
    d["vdate"] = d["vdate"].dt.strftime("%Y-%m-%d")
    d["pred_los"] = d["pred_los"].round(2)
    d["p_overstay"] = d["p_overstay"].round(3)
    for c in ("hematocrit", "bloodureanitro", "glucose", "sodium", "creatinine", "bmi"):
        d[c] = d[c].round(2)
    names = {"eid": "Admission", "vdate": "Admitted", "facid": "Facility", "gender": "Gender", "rcount": "Readmits",
             "num_conditions": "Conditions", "lengthofstay": "Actual stay", "pred_los": "Predicted stay",
             "p_overstay": "Overstay risk", "hematocrit": "Hematocrit", "bloodureanitro": "BUN", "glucose": "Glucose",
             "sodium": "Sodium", "creatinine": "Creatinine", "pulse": "Pulse", "bmi": "BMI"}
    return d.to_dict("records"), [{"name": names[c], "id": c} for c in TABLE_COLS]


@callback(Output("ex-dl", "data"), Input("ex-dl-btn", "n_clicks"),
          State("ex-fac", "value"), State("ex-gender", "value"), State("ex-rc", "value"), State("ex-cond", "value"),
          State("ex-group", "value"), prevent_initial_call=True)
def download(_, *f):
    d = _filtered(*f).drop(columns=["month", "stay_group"])
    return dcc.send_data_frame(d.to_csv, "admissions_selection.csv", index=False)
