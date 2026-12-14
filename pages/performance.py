import dash
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src import core, data
from src import theme as T

dash.register_page(__name__, path="/performance", name="Model Performance", order=5)

TAB = dict(className="app-tab", selected_className="app-tab--selected")
M = data.META["metrics"]

# ---- precomputed on the held-out test sets ----
_L = data.TEST_LOS
_yl, _pl = _L["lengthofstay"].to_numpy(), _L["pred_los"].to_numpy()
_S = data.TEST_STAY
_ys, _ps = _S["long_stay"].to_numpy(), _S["p_overstay"].to_numpy()
_fpr, _tpr, _ = roc_curve(_ys, _ps)
_prec, _rec, _ = precision_recall_curve(_ys, _ps)
ROC_AUC, PR_AUC = roc_auc_score(_ys, _ps), average_precision_score(_ys, _ps)


def _table(rows, cols, highlight=0, fmt=None):
    fmt = fmt or {}
    return html.Table(className="simple-table", children=[
        html.Thead(html.Tr([html.Th(c) for c in cols])),
        html.Tbody([html.Tr(className="hl" if i == highlight else "",
                            children=[html.Td(fmt.get(c, "{}").format(r[c])) for c in cols]) for i, r in enumerate(rows)]),
    ])


def _los_tab():
    err = _pl - _yl
    within1 = (np.abs(err) <= 1).mean()
    kpis = html.Div(className="kpi-row", children=[
        T.kpi("Average error (MAE)", f"{M['los']['MAE']:.2f} days", f"about {M['los']['MAE'] * 24:.0f} hours", icon="bi-rulers"),
        T.kpi("RMSE", f"{M['los']['RMSE']:.2f} days", "penalises big misses", icon="bi-activity"),
        T.kpi("R²", f"{M['los']['R2']:.3f}", "share of variation explained", icon="bi-graph-up"),
        T.kpi("MAPE", f"{M['los']['MAPE']:.1%}", "average % error", icon="bi-percent"),
        T.kpi("Within one day", f"{within1:.1%}", f"of {M['los']['n_test']:,} test patients", icon="bi-check2-circle", tone="good"),
    ])
    act = np.minimum(_yl, 12)
    box = T.fig_base(340)
    box.add_trace(go.Box(x=act, y=_pl, marker_color=T.BLUE, line=dict(width=1.5), fillcolor="rgba(37,125,224,0.18)",
                         boxpoints=False, name="Predicted", hoverinfo="y"))
    box.add_trace(go.Scatter(x=[0.5, 12.5], y=[0.5, 12.5], mode="lines", line=dict(color=T.INK2, width=1, dash="dash"),
                             name="Perfect prediction", hoverinfo="skip"))
    box.update_xaxes(title="Actual stay (days; 12 = 12 or more)", dtick=1, range=[0.4, 12.6])
    box.update_yaxes(title="Predicted stay (days)", range=[0, 13.5])

    res = T.fig_base(340)
    res.add_trace(go.Histogram(x=np.clip(err, -2, 2), xbins=dict(start=-2, end=2, size=0.1), marker_color=T.BLUE,
                               hovertemplate="Error %{x:.1f} days: %{y:,} patients<extra></extra>"))
    res.add_vline(x=0, line=dict(color=T.INK, width=1))
    res.update_xaxes(title="Predicted minus actual (days)")
    res.update_yaxes(title="Test patients")
    res.update_layout(showlegend=False, bargap=0.05)

    g = _L.assign(err=np.abs(err)).groupby(np.minimum(_L["lengthofstay"], 12))["err"].mean()
    eb = T.fig_base(300)
    eb.add_trace(go.Bar(x=g.index, y=g.values, marker_color=[T.LONG_C if i >= 6 else T.SHORT_C for i in g.index],
                        hovertemplate="Actual %{x} days: average error %{y:.2f} days<extra></extra>"))
    eb.update_xaxes(title="Actual stay (days; 12 = 12 or more)", dtick=1)
    eb.update_yaxes(title="Average error (days)")
    eb.update_layout(showlegend=False)

    return html.Div([
        kpis,
        html.Div(className="grid g-7-5", children=[
            T.card(T.graph("pf-box", 340, box), title="Predicted against actual stay",
                   subtitle="Spread of predictions for each actual length of stay, on 15,000 held-out test patients"),
            T.card(T.graph("pf-res", 340, res), title="How far off the predictions are",
                   subtitle="Most errors are within half a day either way"),
        ]),
        html.Div(className="grid g-5-7", children=[
            T.card(T.graph("pf-eb", 300, eb), title="Error by actual stay", subtitle="Long stays are harder to pin down exactly"),
            T.card([_table(data.META["notebook_regression"], ["Model", "MAE", "RMSE", "R2", "MAPE %"],
                           fmt={"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}", "MAPE %": "{:.1f}"}),
                    html.Div("Validation-set results after tuning, from the main project notebook. CatBoost was selected; "
                             "settings: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in data.META['los_params'].items()) + ".", className="footnote")],
                   title="Why CatBoost", subtitle="All five models compared on the same validation set"),
        ]),
    ])


def _stay_tab():
    return html.Div([
        html.Div(className="filter-bar", children=[
            html.Div(T.field("Flag cut-off: patients at or above this probability are flagged",
                             dcc.Slider(id="pf-thr", min=0.05, max=0.95, step=0.01, value=round(data.THR, 2), allow_direct_input=False,
                                        marks={0.05: "0.05", 0.25: "0.25", 0.5: "0.50", 0.75: "0.75", 0.95: "0.95"},
                                        tooltip={"placement": "bottom", "always_visible": True})),
                     className="field wide"),
            html.Div([f"Operating cut-off {data.THR:.2f}: best F2 on validation with precision ≥ 0.65 (notebook rule)"],
                     className="match-count"),
        ]),
        html.Div(id="pf-stay-kpis", className="kpi-row"),
        html.Div(className="grid g-3", children=[
            T.card(T.graph("pf-cm", 300), title="Confusion matrix", subtitle="Test patients at this cut-off"),
            T.card(T.graph("pf-roc", 300), title=f"ROC curve · AUC {ROC_AUC:.3f}", subtitle="The dot marks this cut-off"),
            T.card(T.graph("pf-pr", 300), title=f"Precision–recall · AUC {PR_AUC:.3f}", subtitle="The dot marks this cut-off"),
        ]),
        html.Div(className="grid g-5-7", children=[
            T.card(T.graph("pf-bylos", 300), title="Who gets flagged",
                   subtitle="Share of test patients flagged, by how long they actually stayed"),
            T.card(html.Div(id="pf-sub"), title="Fairness check", subtitle="Recall and precision for each group at this cut-off"),
        ]),
        T.card([_table(data.META["notebook_classification"], ["Model", "PR-AUC", "ROC-AUC"],
                       fmt={"PR-AUC": "{:.4f}", "ROC-AUC": "{:.4f}"}),
                html.Div(f"Validation-set results after tuning, from the main project notebook. Robustness: 5-fold PR-AUC "
                         f"{data.META['robustness']['cv5_pr_auc']}; temporal hold-out PR-AUC {data.META['robustness']['temporal_holdout_pr_auc']}; "
                         f"without readmissions PR-AUC drops to {data.META['robustness']['pr_auc_without_rcount']}.", className="footnote")],
               title="Why LightGBM", subtitle="Tuned classifiers compared on the validation set"),
    ])


def _drivers_tab():
    a = pd.Series(data.META["areas_los_days"]).sort_values()
    s = pd.Series(data.META["areas_stay"])
    s = (s / s.sum()).reindex(a.index)
    ar = T.fig_base(340)
    ar.add_trace(go.Bar(y=a.index, x=a.values, orientation="h",
                        marker_color=[T.NEUTRAL] * (len(a) - 1) + [T.BLUE],
                        text=[f"{v:.2f} days" for v in a.values], textposition="outside", cliponaxis=False,
                        textfont=dict(size=11, color=T.INK2), customdata=s.values,
                        hovertemplate="%{y}<br>Moves a typical stay by %{x:.2f} days"
                                      "<br>%{customdata:.0%} of the overstay model's attention<extra></extra>"))
    ar.update_xaxes(title="How much each area moves a typical patient's predicted stay (days)", range=[0, a.max() * 1.25],
                    showgrid=True, showline=False)
    ar.update_yaxes(showgrid=False, ticklabelstandoff=6)
    ar.update_layout(showlegend=False, bargap=0.3)

    sh = data.SHAP_LOS
    imp = pd.Series({f: sh[f"shap_{f}"].abs().mean() for f in core.FEATURES}).sort_values().tail(14)
    fi = T.fig_base(340)
    fi.add_trace(go.Bar(y=[core.LABELS[f] for f in imp.index], x=imp.values, orientation="h", marker_color=T.BLUE,
                        hovertemplate="%{y}: %{x:.3f} days on average<extra></extra>"))
    fi.update_xaxes(title="Average size of effect on predicted stay (days)", showgrid=True, showline=False)
    fi.update_yaxes(showgrid=False, tickfont=dict(size=11), ticklabelstandoff=4)
    fi.update_layout(showlegend=False, bargap=0.3)

    opts = [f for f in core.FEATURES if f not in core.FAC_COLS and data.X[f].nunique() > 2]
    return html.Div([
        html.Div(className="grid g-2", style={"marginTop": "2px"}, children=[
            T.card(T.graph("pf-areas", 340, ar), title=f"{a.index[-1]} matters more than anything else",
                   subtitle="Features grouped into areas a hospital can act on (mean absolute SHAP, 2,000 test patients)"),
            T.card(T.graph("pf-feat", 340, fi), title="Individual features", subtitle="Length-of-stay model, mean absolute SHAP value"),
        ]),
        T.card(T.graph("pf-dep", 320), title="How one feature changes the prediction",
               subtitle="Each dot is a test patient: the feature's value and how many days it added to that patient's predicted stay",
               right=dcc.Dropdown(id="pf-dep-feat", value="rcount", clearable=False, style={"width": "240px"},
                                  options=[{"label": core.LABELS[f], "value": f} for f in opts])),
    ])


def layout(**_):
    return html.Div([
        T.page_header("Model Performance",
                      "How accurate the two production models are on patients they never saw, and what drives their predictions.",
                      icon="bi-bullseye"),
        dcc.Tabs(value="los", className="app-tabs", children=[
            dcc.Tab(label="Length-of-stay model (CatBoost)", value="los", **TAB, children=_los_tab()),
            dcc.Tab(label="Overstay model (LightGBM)", value="stay", **TAB, children=_stay_tab()),
            dcc.Tab(label="What drives the predictions", value="drivers", **TAB, children=_drivers_tab()),
        ]),
    ])


@callback(Output("pf-stay-kpis", "children"), Output("pf-cm", "figure"), Output("pf-roc", "figure"), Output("pf-pr", "figure"),
          Output("pf-bylos", "figure"), Output("pf-sub", "children"), Input("pf-thr", "value"))
def stay(thr):
    thr = float(thr if thr is not None else data.THR)
    flag = _ps >= thr
    tp = int((flag & (_ys == 1)).sum()); fp = int((flag & (_ys == 0)).sum())
    fn = int((~flag & (_ys == 1)).sum()); tn = int((~flag & (_ys == 0)).sum())
    rec = tp / (tp + fn); prec = tp / (tp + fp) if tp + fp else 0
    f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0
    kpis = [
        T.kpi("Overstays caught (recall)", f"{rec:.1%}", f"{tp:,} of {tp + fn:,} long stays", icon="bi-bullseye", tone="good"),
        T.kpi("Flags that were right (precision)", f"{prec:.1%}", f"{fp:,} false alarms", icon="bi-flag", tone="orange"),
        T.kpi("F2 score", f"{f2:.3f}", "weights recall twice as much", icon="bi-sliders"),
        T.kpi("Patients flagged", f"{flag.mean():.1%}", f"{int(flag.sum()):,} of {len(flag):,}", icon="bi-people"),
        T.kpi("ROC-AUC / PR-AUC", f"{ROC_AUC:.3f} / {PR_AUC:.3f}", "independent of the cut-off", icon="bi-graph-up"),
    ]
    z = np.array([[tn, fp], [fn, tp]])
    cm = T.fig_base(300)
    cm.add_trace(go.Heatmap(z=z, x=["Under 6 days", "6+ days"], y=["Under 6 days", "6+ days"], colorscale=[[0, T.SEQ_BLUE[0]], [1, T.SEQ_BLUE[5]]],
                            showscale=False, xgap=3, ygap=3, hovertemplate="Actual %{y}, model says %{x}: %{z:,}<extra></extra>"))
    labels = [["Correctly left alone", "False alarm"], ["Missed overstay", "Caught overstay"]]
    for i in range(2):
        for j in range(2):
            cm.add_annotation(x=j, y=i, text=f"<b>{z[i, j]:,}</b><br><span style='font-size:11px'>{labels[i][j]}</span>",
                              showarrow=False, font=dict(color="white" if z[i, j] > z.max() * 0.45 else T.INK, size=14))
    cm.update_xaxes(title="Model says", showline=False, side="bottom")
    cm.update_yaxes(title="Actually stayed", autorange="reversed", showgrid=False)

    i = np.argmin(np.abs(_fpr - fp / (fp + tn)) + np.abs(_tpr - rec))
    roc = T.fig_base(300)
    roc.add_trace(go.Scatter(x=_fpr, y=_tpr, mode="lines", line=dict(color=T.BLUE, width=2), hovertemplate="FPR %{x:.3f}, TPR %{y:.3f}<extra></extra>"))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=T.AXIS, width=1, dash="dash"), hoverinfo="skip"))
    roc.add_trace(go.Scatter(x=[fp / (fp + tn)], y=[rec], mode="markers", marker=dict(size=11, color=T.LONG_C, line=dict(width=2, color="white")),
                             hovertemplate=f"cut-off {thr:.2f}<br>FPR %{{x:.3f}}, recall %{{y:.3f}}<extra></extra>"))
    roc.update_xaxes(title="False-positive rate", range=[-0.02, 1.02], showgrid=True)
    roc.update_yaxes(title="True-positive rate (recall)", range=[-0.02, 1.02])
    roc.update_layout(showlegend=False)

    pr = T.fig_base(300)
    pr.add_trace(go.Scatter(x=_rec, y=_prec, mode="lines", line=dict(color=T.BLUE, width=2), hovertemplate="Recall %{x:.3f}, precision %{y:.3f}<extra></extra>"))
    pr.add_trace(go.Scatter(x=[rec], y=[prec], mode="markers", marker=dict(size=11, color=T.LONG_C, line=dict(width=2, color="white")),
                            hovertemplate=f"cut-off {thr:.2f}<br>Recall %{{x:.3f}}, precision %{{y:.3f}}<extra></extra>"))
    pr.add_hline(y=_ys.mean(), line=dict(color=T.AXIS, width=1, dash="dash"))
    pr.update_xaxes(title="Recall", range=[-0.02, 1.02], showgrid=True)
    pr.update_yaxes(title="Precision", range=[0, 1.04])
    pr.update_layout(showlegend=False)

    by = pd.Series(flag).groupby(np.minimum(_S["lengthofstay"].to_numpy(), 12)).mean()
    bl = T.fig_base(300)
    bl.add_trace(go.Bar(x=by.index, y=by.values, marker_color=[T.LONG_C if k >= 6 else T.SHORT_C for k in by.index],
                        hovertemplate="Stayed %{x} days: %{y:.1%} flagged<extra></extra>"))
    bl.update_xaxes(title="Actual stay (days; 12 = 12 or more)", dtick=1)
    bl.update_yaxes(title="Share flagged", tickformat=".0%", range=[0, 1.08])
    bl.update_layout(showlegend=False)

    rows = []
    for col, label in (("facid", "Facility"), ("gender", "Gender"), ("rcount", "Readmissions")):
        for g, d in _S.assign(flag=flag).groupby(col):
            t = int((d["flag"] & (d["long_stay"] == 1)).sum())
            pos, fl = int(d["long_stay"].sum()), int(d["flag"].sum())
            name = {"F": "Female", "M": "Male"}.get(g, g) if col == "gender" else (f"{'5+' if g == 5 else g}" if col == "rcount" else g)
            rows.append({"Group": f"{label} {name}", "Patients": len(d), "Recall": t / pos if pos else np.nan,
                         "Precision": t / fl if fl else np.nan})
    sub = html.Table(className="simple-table", children=[
        html.Thead(html.Tr([html.Th(c) for c in ("Group", "Patients", "Recall", "Precision")])),
        html.Tbody([html.Tr([html.Td(r["Group"]), html.Td(f"{r['Patients']:,}"),
                             html.Td("–" if r["Recall"] != r["Recall"] else f"{r['Recall']:.1%}",
                                     className="neg" if r["Recall"] == r["Recall"] and r["Recall"] < 0.9 else ""),
                             html.Td("–" if r["Precision"] != r["Precision"] else f"{r['Precision']:.1%}",
                                     className="neg" if r["Precision"] == r["Precision"] and r["Precision"] < 0.8 else "")])
                    for r in rows]),
    ])
    note = html.Div("Values in red fall below 90% recall or 80% precision. Low precision for patients with 0–1 readmissions "
                    "means their flags are less reliable, as the notebook's error analysis found.", className="footnote")
    return kpis, cm, roc, pr, bl, html.Div([html.Div(sub, style={"maxHeight": "262px", "overflow": "auto"}), note])


@callback(Output("pf-dep", "figure"), Input("pf-dep-feat", "value"))
def dependence(f):
    sh = data.SHAP_LOS
    x, y = sh[f], sh[f"shap_{f}"]
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(x)) if x.nunique() <= 11 else 0
    fig = T.fig_base(320)
    fig.add_trace(go.Scattergl(x=x + jitter, y=y, mode="markers", marker=dict(size=6, color=T.BLUE, opacity=0.45),
                               hovertemplate=f"{core.LABELS[f]} %{{x:.3g}}<br>%{{y:+.2f}} days<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=T.AXIS, width=1))
    lo, hi = x.quantile([0.003, 0.997])
    pad = (hi - lo) * 0.04 + 0.3 * (x.nunique() <= 11)
    fig.update_xaxes(title=core.LABELS[f], range=[lo - pad, hi + pad], showgrid=True)
    fig.update_yaxes(title="Days added to predicted stay")
    fig.update_layout(showlegend=False)
    return fig
