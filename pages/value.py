"""What the overstay model is worth, with the assumptions on sliders (notebook section 6)."""
import dash
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from src import core, data
from src import theme as T

dash.register_page(__name__, path="/value", name="Business Value", order=6)

_yt, _pt = data.TEST_STAY["long_stay"].to_numpy(), data.TEST_STAY["p_overstay"].to_numpy()
_yv, _pv = data.VAL_STAY["long_stay"].to_numpy(), data.VAL_STAY["p_overstay"].to_numpy()
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def _counts(y, p, c):
    f = p >= c
    return int((f & (y == 1)).sum()), int((f & (y == 0)).sum()), int((~f & (y == 1)).sum()), int((~f & (y == 0)).sum())


def _slider(id_, label, lo, hi, step, value, marks, hint, prefix="", suffix=""):
    return T.field(label, dcc.Slider(id=id_, min=lo, max=hi, step=step, value=value, marks=marks,
                                     tooltip={"placement": "bottom", "always_visible": False,
                                              "template": f"{prefix}{{value}}{suffix}"}), hint=hint)


def layout(**_):
    controls = T.card(html.Div(className="grid g-3", style={"gap": "18px 28px", "marginBottom": "0"}, children=[
        _slider("bv-cost", "Cost of one bed-day", 300, 2000, 50, core.COST_PER_DAY,
                {300: "$300", 1000: "$1,000", 2000: "$2,000"},
                "Ontario pays $730/day for ALC patients; Alberta's medical-ward cost is $934; Niagara Health charges $1,500.", prefix="$"),
        _slider("bv-days", "Days saved per caught overstay", 0.1, 2.0, 0.01, core.DAYS_SAVED,
                {0.1: "0.1", 0.73: "0.73", 1: "1", 2: "2"}, "Cochrane review estimate for early discharge planning: 0.73 days.", suffix=" days"),
        _slider("bv-plan", "Cost of one discharge plan", 50, 800, 10, core.PLAN_COST,
                {50: "$50", 250: "$250", 800: "$800"}, "About 3.5 hours of a nurse's or coordinator's time.", prefix="$"),
        _slider("bv-adm", "Admissions per year", 20_000, 300_000, 5_000, core.ADMISSIONS_PER_YEAR,
                {20_000: "20k", 100_000: "100k", 200_000: "200k", 300_000: "300k"}, "The dataset covers about 100,000 a year."),
        _slider("bv-thr", "Flag cut-off", 0.05, 0.95, 0.01, round(data.THR, 2),
                {0.05: "0.05", round(data.THR, 2): f"{data.THR:.2f}", 0.5: "0.50", 0.95: "0.95"},
                "Patients at or above this overstay probability get a discharge plan."),
        html.Div(id="bv-break", className="insight insight-good", style={"alignSelf": "stretch"}),
    ]), title="Assumptions", subtitle="Swap in your hospital's own numbers. Everything below recalculates instantly")
    return html.Div([
        T.page_header("Business Value",
                      "What flagging overstays on admission is worth in dollars and beds. Planning is only paid for patients the "
                      "model flags; each caught overstay saves bed-days, each false alarm costs a plan.",
                      icon="bi-cash-coin"),
        controls,
        html.Div(style={"height": "18px"}),
        html.Div(id="bv-kpis", className="kpi-row"),
        html.Div(className="grid g-5-7", children=[
            T.card(T.graph("bv-strat", 300), title="Four ways to run discharge planning",
                   subtitle="Net value per year compared with doing nothing (test patients, scaled to a year)"),
            T.card(T.graph("bv-curve", 300), title="Net value at every cut-off",
                   subtitle="Validation patients, so the best cut-off isn't picked on the test set"),
        ]),
        html.Div(className="grid g-5-7", children=[
            T.card(html.Div(id="bv-table"), title="Dollars on the confusion matrix", subtitle="Per year, at the chosen cut-off"),
            T.card(T.graph("bv-sens", 320), title="How sure is the saving?",
                   subtitle="Net value per year ($M) for other bed-day costs and days saved; ● marks your assumptions"),
        ]),
    ])


@callback(Output("bv-kpis", "children"), Output("bv-strat", "figure"), Output("bv-curve", "figure"),
          Output("bv-table", "children"), Output("bv-sens", "figure"), Output("bv-break", "children"),
          Input("bv-cost", "value"), Input("bv-days", "value"), Input("bv-plan", "value"), Input("bv-adm", "value"),
          Input("bv-thr", "value"))
def update(cost, days, plan, adm, thr):
    cost, days, plan, adm = float(cost or 1000), float(days or 0.73), float(plan or 250), float(adm or 100_000)
    thr = float(thr if thr is not None else data.THR)
    win = days * cost - plan
    scale = adm / len(_yt)
    tp, fp, fn, tn = _counts(_yt, _pt, thr)
    net = (tp * win - fp * plan) * scale
    over, others = int(_yt.sum()), int((_yt == 0).sum())
    perfect = over * win * scale
    everyone = (over * win - others * plan) * scale
    beds_freed = tp * days * scale / 365
    plans = (tp + fp) * scale
    roi = (tp * days * cost) / ((tp + fp) * plan) if tp + fp else 0

    kpis = [
        T.kpi("Net value per year", T.fmt_money(net), "planning for flagged patients only", icon="bi-cash-stack",
              tone="good" if net > 0 else "critical"),
        T.kpi("Share of a perfect model", f"{net / perfect:.0%}" if perfect > 0 else "–", f"perfect foresight: {T.fmt_money(perfect)}",
              icon="bi-trophy"),
        T.kpi("Beds freed every day", f"{beds_freed:,.0f}", f"of ~{adm / 365 * data.DF['lengthofstay'].mean():,.0f} occupied (Little's Law)",
              icon="bi-hospital"),
        T.kpi("Discharge plans per year", f"{plans:,.0f}", f"{(tp + fp) / len(_yt):.0%} of admissions", icon="bi-clipboard-check"),
        T.kpi("Return on planning spend", f"{roi:.1f}×", "bed-day savings per $1 of planning", icon="bi-graph-up-arrow", tone="orange"),
    ]

    names = ["Do nothing (today)", "Plan for every patient", "Plan for flagged patients", "Perfect foresight"]
    vals = [0, everyone, net, perfect]
    st = T.fig_base(300)
    st.add_trace(go.Bar(y=names, x=[v / 1e6 for v in vals], orientation="h",
                        marker_color=[T.NEUTRAL, T.RED if everyone < 0 else T.NEUTRAL, T.BLUE, T.NEUTRAL],
                        text=[T.fmt_money(v) for v in vals], cliponaxis=False,
                        textposition=["outside", "inside" if everyone < 0 else "outside", "outside", "outside"],
                        insidetextfont=dict(color="white", size=11),
                        textfont=dict(size=11, color=T.INK2), hovertemplate="%{y}: $%{x:.2f}M a year<extra></extra>"))
    lo = min(0, everyone / 1e6) * 1.35
    st.update_xaxes(title="Net value per year ($M)", range=[lo - 0.5, perfect / 1e6 * 1.3 + 0.5], showgrid=True, showline=False,
                    zeroline=True, zerolinecolor=T.AXIS)
    st.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=6)
    st.update_layout(showlegend=False, bargap=0.35)

    sv = len(_yv)
    curve = np.array([(lambda c: (c[0] * win - c[1] * plan) * adm / sv)(_counts(_yv, _pv, g)) for g in GRID]) / 1e6
    best = GRID[int(np.argmax(curve))]
    cur = (lambda c: (c[0] * win - c[1] * plan) * adm / sv)(_counts(_yv, _pv, thr)) / 1e6
    cv = T.fig_base(300)
    cv.add_trace(go.Scatter(x=GRID, y=curve, mode="lines", line=dict(color=T.BLUE, width=2),
                            hovertemplate="Cut-off %{x:.2f}: $%{y:.2f}M a year<extra></extra>"))
    cv.add_trace(go.Scatter(x=[best], y=[curve.max()], mode="markers+text", marker=dict(size=10, color=T.BLUE, line=dict(width=2, color="white")),
                            text=[f"best {best:.2f}"], textposition="top center", textfont=dict(size=11, color=T.INK2),
                            hovertemplate="Most money at %{x:.2f}: $%{y:.2f}M<extra></extra>"))
    cv.add_trace(go.Scatter(x=[thr], y=[cur], mode="markers", marker=dict(size=11, color=T.LONG_C, line=dict(width=2, color="white")),
                            hovertemplate="Your cut-off %{x:.2f}: $%{y:.2f}M<extra></extra>"))
    cv.add_vline(x=thr, line=dict(color=T.INK2, width=1, dash="dash"))
    cv.update_xaxes(title="Flag cut-off", range=[0.03, 0.97])
    span = curve.max() - curve.min()
    cv.update_yaxes(title="Net value per year ($M)", range=[curve.min() - span * 0.05, curve.max() + span * 0.16])
    cv.update_layout(showlegend=False)

    rows = [("Caught overstay", tp, win), ("False alarm", fp, -plan), ("Missed overstay (savings missed)", fn, 0),
            ("Correctly left alone", tn, 0)]
    table = html.Div([html.Table(className="simple-table", children=[
        html.Thead(html.Tr([html.Th(c) for c in ("Outcome", "Patients per year", "$ per patient", "Total per year")])),
        html.Tbody([html.Tr([html.Td(n), html.Td(f"{k * scale:,.0f}"), html.Td(f"{'+' if v > 0 else ''}{v:,.0f}" if v else "0"),
                             html.Td(T.fmt_money(k * v * scale), className="pos" if v > 0 else ("neg" if v < 0 else ""))])
                    for n, k, v in rows] +
                   [html.Tr(className="hl", children=[html.Td("Net value"), html.Td(f"{len(_yt) * scale:,.0f}"), html.Td(""),
                                                      html.Td(T.fmt_money(net))])]),
    ]), html.Div(f"A missed overstay costs nothing extra today, but it is {T.fmt_money(fn * win * scale)} a year of savings left on "
                 f"the table. A caught overstay is worth {days:.2f} days × ${cost:,.0f} − ${plan:,.0f} = ${win:,.0f}.",
                 className="footnote")])

    cs = np.arange(300, 2001, 100)
    ds = np.round(np.arange(0.2, 2.01, 0.1), 2)
    Z = np.array([[(tp * (d * c - plan) - fp * plan) * scale / 1e6 for c in cs] for d in ds])
    zmin, zmax = min(Z.min(), -1e-6), max(Z.max(), 1e-6)
    f0 = -zmin / (zmax - zmin)
    cscale = [[0, T.RED], [f0, T.MID_GRAY], [1, T.SEQ_BLUE[5]]] if f0 > 0.01 else [[0, T.MID_GRAY], [1, T.SEQ_BLUE[5]]]
    sens = T.fig_base(320)
    sens.add_trace(go.Heatmap(x=cs, y=ds, z=Z, colorscale=cscale, zmin=zmin, zmax=zmax,
                              xgap=1, ygap=1, colorbar=dict(title=dict(text="$M/yr", font=dict(size=11, color=T.INK2)), thickness=10),
                              hovertemplate="$%{x:,}/bed-day, %{y:.1f} days saved<br>Net $%{z:.1f}M a year<extra></extra>"))
    sens.add_trace(go.Scatter(x=[cost], y=[days], mode="markers", marker=dict(size=12, color=T.INK, line=dict(width=2, color="white")),
                              hovertemplate="Your assumptions<extra></extra>"))
    sens.update_xaxes(title="Cost of one bed-day ($)", tickprefix="$", showline=False)
    sens.update_yaxes(title="Days saved per caught overstay", showgrid=False)
    sens.update_layout(showlegend=False)

    be_plan = days * cost
    breakeven = [html.I(className="bi bi-lightbulb insight-icon"), html.Div([
        html.Div("Break-even", className="insight-title"),
        html.Div(f"A plan pays for itself if it costs less than ${be_plan:,.0f} (the bed-days it saves on a caught overstay). "
                 f"Planning for everyone loses money whenever false alarms outweigh catches: today that's "
                 f"{T.fmt_money(everyone)} a year.", className="insight-text")])]
    return kpis, st, cv, table, sens, breakeven
