import dash
import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from src import core, data
from src import theme as T

dash.register_page(__name__, path="/", name="Command Center", order=0)

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

KPIS = [
    ("ov-adm", "Admissions", "bi-people", None),
    ("ov-los", "Average stay", "bi-hourglass-split", None),
    ("ov-over", "Overstay rate (6+ days)", "bi-exclamation-triangle", "orange"),
    ("ov-beds", "Beds occupied on average", "bi-hospital", None),
    ("ov-beddays", "Bed-days used by overstays", "bi-calendar2-week", "orange"),
    ("ov-readm", "Readmitted in past 180 days", "bi-arrow-repeat", None),
]


def layout(**_):
    return html.Div([
        T.page_header("Command Center",
                      "Admissions, stays and bed use across the five facilities, January–December 2012.",
                      icon="bi-grid-1x2"),
        html.Div(className="filter-bar", children=[
            T.field("Facilities", dcc.Dropdown(id="ov-fac", options=[{"label": f"Facility {f}", "value": f} for f in core.FACILITIES],
                                               value=[], multi=True, placeholder="All facilities"), ),
            html.Div(T.field("Admission months", dcc.RangeSlider(id="ov-months", min=1, max=12, step=1, value=[1, 12],
                                                                 marks={i + 1: m for i, m in enumerate(MONTHS)}, allowCross=False, allow_direct_input=False)),
                     className="field wide"),
            html.Div(id="ov-count", className="match-count"),
        ]),
        html.Div(className="kpi-row", children=[T.kpi(label, "–", icon=icon, id_=i, tone=tone) for i, label, icon, tone in KPIS]),
        html.Div(id="ov-insights", className="insights"),
        html.Div(className="grid g-8-4", children=[
            T.card(T.graph("ov-census", 330), title="Beds occupied each day",
                   subtitle="Counted from admission and discharge dates, stacked by facility"),
            T.card(T.graph("ov-fac-bars", 330), title="Average stay by facility",
                   subtitle="Labels show the share of patients who stay 6+ days"),
        ]),
        html.Div(className="grid g-2", children=[
            T.card(T.graph("ov-dist", 300), title="How long patients stay",
                   subtitle="Admissions by length of stay; 6 days or more counts as an overstay"),
            T.card(T.graph("ov-readm-chart", 300), title="Readmissions drive overstays",
                   subtitle="Share of patients staying 6+ days, by readmissions in the past 180 days"),
        ]),
    ])


@callback(
    [Output(f"{i}-value", "children") for i, *_ in KPIS] + [Output(f"{i}-sub", "children") for i, *_ in KPIS] +
    [Output("ov-count", "children"), Output("ov-insights", "children"), Output("ov-census", "figure"),
     Output("ov-fac-bars", "figure"), Output("ov-dist", "figure"), Output("ov-readm-chart", "figure")],
    Input("ov-fac", "value"), Input("ov-months", "value"),
)
def update(facs, months):
    d = data.filter_df(data.DF, facilities=facs, months=months)
    n = len(d)
    if n == 0:
        e = T.empty_fig()
        return ["–"] * 6 + [""] * 6 + ["No admissions match", [], e, e, e, e]

    days_span = max((d["vdate"].max() - d["vdate"].min()).days + 1, 1)
    per_day = n / days_span
    avg = d["lengthofstay"].mean()
    long_share = d["long_stay"].mean()
    beddays_long = d.loc[d["long_stay"] == 1, "lengthofstay"].sum() / d["lengthofstay"].sum()
    readm = (d["rcount"] > 0).mean()

    values = [f"{n:,}", f"{avg:.2f} days", f"{long_share:.1%}", f"{per_day * avg:,.0f}",
              f"{beddays_long:.0%}", f"{readm:.0%}"]
    subs = [f"{per_day:,.0f} a day on average",
            f"median {d['lengthofstay'].median():.0f} days, longest {d['lengthofstay'].max()}",
            f"{int(d['long_stay'].sum()):,} patients stayed 6+ days",
            f"{per_day:,.0f} admissions/day × {avg:.2f} days",
            f"from {long_share:.0%} of patients",
            f"{(d['rcount'] >= 3).mean():.0%} have 3 or more"]

    # ---- insights ----
    by_r = d.groupby("rcount")["long_stay"].mean()
    hi_r = d.loc[d["rcount"] >= 3, "long_stay"].mean()
    fac = d.groupby("facid")["lengthofstay"].mean().sort_values()
    insights = [
        T.insight("bi-arrow-repeat", "Readmissions are the strongest signal",
                  f"{hi_r:.0%} of patients with 3+ readmissions overstay, against {by_r.get(0, np.nan):.0%} of those with none."),
        T.insight("bi-buildings", "Facilities differ",
                  (f"Facility {fac.index[-1]} averages {fac.iloc[-1]:.1f} days per stay, Facility {fac.index[0]} {fac.iloc[0]:.1f} days."
                   if len(fac) > 1 else f"Facility {fac.index[0]} averages {fac.iloc[0]:.1f} days per stay."), "warn"),
        T.insight("bi-pie-chart", "Overstays fill the beds",
                  f"Overstays are {long_share:.0%} of patients but use {beddays_long:.0%} of all bed-days. "
                  f"Catching them early is where planning pays.", "good"),
    ]

    # ---- census ----
    facs_sel = facs or core.FACILITIES
    cen = data.CENSUS
    lo, hi = months or [1, 12]
    cen = cen[(cen.index.month >= lo) & (cen.index.month <= hi)]
    census = T.fig_base(330, hovermode="x unified")
    for f in core.FACILITIES:
        if f not in facs_sel:
            continue
        census.add_trace(go.Scatter(x=cen.index, y=cen[f], name=f"Facility {f}", stackgroup="one",
                                    line=dict(width=1, color="white"), fillcolor=T.FAC_COLORS[f],
                                    hovertemplate="%{y:,.0f} beds"))
    census.update_yaxes(title="Occupied beds", rangemode="tozero")
    census.update_xaxes(dtick="M1", tickformat="%b")
    census.update_layout(legend=dict(traceorder="normal"))

    # ---- facility bars ----
    g = d.groupby("facid").agg(avg=("lengthofstay", "mean"), over=("long_stay", "mean"), n=("eid", "size")).reindex(core.FACILITIES).dropna()
    fb = T.fig_base(330)
    fb.add_trace(go.Bar(y=[f"Facility {f}" for f in g.index], x=g["avg"], orientation="h",
                        marker_color=[T.FAC_COLORS[f] for f in g.index],
                        text=[f"{o:.0%} overstay" for o in g["over"]], textposition="outside", cliponaxis=False,
                        textfont=dict(color=T.INK2, size=11),
                        customdata=np.c_[g["n"], g["over"]],
                        hovertemplate="%{y}<br>Average stay %{x:.2f} days<br>%{customdata[0]:,} admissions"
                                      "<br>%{customdata[1]:.1%} stay 6+ days<extra></extra>"))
    fb.update_xaxes(title="Average stay (days)", range=[0, g["avg"].max() * 1.45], showgrid=True, showline=False)
    fb.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=8)
    fb.update_layout(showlegend=False, bargap=0.35)

    # ---- LOS distribution ----
    vc = d["lengthofstay"].value_counts().sort_index()
    dist = T.fig_base(300)
    for name, mask, color in (("Under 6 days", vc.index < 6, T.SHORT_C), ("6+ days (overstay)", vc.index >= 6, T.LONG_C)):
        dist.add_trace(go.Bar(x=vc.index[mask], y=vc.values[mask], name=name, marker_color=color,
                              hovertemplate="%{x} days: %{y:,} admissions<extra></extra>"))
    dist.update_xaxes(title="Length of stay (days)", dtick=1)
    dist.update_yaxes(title="Admissions")
    dist.update_layout(bargap=0.18)

    # ---- readmissions ----
    r = d.groupby("rcount").agg(over=("long_stay", "mean"), avg=("lengthofstay", "mean"), n=("eid", "size")).reindex(range(6)).dropna()
    rc = T.fig_base(300)
    rc.add_trace(go.Bar(x=["0", "1", "2", "3", "4", "5+"][: len(r)] if len(r) == 6 else [("5+" if i == 5 else str(i)) for i in r.index],
                        y=r["over"], marker_color=T.LONG_C,
                        text=[f"{v:.0%}" for v in r["over"]], textposition="outside", cliponaxis=False,
                        textfont=dict(color=T.INK2, size=11),
                        customdata=np.c_[r["avg"], r["n"]],
                        hovertemplate="%{x} readmissions<br>%{y:.1%} stay 6+ days<br>Average stay %{customdata[0]:.2f} days"
                                      "<br>%{customdata[1]:,} admissions<extra></extra>"))
    rc.update_yaxes(title="Share staying 6+ days", tickformat=".0%", range=[0, 1.12])
    rc.update_xaxes(title="Readmissions in the past 180 days")
    rc.update_layout(showlegend=False)

    count = html.Span(["Showing ", html.B(f"{n:,}"), " admissions"])
    return values + subs + [count, insights, census, fb, dist, rc]
