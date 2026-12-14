"""Live admissions: patients arrive one after another and both models score each one on arrival.

The stream replays 2012 admissions that neither model was trained on, in arrival order, so every
prediction is a genuine out-of-sample call. Real outcomes are only revealed once a patient's
discharge date has passed on the simulated clock, the way they would be in a hospital.
"""
import threading
import uuid
from collections import OrderedDict

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, ctx, dcc, html

from src import core, data
from src import theme as T

dash.register_page(__name__, path="/live", name="Live Admissions", order=2)

SESSIONS: "OrderedDict[str, LiveState]" = OrderedDict()
_LOCK = threading.Lock()
FEED_START = pd.Timestamp("2012-03-01")   # the stream starts here...
HISTORY_DAYS = 28                          # ...with four weeks of earlier arrivals already on the board
WINDOW = 150                               # most recent arrivals used for drift checks
_POOL_DATES = data.DF.loc[data.LIVE_POOL, "vdate"].to_numpy()


class LiveState:
    def __init__(self):
        self.cursor = 0
        self.records: list[dict] = []
        self.rng = np.random.default_rng(core.SEED)
        self.last_batch = 0
        self.history = 0

    def advance(self, k: int, scenario: str):
        pool = data.LIVE_POOL
        if self.cursor >= len(pool):
            return 0
        idx = pool[self.cursor: self.cursor + k]
        self.cursor += len(idx)
        X = data.X.loc[idx].copy()
        simulated = np.zeros(len(idx), dtype=bool)
        if scenario == "surge":
            # Readmission surge: 70% of arrivals come back with 1-3 more readmissions than recorded
            hit = self.rng.random(len(idx)) < 0.7
            X.loc[hit, "rcount"] = np.minimum(5, X.loc[hit, "rcount"] + self.rng.integers(1, 4, hit.sum()))
            simulated = hit & (X["rcount"].to_numpy() != data.X.loc[idx, "rcount"].to_numpy())
        days, prob = core.predict(X)
        contrib, _ = core.explain_stay(X)
        rows = data.DF.loc[idx]
        for j, (i, r) in enumerate(rows.iterrows()):
            label, tone, icon = core.status_for(prob[j], data.THR)
            self.records.append({
                "n": len(self.records) + 1, "pos": int(i), "eid": int(r["eid"]),
                "vdate": r["vdate"], "discharged": r["discharged"], "facid": r["facid"],
                "gender": r["gender"], "rcount": int(X.iloc[j]["rcount"]), "conditions": int(r["num_conditions"]),
                "pred": float(days[j]), "prob": float(prob[j]), "flag": bool(prob[j] >= data.THR),
                "label": label, "tone": tone, "icon": icon,
                "reasons": [t for t, _ in core.top_reasons(contrib[j], X.iloc[j])],
                "actual": None if simulated[j] else int(r["lengthofstay"]),
                "recorded": int(r["lengthofstay"]),
                "simulated": bool(simulated[j]),
            })
        self.last_batch = len(idx)
        return len(idx)


def get_state(sid: str, reset=False) -> LiveState:
    with _LOCK:
        if reset or sid not in SESSIONS:
            st = LiveState()
            lo = int(np.searchsorted(_POOL_DATES, (FEED_START - pd.Timedelta(days=HISTORY_DAYS)).to_datetime64()))
            hi = int(np.searchsorted(_POOL_DATES, FEED_START.to_datetime64()))
            st.cursor = lo
            st.advance(hi - lo, "normal")
            st.history = len(st.records)
            st.last_batch = 0
            SESSIONS[sid] = st
            while len(SESSIONS) > 40:
                SESSIONS.popitem(last=False)
        SESSIONS.move_to_end(sid)
        return SESSIONS[sid]


KPIS = [
    ("lv-n", "Admitted today", "bi-person-plus", None),
    ("lv-flag", "Flagged for discharge planning today", "bi-flag", "orange"),
    ("lv-beds", "Beds occupied now (predicted)", "bi-hospital", None),
    ("lv-dis", "Discharges expected tomorrow", "bi-box-arrow-right", "good"),
    ("lv-alerts", "High-risk alerts today", "bi-exclamation-octagon", "critical"),
]


def layout(**_):
    sid = str(uuid.uuid4())
    return html.Div([
        dcc.Store(id="lv-sid", data=sid),
        dcc.Interval(id="lv-interval", interval=1500, disabled=False),
        T.page_header(
            "Live Admissions",
            "New admissions stream in and both models score each patient on arrival: predicted stay, "
            "overstay risk and the reasons behind it. The feed replays 2012 patients that neither model was trained on.",
            icon="bi-broadcast"),
        html.Div(className="filter-bar", children=[
            html.Button(id="lv-play", n_clicks=0, className="btn-app btn-danger-app",
                        children=[html.I(className="bi bi-pause-fill"), "Pause"]),
            T.field("Arrivals per tick", dbc.RadioItems(
                id="lv-speed", value=3, className="btn-group",
                inputClassName="btn-check", labelClassName="btn btn-sm btn-outline-secondary",
                labelCheckedClassName="active",
                options=[{"label": "1", "value": 1}, {"label": "3", "value": 3}, {"label": "8", "value": 8}])),
            T.field("Scenario", dbc.RadioItems(
                id="lv-scenario", value="normal", className="btn-group",
                inputClassName="btn-check", labelClassName="btn btn-sm btn-outline-secondary",
                labelCheckedClassName="active",
                options=[{"label": "Normal replay", "value": "normal"},
                         {"label": "Readmission surge", "value": "surge"}])),
            html.Button([html.I(className="bi bi-arrow-counterclockwise"), "Restart"], id="lv-reset",
                        n_clicks=0, className="btn-app"),
            html.Div(id="lv-banner", className="live-banner ms-auto"),
        ]),
        html.Div(className="kpi-row", children=[T.kpi(l, "–", icon=ic, id_=i, tone=t) for i, l, ic, t in KPIS]),
        html.Div(className="grid g-7-5", children=[
            T.card(html.Div(id="lv-feed", className="feed-scroll"), title="Incoming admissions",
                   subtitle="Newest first. Each row is scored by both models the moment it arrives"),
            T.card(html.Div(id="lv-alerts-list", className="alert-list"), title="Discharge-planning alerts",
                   subtitle="Flagged patients and the three factors pushing hardest toward a long stay"),
        ]),
        html.Div(className="grid g-2", children=[
            T.card(T.graph("lv-stream", 300), title="Overstay risk of each arrival",
                   subtitle="Last 250 patients. Patients above the dashed cut-off are flagged"),
            T.card(T.graph("lv-census", 300), title="Bed demand from streamed patients",
                   subtitle="Predicted beds occupied, two weeks back and two weeks ahead of the simulated date"),
        ]),
        T.card(html.Div(id="lv-monitor", className="monitor-row"), title="Model monitoring",
               subtitle="Accuracy is checked as patients are discharged on the simulated clock. "
                        "Drift compares the last 150 arrivals with the training data (PSI)"),
    ])


@callback(Output("lv-interval", "disabled"), Output("lv-play", "children"), Output("lv-play", "className"),
          Input("lv-play", "n_clicks"), State("lv-interval", "disabled"), prevent_initial_call=True)
def toggle(_, disabled):
    now_disabled = not disabled
    if now_disabled:
        return True, [html.I(className="bi bi-play-fill"), "Resume"], "btn-app btn-primary-app"
    return False, [html.I(className="bi bi-pause-fill"), "Pause"], "btn-app btn-danger-app"


def _psi(actual_share, expected_share):
    a = np.clip(actual_share, 1e-4, None)
    e = np.clip(expected_share, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _drift_tile(name, psi):
    if psi < 0.1:
        badge = T.status_badge("Stable", "good", "bi-check-circle-fill")
    elif psi < 0.25:
        badge = T.status_badge("Moderate shift", "warning", "bi-exclamation-circle-fill")
    else:
        badge = T.status_badge("Major shift", "critical", "bi-exclamation-octagon-fill")
    return html.Div(className="monitor", children=[
        html.Div(name, className="monitor-k"), html.Div(f"PSI {psi:.2f}", className="monitor-v"), badge])


def _metric_tile(name, value, sub):
    return html.Div(className="monitor", children=[
        html.Div(name, className="monitor-k"), html.Div(value, className="monitor-v"), html.Div(sub, className="monitor-s")])


@callback(
    [Output(f"{i}-value", "children") for i, *_ in KPIS] + [Output(f"{i}-sub", "children") for i, *_ in KPIS] +
    [Output("lv-banner", "children"), Output("lv-feed", "children"), Output("lv-alerts-list", "children"),
     Output("lv-stream", "figure"), Output("lv-census", "figure"), Output("lv-monitor", "children")],
    Input("lv-interval", "n_intervals"), Input("lv-reset", "n_clicks"), Input("lv-interval", "disabled"),
    State("lv-sid", "data"), State("lv-speed", "value"), State("lv-scenario", "value"),
)
def tick(n_int, _reset, paused, sid, speed, scenario):
    trig = ctx.triggered_id
    st = get_state(sid, reset=(trig == "lv-reset"))
    if trig == "lv-interval" and n_int:
        with _LOCK:
            st.advance(int(speed or 3), scenario or "normal")
    elif trig != "lv-interval":
        st.last_batch = 0

    R = pd.DataFrame(st.records)
    clock = R["vdate"].max()
    n = len(R)
    flagged = int(R["flag"].sum())
    pred_out = R["vdate"] + pd.to_timedelta(R["pred"].round().clip(lower=1), unit="D")
    in_bed = R[(R["vdate"] <= clock) & (pred_out > clock)]
    act_out = R["vdate"] + pd.to_timedelta(R["recorded"], unit="D")
    act_bed = int(((R["vdate"] <= clock) & (act_out > clock)).sum())
    tomorrow = clock + pd.Timedelta(days=1)
    dis_tomorrow = R[(pred_out == tomorrow)]
    today = R[R["vdate"] == clock]
    streamed = n - st.history

    values = [f"{len(today):,}", f"{int(today['flag'].sum()):,}", f"{len(in_bed):,}", f"{len(dis_tomorrow):,}",
              f"{int((today['tone'] == 'critical').sum()):,}"]
    subs = [f"{st.last_batch} just arrived · {streamed:,} since the feed started" if st.last_batch
            else f"{streamed:,} since the feed started",
            f"{flagged / n:.0%} of all arrivals (cut-off {data.THR:.2f})",
            f"actual census {act_bed:,}" + (" (recorded, pre-surge)" if R["simulated"].any() else ""),
            f"busiest: Facility {dis_tomorrow['facid'].value_counts().idxmax()}" if len(dis_tomorrow) else "none predicted",
            "overstay risk of 80% or more"]

    done = st.cursor >= len(data.LIVE_POOL)
    state_badge = html.Span("Finished" if done else ("Paused" if paused else "Live"),
                            className=f"live-state {'off' if (paused or done) else 'on'}")
    banner = [state_badge, html.Span(["Simulated date ", html.Span(clock.strftime("%a %d %b %Y"), className="live-clock")])]
    if scenario == "surge":
        banner.append(T.status_badge("Surge scenario", "serious", "bi-lightning-charge-fill"))

    # ---- feed table ----
    last = R.tail(16).iloc[::-1]
    new_from = n - st.last_batch
    rows = []
    for _, r in last.iterrows():
        pct = r["prob"] * 100
        color = T.STATUS[r["tone"]]
        rows.append(html.Tr(className="new" if r["n"] > new_from else "", children=[
            html.Td(f"#{r['eid']}", className="fw-semibold"),
            html.Td(html.Span(r["facid"], className="fac-chip", style={"background": T.FAC_COLORS[r["facid"]],
                                                                       "color": "#0b0b0b" if r["facid"] == "D" else "#fff"})),
            html.Td(f"{'5+' if r['rcount'] >= 5 else r['rcount']}" + (" ⚡" if r["simulated"] else "")),
            html.Td(r["conditions"]),
            html.Td(f"{r['pred']:.1f} d", className="fw-semibold"),
            html.Td([html.Span(className="riskbar", children=[
                html.Span(style={"width": f"{pct:.0f}%", "background": color}),
                html.I(style={"left": f"{data.THR * 100:.0f}%"})]), f"{pct:.0f}%"]),
            html.Td(T.status_badge(r["label"], r["tone"], r["icon"])),
        ]))
    feed = html.Table(className="feed-table", children=[
        html.Thead(html.Tr([html.Th("Patient"), html.Th("Facility"), html.Th("Readmits"), html.Th("Conditions"),
                            html.Th("Pred. stay"), html.Th("Overstay risk"), html.Th("Status")])),
        html.Tbody(rows)])

    # ---- alerts ----
    fl = R[R["flag"]].tail(12).iloc[::-1]
    if len(fl) == 0:
        alert_items = [html.Div("No flagged patients yet.", className="muted")]
    else:
        alert_items = [html.Div(className=f"alert-item {'serious' if r['tone'] == 'serious' else ''}", children=[
            html.Div(className="alert-top", children=[
                html.Span(f"Patient #{r['eid']}", className="alert-name"),
                T.status_badge(f"{r['prob']:.0%} risk", r["tone"], r["icon"])]),
            html.Div(f"Facility {r['facid']} · admitted {r['vdate']:%d %b} · predicted {r['pred']:.1f} days "
                     f"(discharge ~{(r['vdate'] + pd.Timedelta(days=round(r['pred']))):%d %b})", className="alert-meta"),
            html.Div(["Why: "] + [html.Span(t) for t in r["reasons"]], className="alert-why"),
        ]) for _, r in fl.iterrows()]

    # ---- risk stream ----
    W = R.tail(250)
    stream = T.fig_base(300)
    for name, m, color in (("Not flagged", ~W["flag"], T.SHORT_C), ("Flagged", W["flag"], T.LONG_C)):
        s = W[m]
        stream.add_trace(go.Scatter(
            x=s["n"], y=s["prob"], mode="markers", name=name,
            marker=dict(size=8, color=color, line=dict(width=1.5, color="white")),
            customdata=np.c_[s["eid"], s["facid"], s["pred"], s["rcount"]],
            hovertemplate="Patient #%{customdata[0]} · Facility %{customdata[1]}<br>Risk %{y:.0%} · "
                          "predicted %{customdata[2]:.1f} days<br>%{customdata[3]} readmissions<extra></extra>"))
    stream.add_hline(y=data.THR, line=dict(color=T.INK, width=1, dash="dash"),
                     annotation_text=f"cut-off {data.THR:.2f}", annotation_position="top left",
                     annotation_font=dict(size=11, color=T.INK2))
    stream.update_yaxes(title="Probability of 6+ day stay", tickformat=".0%", range=[-0.03, 1.05])
    stream.update_xaxes(title="Arrival number")

    # ---- bed demand ----
    days = pd.date_range(clock - pd.Timedelta(days=14), clock + pd.Timedelta(days=14), freq="D")
    v = R["vdate"].to_numpy()
    pred_end = (R["vdate"] + pd.to_timedelta(R["pred"].round().clip(lower=1), unit="D")).to_numpy()
    pred_c = [int(((v <= d) & (pred_end > d)).sum()) for d in days.to_numpy()]
    act_end = (R["vdate"] + pd.to_timedelta(R["recorded"], unit="D")).to_numpy()
    kv = v
    past = days[days <= clock]
    act_c = [int(((kv <= d) & (act_end > d)).sum()) for d in past.to_numpy()]
    census = T.fig_base(300, hovermode="x unified")
    census.add_trace(go.Scatter(x=past, y=act_c, name="Actual (recorded stays)" if R["simulated"].any() else "Actual", mode="lines", line=dict(color=T.INK, width=2),
                                hovertemplate="%{y} beds"))
    census.add_trace(go.Scatter(x=days, y=pred_c, name="Predicted by the model", mode="lines",
                                line=dict(color=T.BLUE, width=2), hovertemplate="%{y} beds"))
    census.add_vline(x=clock, line=dict(color=T.AXIS, width=1))
    census.add_annotation(x=clock, y=0, yref="paper", text=" today", showarrow=False, yanchor="bottom",
                          xanchor="left", font=dict(size=11, color=T.INK2))
    census.update_yaxes(title="Beds occupied", rangemode="tozero")
    census.update_xaxes(tickformat="%d %b")

    # ---- monitoring ----
    out = R[R["actual"].notna() & ((R["vdate"] + pd.to_timedelta(R["actual"].fillna(0), unit="D")) <= clock)]
    tiles = []
    if len(out) >= 5:
        mae = (out["pred"] - out["actual"]).abs().mean()
        long_ = out["actual"] >= 6
        tp = int((out["flag"] & long_).sum())
        recall = tp / long_.sum() if long_.sum() else np.nan
        prec = tp / out["flag"].sum() if out["flag"].sum() else np.nan
        tiles += [
            _metric_tile("Outcomes revealed", f"{len(out):,}", "patients discharged so far"),
            _metric_tile("Average error", f"{mae:.2f} days", f"test set: {data.META['metrics']['los']['MAE']:.2f} days"),
            _metric_tile("Overstays caught", f"{recall:.0%}" if recall == recall else "–",
                         f"test set: {data.META['metrics']['stay']['recall']:.0%}"),
            _metric_tile("Flags that were right", f"{prec:.0%}" if prec == prec else "–",
                         f"test set: {data.META['metrics']['stay']['precision']:.0%}"),
        ]
    else:
        tiles.append(_metric_tile("Outcomes revealed", f"{len(out)}", "waiting for the first discharges"))
    Wd = R.tail(WINDOW)
    rc_share = Wd["rcount"].value_counts(normalize=True).reindex(range(6), fill_value=0).to_numpy()
    cond_share = Wd["conditions"].clip(upper=4).value_counts(normalize=True).reindex(range(5), fill_value=0).to_numpy()
    fac_share = Wd["facid"].value_counts(normalize=True).reindex(core.FACILITIES, fill_value=0).to_numpy()
    tiles += [_drift_tile("Readmission mix", _psi(rc_share, data.RCOUNT_DIST)),
              _drift_tile("Condition mix", _psi(cond_share, data.COND_DIST)),
              _drift_tile("Facility mix", _psi(fac_share, data.FAC_DIST))]

    return values + subs + [banner, feed, alert_items, stream, census, tiles]
