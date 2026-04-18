"""
India Catastrophe Risk Dashboard — Streamlit App
================================================
Run with:  streamlit run app.py
Author:    Yogesh Dhaliya | yogeshdhaliyaa@gmail.com
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json, os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="India CAT Risk Dashboard",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

.main { background: #0D0F14; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
.sidebar .sidebar-content { background: #11141C; }

/* KPI Cards */
.kpi-row { display: flex; gap: 14px; margin-bottom: 1.2rem; flex-wrap: wrap; }
.kpi-card {
    background: #13161E; border: 1px solid rgba(205,177,95,0.2);
    border-radius: 8px; padding: 16px 20px; flex: 1; min-width: 140px;
}
.kpi-num { font-family: 'JetBrains Mono', monospace; font-size: 24px; font-weight: 700; color: #CDB15F; line-height: 1; }
.kpi-label { font-size: 11px; color: #7A7A8A; margin-top: 5px; text-transform: uppercase; letter-spacing: 0.07em; }
.kpi-sub { font-size: 11px; color: #5CBF7F; margin-top: 2px; }

.section-title { font-size: 16px; font-weight: 700; color: #E8E6E0; margin: 1.2rem 0 0.6rem 0; }
.insight-box {
    background: rgba(205,177,95,0.07); border-left: 3px solid #CDB15F;
    border-radius: 0 6px 6px 0; padding: 12px 16px; font-size: 13px;
    color: #E8CF8A; margin: 10px 0;
}
div[data-testid="stMetric"] { background: #13161E; border-radius: 8px; padding: 12px 16px; border: 1px solid rgba(255,255,255,0.06); }
div[data-testid="stMetric"] label { color: #7A7A8A !important; font-size: 11px !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #CDB15F !important; font-size: 22px !important; font-family: 'JetBrains Mono', monospace !important; }
</style>
""", unsafe_allow_html=True)

# ── Color Palette ─────────────────────────────────────────────────────────────
GOLD    = "#CDB15F"; BG = "#0D0F14"; SURFACE = "#13161E"; TEXT = "#E8E6E0"; MUTED = "#7A7A8A"
PERIL_COLORS = {
    "Flood": "#5C9BE0", "Cyclone": "#CDB15F",
    "Earthquake": "#E05C5C", "Drought": "#E0BA5C", "Landslide": "#5CBF7F",
}
LAYOUT = dict(
    template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=SURFACE,
    font=dict(family="Sora, sans-serif", color=TEXT, size=11),
    margin=dict(l=50, r=20, t=50, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)

# ── Data Loading ──────────────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

@st.cache_data
def load_data():
    hist  = pd.read_csv(os.path.join(BASE, "data/historical_events.csv"), parse_dates=["date"])
    stoch = pd.read_csv(os.path.join(BASE, "data/stochastic_catalog.csv"))
    with open(os.path.join(BASE, "assets/india_states.geojson")) as f:
        geo = json.load(f)
    return hist, stoch, geo

@st.cache_data
def compute_ep(stoch_df, peril_filter=None):
    d = stoch_df if peril_filter is None else stoch_df[stoch_df.peril == peril_filter]
    N = d.sim_year.nunique()
    all_yr = pd.DataFrame({"sim_year": range(1, N+1)})

    oep = d.groupby("sim_year")["loss_cr"].max().reset_index(name="loss_cr")
    oep = all_yr.merge(oep, on="sim_year", how="left").fillna(0)
    oep_s = np.sort(oep["loss_cr"].values)[::-1]
    oep_ep = np.arange(1, len(oep_s)+1) / (N+1)

    aep = d.groupby("sim_year")["loss_cr"].sum().reset_index(name="loss_cr")
    aep = all_yr.merge(aep, on="sim_year", how="left").fillna(0)
    aep_s = np.sort(aep["loss_cr"].values)[::-1]
    aep_ep = np.arange(1, len(aep_s)+1) / (N+1)

    return (
        pd.DataFrame({"loss_cr": oep_s, "ep": oep_ep, "rp": 1/oep_ep}),
        pd.DataFrame({"loss_cr": aep_s, "ep": aep_ep, "rp": 1/aep_ep}),
    )

hist, stoch, geo = load_data()
N_SIM = stoch.sim_year.nunique()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='padding:16px 0 8px;'>
      <div style='font-family:JetBrains Mono,monospace;font-size:13px;color:{GOLD};font-weight:600;'>🌊 India CAT Risk</div>
      <div style='font-size:11px;color:{MUTED};margin-top:2px;'>Catastrophe Modelling Dashboard</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio("Navigate", [
        "📊 Overview & Trends",
        "📈 EP Curves",
        "🔁 Return Periods",
        "💰 AAL Calculator",
        "🗺️ Risk Map",
    ])

    st.markdown("---")
    st.markdown(f"<div style='font-size:11px;color:{MUTED};'>Filters</div>", unsafe_allow_html=True)
    peril_sel = st.multiselect("Perils", list(PERIL_COLORS.keys()), default=list(PERIL_COLORS.keys()))
    state_sel = st.multiselect("States", sorted(hist.state.unique()), default=[])
    yr_range  = st.slider("Year Range", 2000, 2024, (2000, 2024))

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:11px;color:{MUTED};line-height:1.6;'>
    <b style='color:{TEXT};'>Author:</b> Yogesh Dhaliya<br>
    <b style='color:{TEXT};'>Methodology:</b> Stochastic CAT<br>
    <b style='color:{TEXT};'>Sim Years:</b> {N_SIM:,}<br>
    <b style='color:{TEXT};'>Events:</b> {len(hist):,} historical<br>
    </div>
    """, unsafe_allow_html=True)

# ── Filter data ───────────────────────────────────────────────────────────────
mask = (
    hist.peril.isin(peril_sel) &
    hist.year.between(yr_range[0], yr_range[1])
)
if state_sel:
    mask &= hist.state.isin(state_sel)
hf = hist[mask]

stoch_mask = stoch.peril.isin(peril_sel)
if state_sel:
    stoch_mask &= stoch.state.isin(state_sel)
sf = stoch[stoch_mask]

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW & TRENDS
# ═══════════════════════════════════════════════════════════════════════════════
if "Overview" in page:
    st.markdown(f"<h1 style='color:{TEXT};font-size:22px;font-weight:700;'>India Catastrophe Risk — Overview & Trends</h1>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:13px;color:{MUTED};margin-bottom:1.5rem;'>25-year historical catalogue · {len(hf):,} filtered events · {yr_range[0]}–{yr_range[1]}</div>", unsafe_allow_html=True)

    # KPIs
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.metric("Total Events", f"{len(hf):,}")
    with c2: st.metric("Total Loss", f"₹{hf.loss_cr.sum()/1_00_000:.1f}L Cr")
    with c3: st.metric("Avg Event Loss", f"₹{hf.loss_cr.mean():,.0f} Cr")
    with c4: st.metric("Max Single Event", f"₹{hf.loss_cr.max():,.0f} Cr")
    with c5: st.metric("Total Deaths", f"{hf.deaths.sum():,}")

    st.markdown("<div class='section-title'>Annual Loss by Peril</div>", unsafe_allow_html=True)
    annual = hf.groupby(["year","peril"])["loss_cr"].sum().reset_index()
    ann_tot = hf.groupby("year")["loss_cr"].sum().reset_index()
    roll5 = ann_tot["loss_cr"].rolling(5, center=True).mean()

    fig = make_subplots(rows=2, cols=1, subplot_titles=["By Peril (Stacked)", "Total + 5-yr Rolling Avg"],
                        vertical_spacing=0.12, row_heights=[0.55,0.45])
    for peril in peril_sel:
        d = annual[annual.peril==peril]
        fig.add_trace(go.Bar(x=d.year, y=d.loss_cr, name=peril,
                             marker_color=PERIL_COLORS[peril],
                             hovertemplate=f"{peril}: ₹%{{y:,.0f}} Cr"), row=1, col=1)
    fig.add_trace(go.Bar(x=ann_tot.year, y=ann_tot.loss_cr, name="Total",
                         marker_color=MUTED, opacity=0.4, showlegend=False,
                         hovertemplate="₹%{y:,.0f} Cr"), row=2, col=1)
    fig.add_trace(go.Scatter(x=ann_tot.year, y=roll5, mode="lines", name="5yr Avg",
                             line=dict(color=GOLD, width=2.5),
                             hovertemplate="₹%{y:,.0f} Cr"), row=2, col=1)
    fig.update_layout(**LAYOUT, barmode="stack", height=520, showlegend=True)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.04)", title_text="₹ Crore")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-title'>Loss by Peril (Total)</div>", unsafe_allow_html=True)
        peril_total = hf.groupby("peril")["loss_cr"].sum().reset_index().sort_values("loss_cr", ascending=False)
        fig2 = go.Figure(go.Pie(
            labels=peril_total.peril, values=peril_total.loss_cr,
            marker=dict(colors=[PERIL_COLORS[p] for p in peril_total.peril]),
            hole=0.45, textfont=dict(size=11),
            hovertemplate="%{label}: ₹%{value:,.0f} Cr (%{percent})<extra></extra>",
        ))
        fig2.update_layout(**LAYOUT, height=320, showlegend=True)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown("<div class='section-title'>Monthly Seasonality</div>", unsafe_allow_html=True)
        month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                       7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        monthly = hf.groupby(["month","peril"])["loss_cr"].sum().reset_index()
        fig3 = go.Figure()
        for peril in peril_sel:
            d = monthly[monthly.peril==peril].sort_values("month")
            fig3.add_trace(go.Scatter(
                x=[month_names[m] for m in d.month], y=d.loss_cr,
                mode="lines+markers", name=peril,
                line=dict(color=PERIL_COLORS[peril], width=2),
                marker=dict(size=5),
            ))
        fig3.update_layout(**LAYOUT, height=320, yaxis_title="₹ Crore")
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("<div class='section-title'>Top 10 Loss Events</div>", unsafe_allow_html=True)
    top10 = hf.nlargest(10,"loss_cr")[["year","state","peril","loss_cr","deaths"]].copy()
    top10["loss_cr"] = top10["loss_cr"].map(lambda x: f"₹{x:,.0f} Cr")
    top10.index = range(1,11)
    top10.columns = ["Year","State","Peril","Loss","Deaths"]
    st.dataframe(top10, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EP CURVES
# ═══════════════════════════════════════════════════════════════════════════════
elif "EP Curves" in page:
    st.markdown(f"<h1 style='color:{TEXT};font-size:22px;font-weight:700;'>Exceedance Probability (EP) Curves</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class='insight-box'>
    <b>EP Curve Methodology:</b> 10,000 stochastic simulated years → annual loss aggregation → rank-ordering → EP = rank / (N+1)<br>
    <b>OEP</b> = Occurrence EP (max single event per year) &nbsp;|&nbsp; <b>AEP</b> = Aggregate EP (sum of all events per year)
    </div>
    """, unsafe_allow_html=True)

    curve_type = st.radio("Curve Type", ["OEP vs AEP (Portfolio)", "By Peril (OEP)", "By Peril (AEP)"], horizontal=True)

    all_oep, all_aep = compute_ep(sf)

    if "OEP vs AEP" in curve_type:
        fig = go.Figure()
        for df_ep, label, color, dash in [
            (all_oep, "OEP (Occurrence)", GOLD, "solid"),
            (all_aep, "AEP (Aggregate)", "#5C9BE0", "dash"),
        ]:
            d = df_ep[df_ep.ep > 1e-4]
            fig.add_trace(go.Scatter(
                x=d.loss_cr, y=d.ep, mode="lines", name=label,
                line=dict(color=color, width=2.5, dash=dash),
                hovertemplate="Loss: ₹%{x:,.0f} Cr<br>EP: %{y:.4f}<br>RP: %{customdata:.0f} yrs<extra></extra>",
                customdata=d.rp,
            ))
        for rp in [50,100,250,500]:
            ep_val = 1/rp
            idx = (all_oep["ep"] - ep_val).abs().idxmin()
            lv  = all_oep.loc[idx,"loss_cr"]
            fig.add_annotation(x=lv, y=ep_val,
                text=f"1-in-{rp}yr<br>₹{lv/1000:.0f}K Cr",
                showarrow=True, arrowhead=2, arrowcolor=MUTED,
                font=dict(size=9,color=TEXT), bgcolor=SURFACE, bordercolor=MUTED,
                borderwidth=0.5, ax=50, ay=-30)
        fig.update_layout(**LAYOUT, height=520,
            title_text="Portfolio EP Curves — All Selected Perils",
            xaxis_title="Annual Loss (₹ Crore)", yaxis_title="Exceedance Probability",
            yaxis_type="log", xaxis=dict(gridcolor="rgba(255,255,255,0.04)"))
        st.plotly_chart(fig, use_container_width=True)

    else:
        ct = "oep" if "OEP" in curve_type else "aep"
        fig = go.Figure()
        for peril in peril_sel:
            oep, aep = compute_ep(stoch[stoch.peril==peril])
            d = (oep if ct=="oep" else aep)
            d = d[d.ep > 1e-4]
            fig.add_trace(go.Scatter(
                x=d.loss_cr, y=d.ep, mode="lines", name=peril,
                line=dict(color=PERIL_COLORS[peril], width=2),
                hovertemplate=f"<b>{peril}</b><br>₹%{{x:,.0f}} Cr | EP: %{{y:.4f}} | RP: %{{customdata:.0f}} yr<extra></extra>",
                customdata=d.rp,
            ))
        title = "OEP" if ct=="oep" else "AEP"
        fig.update_layout(**LAYOUT, height=520,
            title_text=f"{title} Curves by Peril",
            xaxis_title="Loss (₹ Crore)", yaxis_title="Exceedance Probability",
            yaxis_type="log", xaxis=dict(gridcolor="rgba(255,255,255,0.04)"))
        st.plotly_chart(fig, use_container_width=True)

    # Comparison table
    st.markdown("<div class='section-title'>EP Curve Table — Selected Return Periods</div>", unsafe_allow_html=True)
    rp_list = [10,25,50,100,200,250,500]
    rows = []
    for peril in peril_sel:
        oep_p, aep_p = compute_ep(stoch[stoch.peril==peril])
        row = {"Peril": peril}
        for rp in rp_list:
            ep = 1/rp
            idx_o = (oep_p.ep - ep).abs().idxmin()
            idx_a = (aep_p.ep - ep).abs().idxmin()
            row[f"OEP {rp}yr"] = f"₹{oep_p.loc[idx_o,'loss_cr']/1000:.1f}K"
            row[f"AEP {rp}yr"] = f"₹{aep_p.loc[idx_a,'loss_cr']/1000:.1f}K"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).set_index("Peril"), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — RETURN PERIODS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Return Period" in page:
    st.markdown(f"<h1 style='color:{TEXT};font-size:22px;font-weight:700;'>Return Period Analysis</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class='insight-box'>
    <b>Return Period</b> = 1 / Exceedance Probability. A 1-in-100 year event has a <b>1% annual probability</b> — not that it occurs exactly once per century.
    Used in: PML reporting, reinsurance attachment/exhaustion pricing, capital modelling (Solvency II, ICS).
    </div>
    """, unsafe_allow_html=True)

    rp_input = st.slider("Select Return Period (years)", 10, 1000, 100, step=10)
    ep_val = 1 / rp_input

    oep_all, aep_all = compute_ep(sf)
    idx_o = (oep_all.ep - ep_val).abs().idxmin()
    idx_a = (aep_all.ep - ep_val).abs().idxmin()
    oep_loss = oep_all.loc[idx_o,"loss_cr"]
    aep_loss = aep_all.loc[idx_a,"loss_cr"]

    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric(f"OEP 1-in-{rp_input}yr", f"₹{oep_loss/1000:.1f}K Cr")
    with c2: st.metric(f"AEP 1-in-{rp_input}yr", f"₹{aep_loss/1000:.1f}K Cr")
    with c3: st.metric("AEP / OEP Ratio", f"{aep_loss/oep_loss:.2f}x")
    with c4: st.metric("Annual Prob.", f"{ep_val*100:.2f}%")

    # Grouped bar at multiple RPs
    rp_sel = [25, 50, 100, 200, 250, 500]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["All Perils Portfolio","By Peril at Selected RP"])

    oep_vals, aep_vals = [], []
    for rp in rp_sel:
        ep = 1/rp
        io = (oep_all.ep - ep).abs().idxmin()
        ia = (aep_all.ep - ep).abs().idxmin()
        oep_vals.append(oep_all.loc[io,"loss_cr"])
        aep_vals.append(aep_all.loc[ia,"loss_cr"])

    fig.add_trace(go.Bar(x=[f"{r}yr" for r in rp_sel], y=oep_vals, name="OEP",
                         marker_color=GOLD,
                         text=[f"₹{v/1000:.1f}K" for v in oep_vals], textposition="outside"), row=1,col=1)
    fig.add_trace(go.Bar(x=[f"{r}yr" for r in rp_sel], y=aep_vals, name="AEP",
                         marker_color="#5C9BE0",
                         text=[f"₹{v/1000:.1f}K" for v in aep_vals], textposition="outside"), row=1,col=1)

    peril_oep_at_rp = []
    for peril in peril_sel:
        oep_p, _ = compute_ep(stoch[stoch.peril==peril])
        idx = (oep_p.ep - ep_val).abs().idxmin()
        peril_oep_at_rp.append(oep_p.loc[idx,"loss_cr"])

    fig.add_trace(go.Bar(x=peril_sel, y=peril_oep_at_rp, name=f"OEP {rp_input}yr",
                         marker=dict(color=[PERIL_COLORS[p] for p in peril_sel]),
                         text=[f"₹{v/1000:.1f}K" for v in peril_oep_at_rp], textposition="outside",
                         showlegend=False), row=1,col=2)

    fig.update_layout(**LAYOUT, barmode="group", height=440)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.04)", title_text="₹ Crore")
    st.plotly_chart(fig, use_container_width=True)

    # Heatmap
    st.markdown("<div class='section-title'>Return Period Loss Heatmap (OEP, ₹ K Cr)</div>", unsafe_allow_html=True)
    matrix = []
    for peril in peril_sel:
        oep_p, _ = compute_ep(stoch[stoch.peril==peril])
        row_vals = []
        for rp in rp_sel:
            ep = 1/rp
            idx = (oep_p.ep - ep).abs().idxmin()
            row_vals.append(round(oep_p.loc[idx,"loss_cr"]/1000, 1))
        matrix.append(row_vals)

    fig2 = go.Figure(go.Heatmap(
        z=matrix, x=[f"{r}yr" for r in rp_sel], y=peril_sel,
        colorscale=[[0,"#0D1420"],[0.5,SURFACE],[1,GOLD]],
        hovertemplate="Peril: %{y}<br>RP: %{x}<br>OEP: ₹%{z}K Cr<extra></extra>",
        text=[[f"₹{v}K" for v in row] for row in matrix],
        texttemplate="%{text}", textfont=dict(size=11),
        colorbar=dict(title="₹K Cr", tickfont=dict(color=TEXT)),
    ))
    fig2.update_layout(**LAYOUT, height=280)
    st.plotly_chart(fig2, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — AAL CALCULATOR
# ═══════════════════════════════════════════════════════════════════════════════
elif "AAL" in page:
    st.markdown(f"<h1 style='color:{TEXT};font-size:22px;font-weight:700;'>Average Annual Loss (AAL) Calculator</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class='insight-box'>
    <b>AAL</b> = Mean of annual aggregate losses across all simulated years = the <b>pure risk premium</b> (floor cost before loadings, profit, expenses).
    Used in: Treaty pricing, budget reserves, ESG risk reporting, capital allocation.
    </div>
    """, unsafe_allow_html=True)

    annual_agg = sf.groupby("sim_year")["loss_cr"].sum().reindex(range(1, N_SIM+1), fill_value=0)
    aal     = annual_agg.mean()
    aal_std = annual_agg.std()
    cov     = aal_std / aal if aal > 0 else 0.0
    ci95_lo = aal - 1.96*aal_std/N_SIM**0.5
    ci95_hi = aal + 1.96*aal_std/N_SIM**0.5

    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("Portfolio AAL", f"₹{aal:,.0f} Cr")
    with c2: st.metric("Std Deviation", f"₹{aal_std:,.0f} Cr")
    with c3: st.metric("CoV", f"{cov:.2f}")
    with c4: st.metric("95% CI", f"₹{ci95_lo:,.0f}–{ci95_hi:,.0f} Cr")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-title'>AAL by Peril</div>", unsafe_allow_html=True)
        peril_aals = {}
        for peril in peril_sel:
            d = stoch[stoch.peril==peril].groupby("sim_year")["loss_cr"].sum().reindex(range(1, N_SIM+1), fill_value=0)
            peril_aals[peril] = d.mean()
        total = sum(peril_aals.values())

        fig = go.Figure()
        running = 0
        for i, (peril, val) in enumerate(peril_aals.items()):
            fig.add_trace(go.Bar(
                x=[peril], y=[val], base=running,
                name=peril, marker_color=PERIL_COLORS[peril], width=0.5,
                text=[f"₹{val:,.0f}<br>{val/total*100:.1f}%"],
                textposition="inside", insidetextfont=dict(color="white", size=9),
            ))
            running += val
        fig.add_hline(y=total, line_dash="dash", line_color=GOLD,
                      annotation_text=f"Total AAL = ₹{total:,.0f} Cr",
                      annotation_font_color=GOLD)
        fig.update_layout(**LAYOUT, height=350, barmode="stack", showlegend=False,
                          yaxis=dict(gridcolor="rgba(255,255,255,0.04)", title_text="₹ Crore"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("<div class='section-title'>Annual Loss Distribution</div>", unsafe_allow_html=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(x=annual_agg.values, nbinsx=80,
                                    marker_color=GOLD, opacity=0.75, name="Annual Loss"))
        fig2.add_vline(x=aal, line_color="#E05C5C", line_dash="dash",
                       annotation_text=f"AAL = ₹{aal:,.0f} Cr",
                       annotation_font_color="#E05C5C")
        fig2.update_layout(**LAYOUT, height=350,
                           xaxis_title="Annual Loss (₹ Crore)", yaxis_title="Frequency",
                           yaxis=dict(gridcolor="rgba(255,255,255,0.04)"))
        st.plotly_chart(fig2, use_container_width=True)

    # AAL by state table
    st.markdown("<div class='section-title'>AAL by State</div>", unsafe_allow_html=True)
    state_aal = (
        sf.groupby(["sim_year","state"])["loss_cr"].sum()
        .groupby("state").mean()
        .sort_values(ascending=False).reset_index()
    )
    state_aal.columns = ["State", "aal_numeric"]          # keep numeric for chart
    state_aal["AAL_label"] = state_aal["aal_numeric"].map(lambda x: f"₹{x:,.0f}")
    fig3 = go.Figure(go.Bar(
        x=state_aal["aal_numeric"],                        # numeric x-axis
        y=state_aal["State"], orientation="h",
        marker=dict(
            color=state_aal["aal_numeric"],                # numeric color for gradient
            colorscale=[[0,SURFACE],[0.5,"#5C9BE0"],[1,GOLD]],
            showscale=False,
        ),
        text=state_aal["AAL_label"], textposition="outside",
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    fig3.update_layout(**{**LAYOUT,
                       "height": 520,
                       "xaxis_title": "AAL (₹ Crore)",
                       "margin": dict(l=150, r=80, t=40, b=40)})
    st.plotly_chart(fig3, use_container_width=True)

    # Pricing calculator
    st.markdown("<div class='section-title'>📐 Reinsurance Pricing Helper</div>", unsafe_allow_html=True)
    cr1, cr2, cr3 = st.columns(3)
    with cr1: expense_pct = st.number_input("Expense Loading (%)", 0.0, 50.0, 15.0, 0.5)
    with cr2: profit_pct  = st.number_input("Profit Loading (%)", 0.0, 30.0, 10.0, 0.5)
    with cr3: cat_load_pct= st.number_input("CAT Loading (%)", 0.0, 50.0, 20.0, 0.5)

    gross_premium = aal * (1 + expense_pct/100 + profit_pct/100 + cat_load_pct/100)
    loss_ratio_pct = (aal / gross_premium * 100) if gross_premium > 0 else 0.0
    st.markdown(f"""
    <div style='background:#13161E;border:1px solid rgba(205,177,95,0.3);border-radius:8px;padding:16px 20px;margin-top:8px;'>
    <div style='font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:0.1em;margin-bottom:12px;'>Indicative Premium Calculation</div>
    <table style='width:100%;font-size:13px;'>
    <tr><td style='color:{MUTED};padding:4px 0;'>Pure Risk Premium (AAL)</td><td style='color:{TEXT};text-align:right;'>₹{aal:,.0f} Cr</td></tr>
    <tr><td style='color:{MUTED};padding:4px 0;'>+ Expense Loading ({expense_pct}%)</td><td style='color:{TEXT};text-align:right;'>₹{aal*expense_pct/100:,.0f} Cr</td></tr>
    <tr><td style='color:{MUTED};padding:4px 0;'>+ Profit Loading ({profit_pct}%)</td><td style='color:{TEXT};text-align:right;'>₹{aal*profit_pct/100:,.0f} Cr</td></tr>
    <tr><td style='color:{MUTED};padding:4px 0;'>+ CAT Loading ({cat_load_pct}%)</td><td style='color:{TEXT};text-align:right;'>₹{aal*cat_load_pct/100:,.0f} Cr</td></tr>
    <tr style='border-top:1px solid rgba(205,177,95,0.3);'><td style='color:{GOLD};padding:8px 0 4px;font-weight:700;'>Indicative Gross Premium</td><td style='color:{GOLD};text-align:right;font-weight:700;font-size:16px;'>₹{gross_premium:,.0f} Cr</td></tr>
    <tr><td style='color:{MUTED};font-size:11px;'>Loss Ratio at AAL</td><td style='color:{MUTED};text-align:right;font-size:11px;'>{loss_ratio_pct:.1f}%</td></tr>
    </table>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — RISK MAP
# ═══════════════════════════════════════════════════════════════════════════════
elif "Risk Map" in page:
    st.markdown(f"<h1 style='color:{TEXT};font-size:22px;font-weight:700;'>India State-Level Risk Map</h1>", unsafe_allow_html=True)

    map_metric = st.radio("Color by", ["Total Loss (₹ Cr)","AAL (₹ Cr)","Event Count","Deaths"], horizontal=True)

    # Compute state stats
    state_stats = hf.groupby("state").agg(
        total_loss=("loss_cr","sum"),
        event_count=("event_id","count"),
        deaths=("deaths","sum"),
    ).reset_index()
    state_aal_map = (
        stoch[stoch.peril.isin(peril_sel)]
        .groupby(["sim_year","state"])["loss_cr"].sum()
        .groupby("state").mean().reset_index()
    )
    state_aal_map.columns = ["state","aal"]
    state_stats = state_stats.merge(state_aal_map, on="state", how="left").fillna(0)

    dom_peril = (
        hf.groupby(["state","peril"])["loss_cr"].sum()
        .reset_index()
        .loc[lambda d: d.groupby("state")["loss_cr"].idxmax()]
        [["state","peril"]]
    )
    state_stats = state_stats.merge(dom_peril, on="state", how="left")

    col_map = {
        "Total Loss (₹ Cr)":"total_loss",
        "AAL (₹ Cr)":"aal",
        "Event Count":"event_count",
        "Deaths":"deaths",
    }
    color_col = col_map[map_metric]

    fig = px.choropleth(
        state_stats, geojson=geo,
        locations="state", featureidkey="properties.state",
        color=color_col,
        color_continuous_scale=[[0,"#0D1420"],[0.4,"#1A3050"],[0.7,GOLD],[1.0,"#E05C5C"]],
        hover_name="state",
        hover_data={"total_loss":":,.0f","aal":":,.0f","event_count":True,"peril":True,"state":False},
        labels={"total_loss":"Total Loss (₹Cr)","aal":"AAL (₹Cr)","event_count":"Events","peril":"Dom. Peril"},
    )
    fig.update_geos(fitbounds="locations", visible=False, bgcolor=BG)
    fig.update_layout(**LAYOUT, height=560,
        title_text=f"India: {map_metric} by State",
        coloraxis_colorbar=dict(title=map_metric[:12], tickfont=dict(color=TEXT)),
        geo=dict(bgcolor=BG),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Bubble map
    centroids = {
        "Assam":(26.2,92.9),"Bihar":(25.7,85.9),"Uttar Pradesh":(27.0,80.9),
        "West Bengal":(23.5,87.8),"Odisha":(20.5,84.8),"Kerala":(10.5,76.5),
        "Uttarakhand":(30.2,79.5),"Andhra Pradesh":(15.9,79.7),"Tamil Nadu":(11.1,78.6),
        "Gujarat":(22.3,71.5),"Maharashtra":(19.7,75.7),"Himachal Pradesh":(31.9,77.2),
        "Jammu & Kashmir":(33.7,76.0),"Sikkim":(27.5,88.5),"Rajasthan":(27.0,74.2),
        "Madhya Pradesh":(23.5,78.6),"Karnataka":(15.3,75.7),"Telangana":(17.9,79.5),
        "Punjab":(31.1,75.5),"Haryana":(29.1,76.1),
    }
    state_stats["lat"] = state_stats["state"].map(lambda s: centroids.get(s,(20,78))[0])
    state_stats["lon"] = state_stats["state"].map(lambda s: centroids.get(s,(20,78))[1])

    fig2 = go.Figure()
    aal_max = state_stats["aal"].max() if state_stats["aal"].max() > 0 else 1
    for peril in peril_sel:
        d = state_stats[state_stats.peril == peril].copy()
        if d.empty: continue
        # Normalize sizes to 6–40 range so size differences are clearly visible on map
        d["bubble_size"] = (d["aal"] / aal_max) * 34 + 6
        fig2.add_trace(go.Scattergeo(
            lat=d.lat, lon=d.lon, mode="markers+text",
            text=d.state.str.split().str[0],
            textposition="top center", textfont=dict(size=8,color=TEXT),
            marker=dict(
                size=d["bubble_size"],
                color=PERIL_COLORS[peril],
                opacity=0.80,
                sizemode="diameter",                       # diameter mode — sizes are pixel diameters
                line=dict(width=0.8, color="white"),
            ),
            name=f"{peril} dominant",
            hovertemplate=(f"<b>%{{customdata[2]}}</b><br>Dom. Peril: {peril}<br>"
                           "AAL: ₹%{customdata[0]:,.0f} Cr<br>Total: ₹%{customdata[1]:,.0f} Cr<extra></extra>"),
            customdata=d[["aal","total_loss","state"]].values,
        ))
    fig2.update_geos(scope="asia", center=dict(lon=80,lat=22), projection_scale=4,
                     showcoastlines=True, coastlinecolor=MUTED,
                     showland=True, landcolor=SURFACE,
                     showocean=True, oceancolor=BG,
                     showcountries=True, countrycolor=MUTED, bgcolor=BG)
    fig2.update_layout(**{**LAYOUT,
        "height": 520,
        "title_text": "Risk Bubble Map: Size = AAL | Color = Dominant Peril",
        "legend": dict(bgcolor="rgba(0,0,0,0)", x=0.01, y=0.99)})
    st.plotly_chart(fig2, use_container_width=True)

    # State data table
    st.markdown("<div class='section-title'>State Risk Summary Table</div>", unsafe_allow_html=True)
    display = state_stats[["state","peril","total_loss","aal","event_count","deaths"]].copy()
    display.columns = ["State","Dom. Peril","Total Loss (₹Cr)","AAL (₹Cr)","Events","Deaths"]
    display = display.sort_values("AAL (₹Cr)", ascending=False).reset_index(drop=True)
    display.index += 1
    st.dataframe(display.style.format({
        "Total Loss (₹Cr)": "₹{:,.0f}",
        "AAL (₹Cr)": "₹{:,.0f}",
        "Events": "{:,}",
        "Deaths": "{:,}",
    }), use_container_width=True)
