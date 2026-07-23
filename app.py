from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    apply_filters,
    channel_summary,
    customer_profile_summary,
    grouped_conversion,
    incremental_policy_scenario,
    monthly_performance,
    policy_kpis,
    province_summary,
    regional_opportunity,
    status_breakdown,
    tb_funnel_counts,
    top_brand_conversion,
)
from src.data_loader import STAGE_ORDER, data_quality_summary, load_case_data, make_modeling_frame
from src.modeling import evaluate_threshold, segment_policyholders, train_classifier

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

st.set_page_config(
    page_title="Allianz CVM Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


APP_CSS = """
<style>
:root {
    --navy: #003781;
    --navy-dark: #001f4d;
    --cyan: #00a6d6;
    --sky: #eaf7fc;
    --ink: #152238;
    --muted: #617189;
    --border: #dce5ef;
    --surface: #ffffff;
}
html, body, [class*="css"] {font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;}
[data-testid="stAppViewContainer"] {background: linear-gradient(180deg, #f7faff 0%, #ffffff 32%);}
[data-testid="stSidebar"] {background: linear-gradient(180deg, var(--navy-dark) 0%, var(--navy) 100%);}
[data-testid="stSidebar"] * {color: #ffffff;}
[data-testid="stSidebar"] [data-baseweb="radio"] label {padding: 0.35rem 0.2rem;}
.block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px;}
.hero {
    position: relative;
    overflow: hidden;
    padding: 1.8rem 2rem;
    border-radius: 24px;
    background: linear-gradient(120deg, #002f73 0%, #0050a4 56%, #00a6d6 140%);
    box-shadow: 0 18px 45px rgba(0, 55, 129, 0.18);
    color: white;
    margin-bottom: 1.25rem;
}
.hero:after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    border-radius: 50%;
    right: -100px;
    top: -130px;
    border: 36px solid rgba(255,255,255,0.12);
}
.hero h1 {font-size: 2.15rem; line-height: 1.1; margin: 0 0 0.5rem 0; color: white;}
.hero p {font-size: 1rem; max-width: 820px; margin: 0; color: rgba(255,255,255,0.88);}
.eyebrow {text-transform: uppercase; font-size: 0.72rem; letter-spacing: 0.14em; font-weight: 800; opacity: 0.8; margin-bottom: 0.65rem;}
.kpi-card {
    background: rgba(255,255,255,0.96);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1rem 1.1rem;
    min-height: 126px;
    box-shadow: 0 8px 24px rgba(21,34,56,0.07);
}
.kpi-label {font-size: 0.77rem; color: var(--muted); font-weight: 750; text-transform: uppercase; letter-spacing: 0.06em;}
.kpi-value {font-size: 1.85rem; color: var(--navy); font-weight: 800; margin-top: 0.28rem; line-height: 1.1;}
.kpi-note {font-size: 0.78rem; color: var(--muted); margin-top: 0.38rem;}
.insight-card {
    background: linear-gradient(135deg, #eef8ff 0%, #ffffff 100%);
    border: 1px solid #cfe7f7;
    border-left: 5px solid var(--cyan);
    border-radius: 16px;
    padding: 1rem 1.2rem;
    color: var(--ink);
    margin: 0.4rem 0 1rem 0;
}
.insight-card b {color: var(--navy);}
.section-title {font-size: 1.25rem; font-weight: 800; color: var(--ink); margin: 1rem 0 0.15rem 0;}
.section-subtitle {font-size: 0.87rem; color: var(--muted); margin-bottom: 0.8rem;}
.small-note {font-size: 0.78rem; color: var(--muted);}
hr {border-color: #e8eef5 !important;}
[data-testid="stMetric"] {background: white; border: 1px solid var(--border); border-radius: 16px; padding: 0.8rem 1rem;}
.stTabs [data-baseweb="tab-list"] {gap: 0.45rem;}
.stTabs [data-baseweb="tab"] {border-radius: 12px; padding: 0.55rem 0.95rem; background: #edf3f9;}
.stTabs [aria-selected="true"] {background: #dceeff; color: var(--navy); font-weight: 750;}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_bundle():
    return load_case_data(DATA_DIR)


@st.cache_resource(show_spinner=False)
def cached_classifier(model_df: pd.DataFrame, model_name: str, test_size: float, random_state: int):
    return train_classifier(
        model_df,
        model_name=model_name,
        threshold=0.50,
        test_size=test_size,
        random_state=random_state,
    )


@st.cache_resource(show_spinner=False)
def cached_segmentation(policies: pd.DataFrame, n_clusters: int):
    return segment_policyholders(policies, n_clusters=n_clusters)


def fmt_int(value: float | int) -> str:
    return f"{int(round(value)):,}"


def fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{value * 100:.{decimals}f}%"


def fmt_eur(value: float, decimals: int = 0) -> str:
    if pd.isna(value):
        return "—"
    return f"€{value:,.{decimals}f}"


def kpi(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, eyebrow: str = "Customer Value Management") -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def chart_style(fig: go.Figure, height: int = 430, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=60, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color="#24344d"),
        title_font=dict(size=18, color="#152238"),
        hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1) if legend else None,
    )
    fig.update_xaxes(showgrid=False, linecolor="#dfe7f0", tickfont=dict(size=11))
    fig.update_yaxes(gridcolor="#e9eff5", zeroline=False, tickfont=dict(size=11))
    return fig


def sidebar_brand() -> None:
    st.sidebar.markdown(
        """
        <div style="padding: 0.4rem 0 1.1rem 0;">
          <div style="font-size:1.25rem;font-weight:850;letter-spacing:-0.02em;">Allianz CVM Lab</div>
          <div style="font-size:0.76rem;opacity:0.75;margin-top:0.25rem;">Acquisition intelligence dashboard</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def overview_page(funnel: pd.DataFrame, policies: pd.DataFrame, regional: pd.DataFrame) -> None:
    hero(
        "From quote traffic to customer value",
        "An interactive diagnosis of Allianz Benelux's T&B digital acquisition funnel, customer profile, geo-demographic opportunity and machine-learning strategy.",
    )

    channels = channel_summary(funnel)
    tb_row = channels.loc[channels["affinity_name"].eq("T&B")].iloc[0]
    benchmark = channels.loc[channels["affinity_name"].isin(["Insuro", "Seguros International Ltd."]), "conversion_rate"].mean()
    scenario_18 = incremental_policy_scenario(funnel, 0.18)

    cols = st.columns(4)
    with cols[0]:
        kpi("Total quote records", fmt_int(len(funnel)), "Across four affinity/channel groups")
    with cols[1]:
        kpi("T&B conversion", fmt_pct(tb_row["conversion_rate"]), f"{fmt_int(tb_row['policies'])} policies from {fmt_int(tb_row['quotes'])} quotes")
    with cols[2]:
        kpi("Gap to sister channels", f"{(benchmark - tb_row['conversion_rate']) * 100:.1f} pp", "Insuro and Seguros average about 25%")
    with cols[3]:
        kpi("Policies at 18%", f"+{fmt_int(scenario_18['incremental_policies'])}", "Incremental policies from current T&B traffic")

    st.markdown(
        """
        <div class="insight-card"><b>Executive read:</b> T&B generates the most quote traffic but converts the least. The highest-return move is to repair the form, pricing hand-off and follow-up before buying more traffic.</div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.15, 0.85])
    with left:
        fig = go.Figure()
        ordered = channels.sort_values("quotes", ascending=False)
        fig.add_bar(
            x=ordered["affinity_name"],
            y=ordered["quotes"],
            name="Quote volume",
            marker_color="#b9dff2",
            hovertemplate="%{x}<br>Quotes: %{y:,}<extra></extra>",
        )
        fig.add_scatter(
            x=ordered["affinity_name"],
            y=ordered["conversion_rate"] * 100,
            name="Conversion rate",
            mode="lines+markers",
            marker=dict(size=10, color="#003781"),
            line=dict(width=3, color="#003781"),
            yaxis="y2",
            hovertemplate="%{x}<br>Conversion: %{y:.1f}%<extra></extra>",
        )
        fig.update_layout(
            title="High traffic, weak close rate",
            yaxis=dict(title="Quotes"),
            yaxis2=dict(title="Conversion", overlaying="y", side="right", ticksuffix="%", range=[0, max(30, ordered["conversion_rate"].max() * 120)]),
            barmode="group",
        )
        st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})

    with right:
        funnel_counts = tb_funnel_counts(funnel)
        fig = go.Figure(
            go.Funnel(
                y=funnel_counts["stage"],
                x=funnel_counts["customers"],
                textinfo="value+percent initial",
                marker=dict(color=["#003781", "#0058a8", "#00a6d6", "#7fd0e8"]),
                connector=dict(line=dict(color="#a8b8cb", width=1)),
                hovertemplate="%{y}<br>%{x:,} customers<extra></extra>",
            )
        )
        fig.update_layout(title="T&B acquisition funnel")
        st.plotly_chart(chart_style(fig, legend=False), use_container_width=True, config={"displayModeBar": False})

    section("Conversion scenario simulator", "Test how a modest conversion lift changes policy volume and premium opportunity.")
    c1, c2 = st.columns([0.38, 0.62])
    with c1:
        target_pct = st.slider("Target T&B conversion", min_value=14.0, max_value=25.0, value=18.0, step=0.5) / 100
        scenario = incremental_policy_scenario(funnel, target_pct)
        st.metric("Incremental policies", fmt_int(scenario["incremental_policies"]))
        st.metric("Indicative premium opportunity", fmt_eur(scenario["estimated_incremental_premium"]))
        st.caption("Premium opportunity is a directional estimate using the average premium among current T&B converters, not profit or CLV.")
    with c2:
        sim_data = pd.DataFrame(
            {
                "Scenario": ["Current", f"Target {target_pct:.1%}"],
                "Policies": [scenario["current_policies"], scenario["target_policies"]],
            }
        )
        fig = px.bar(sim_data, x="Scenario", y="Policies", text="Policies", title="Policy volume from the same quote base")
        fig.update_traces(marker_color=["#a8c8e8", "#00a6d6"], texttemplate="%{text:,}", textposition="outside")
        st.plotly_chart(chart_style(fig, height=350, legend=False), use_container_width=True, config={"displayModeBar": False})

    section("Traffic and conversion over time", "Monthly patterns help separate persistent structural leakage from temporary fluctuations.")
    monthly = monthly_performance(funnel)
    selected_channels = st.multiselect(
        "Channels",
        options=channels["affinity_name"].tolist(),
        default=["T&B", "Insuro", "Seguros International Ltd."],
        key="overview_month_channels",
    )
    monthly_view = monthly.loc[monthly["affinity_name"].isin(selected_channels)]
    fig = px.line(
        monthly_view,
        x="offer_month",
        y="conversion_rate",
        color="affinity_name",
        markers=True,
        title="Monthly quote-to-policy conversion",
        labels={"offer_month": "Month", "conversion_rate": "Conversion rate", "affinity_name": "Channel"},
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})


def funnel_page(funnel: pd.DataFrame) -> None:
    hero(
        "Funnel diagnostics",
        "Filter the acquisition journey, locate the value leakage and compare the customers who buy with those who walk away.",
        eyebrow="Interactive quote journey",
    )

    with st.expander("Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            affinities = st.multiselect("Affinity/channel", sorted(funnel["affinity_name"].dropna().unique()), default=["T&B"])
            covers = st.multiselect("Cover selected", sorted(funnel["cover_type"].dropna().unique()), default=[])
        with f2:
            date_min = funnel["date_offer"].min().date()
            date_max = funnel["date_offer"].max().date()
            date_range = st.date_input("Offer date", value=(date_min, date_max), min_value=date_min, max_value=date_max)
            statuses = st.multiselect("Final quote status", sorted(funnel["status_report"].dropna().unique()), default=[])
        with f3:
            ages = funnel["age_at_offer"].dropna()
            age_range = st.slider("Age", int(ages.min()), int(ages.max()), (int(ages.min()), int(ages.max())))
            premiums = funnel["premium"].dropna()
            premium_range = st.slider(
                "Premium (€)",
                float(np.floor(premiums.quantile(0.01))),
                float(np.ceil(premiums.quantile(0.99))),
                (float(np.floor(premiums.quantile(0.01))), float(np.ceil(premiums.quantile(0.99)))),
                step=25.0,
            )

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        parsed_date_range = (pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))
    else:
        parsed_date_range = None

    filtered = apply_filters(
        funnel,
        affinities=affinities,
        statuses=statuses,
        covers=covers,
        date_range=parsed_date_range,
        age_range=age_range,
        premium_range=premium_range,
    )
    if filtered.empty:
        st.warning("No quotes match the selected filters.")
        return

    quote_count = len(filtered)
    policy_count = int(filtered["converted"].sum())
    conv = policy_count / quote_count if quote_count else 0
    avg_age = filtered["age_at_offer"].mean()
    avg_premium = filtered.loc[filtered["premium"].gt(0), "premium"].mean()

    cols = st.columns(4)
    with cols[0]: kpi("Filtered quotes", fmt_int(quote_count), "Current interactive selection")
    with cols[1]: kpi("Policies created", fmt_int(policy_count), "Final status = Policycreated")
    with cols[2]: kpi("Conversion", fmt_pct(conv), "Quote-to-policy rate")
    with cols[3]: kpi("Average quoted premium", fmt_eur(avg_premium), f"Average customer age: {avg_age:.1f}")

    t1, t2 = st.tabs(["Leakage map", "Customer signals"])
    with t1:
        left, right = st.columns([0.9, 1.1])
        with left:
            status = status_breakdown(filtered)
            status["journey_status"] = pd.Categorical(status["journey_status"], categories=STAGE_ORDER + ["Other"], ordered=True)
            status = status.sort_values("journey_status")
            fig = px.bar(
                status,
                x="quotes",
                y="journey_status",
                orientation="h",
                text="quotes",
                title="Where quotes finish",
                labels={"quotes": "Quotes", "journey_status": "Journey outcome"},
            )
            fig.update_traces(marker_color="#0058a8", texttemplate="%{text:,}", textposition="outside")
            st.plotly_chart(chart_style(fig, height=470, legend=False), use_container_width=True, config={"displayModeBar": False})
        with right:
            status_raw = filtered["status_report"].value_counts().head(12).rename_axis("status").reset_index(name="quotes")
            fig = px.treemap(status_raw, path=["status"], values="quotes", title="Detailed status mix")
            fig.update_traces(root_color="lightgrey", textinfo="label+value+percent root")
            st.plotly_chart(chart_style(fig, height=470, legend=False), use_container_width=True, config={"displayModeBar": False})

        monthly = (
            filtered.dropna(subset=["offer_month"])
            .groupby("offer_month")
            .agg(quotes=("offer_number", "count"), policies=("converted", "sum"))
            .reset_index()
        )
        monthly["conversion_rate"] = monthly["policies"] / monthly["quotes"]
        fig = go.Figure()
        fig.add_bar(x=monthly["offer_month"], y=monthly["quotes"], name="Quotes", marker_color="#c8e6f3")
        fig.add_scatter(
            x=monthly["offer_month"], y=monthly["conversion_rate"] * 100, name="Conversion", mode="lines+markers",
            line=dict(color="#003781", width=3), marker=dict(size=8), yaxis="y2"
        )
        fig.update_layout(
            title="Monthly traffic and conversion",
            yaxis=dict(title="Quotes"),
            yaxis2=dict(title="Conversion", overlaying="y", side="right", ticksuffix="%"),
        )
        st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})

    with t2:
        a, b = st.columns(2)
        with a:
            age_conv = grouped_conversion(filtered.dropna(subset=["age_group"]), "age_group", min_quotes=5)
            fig = px.bar(age_conv, x="age_group", y="conversion_rate", text="quotes", title="Conversion by age group")
            fig.update_yaxes(tickformat=".0%")
            fig.update_traces(marker_color="#00a6d6", texttemplate="n=%{text:,}", textposition="outside")
            st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})
        with b:
            premium_conv = grouped_conversion(filtered.dropna(subset=["premium_band"]), "premium_band", min_quotes=5)
            fig = px.bar(premium_conv, x="premium_band", y="conversion_rate", text="quotes", title="Conversion by premium band")
            fig.update_yaxes(tickformat=".0%")
            fig.update_traces(marker_color="#0058a8", texttemplate="n=%{text:,}", textposition="outside")
            st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})

        a, b = st.columns(2)
        with a:
            cover = grouped_conversion(filtered, "cover_type", min_quotes=5).sort_values("quotes", ascending=False)
            fig = px.scatter(
                cover,
                x="avg_premium",
                y="conversion_rate",
                size="quotes",
                color="cover_type",
                title="Cover mix: price, volume and conversion",
                labels={"avg_premium": "Average premium (€)", "conversion_rate": "Conversion rate", "quotes": "Quotes"},
                hover_data={"quotes": ":,", "policies": ":,"},
            )
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})
        with b:
            brands = top_brand_conversion(filtered, top_n=12, min_quotes=max(10, int(len(filtered) * 0.005)))
            fig = px.bar(
                brands.sort_values("conversion_rate"),
                x="conversion_rate",
                y="brand",
                orientation="h",
                text="quotes",
                title="Conversion among high-volume vehicle brands",
            )
            fig.update_xaxes(tickformat=".0%")
            fig.update_traces(marker_color="#003781", texttemplate="n=%{text:,}", textposition="outside")
            st.plotly_chart(chart_style(fig, height=470, legend=False), use_container_width=True, config={"displayModeBar": False})

        profile = customer_profile_summary(filtered)
        st.dataframe(
            profile.style.format(
                {"average_age": "{:.1f}", "median_age": "{:.1f}", "average_premium": "€{:,.0f}", "median_premium": "€{:,.0f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )


def customer_value_page(funnel: pd.DataFrame, policies: pd.DataFrame) -> None:
    hero(
        "Customer value and policy book",
        "Move beyond conversion volume: understand who the active customers are, what they insure and where value can be expanded through coverage and retention.",
        eyebrow="Policyholder intelligence",
    )
    metrics = policy_kpis(policies)
    digital_buyers = funnel.loc[(funnel["affinity_name"].eq("T&B")) & funnel["converted"].eq(1)]
    buyer_age = digital_buyers["age_at_offer"].mean()

    cols = st.columns(5)
    with cols[0]: kpi("Active policies", fmt_int(metrics["active_policies"]), "Outstanding T&B contracts")
    with cols[1]: kpi("Median policyholder age", f"{metrics['median_age']:.0f}", f"Digital converter average: {buyer_age:.0f}")
    with cols[2]: kpi("Average annual premium", fmt_eur(metrics["avg_total_premium"]), "Liability plus discounted add-on")
    with cols[3]: kpi("Median vehicle value", fmt_eur(metrics["median_car_value"]), "Current insured book")
    with cols[4]: kpi("Average policy tenure", f"{metrics['avg_tenure']:.1f} yrs", "As of 16 October 2019")

    st.markdown(
        f"""
        <div class="insight-card"><b>Portfolio tension:</b> the active policy book has a median age of {metrics['median_age']:.0f}, while the average T&B digital buyer is about {buyer_age:.0f}. The digital channel can refresh an ageing book, but acquisition should be paired with coverage expansion and retention.</div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Policy filters", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            genders = st.multiselect("Gender", sorted(policies["gender"].dropna().astype(str).unique()), default=[])
            covers = st.multiselect("Additional cover", sorted(policies["cover_label"].dropna().unique()), default=[])
        with c2:
            fuel = st.multiselect("Fuel", sorted(policies["fuel_car"].dropna().astype(str).unique()), default=[])
            transmission = st.multiselect("Transmission", sorted(policies["transmission"].dropna().astype(str).unique()), default=[])
        with c3:
            ages = policies["policyholder_age"].dropna()
            age_range = st.slider("Policyholder age", int(ages.min()), int(ages.max()), (int(ages.min()), int(ages.max())), key="policy_age")
            car_values = policies["worth_car"].dropna()
            car_value_range = st.slider(
                "Vehicle value (€)",
                float(np.floor(car_values.quantile(0.01))),
                float(np.ceil(car_values.quantile(0.99))),
                (float(np.floor(car_values.quantile(0.01))), float(np.ceil(car_values.quantile(0.99)))),
                step=1000.0,
            )

    p = policies.copy()
    if genders: p = p.loc[p["gender"].astype(str).isin(genders)]
    if covers: p = p.loc[p["cover_label"].isin(covers)]
    if fuel: p = p.loc[p["fuel_car"].astype(str).isin(fuel)]
    if transmission: p = p.loc[p["transmission"].astype(str).isin(transmission)]
    p = p.loc[p["policyholder_age"].between(*age_range) | p["policyholder_age"].isna()]
    p = p.loc[p["worth_car"].between(*car_value_range) | p["worth_car"].isna()]
    if p.empty:
        st.warning("No policies match the selected filters.")
        return

    t1, t2, t3 = st.tabs(["Portfolio profile", "Value relationships", "Segmentation"])
    with t1:
        a, b = st.columns(2)
        with a:
            age_dist = p["age_group"].value_counts(sort=False).rename_axis("age_group").reset_index(name="customers")
            fig = px.bar(age_dist, x="age_group", y="customers", text="customers", title="Age structure of the active policy book")
            fig.update_traces(marker_color="#003781", texttemplate="%{text:,}", textposition="outside")
            st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})
        with b:
            cover_mix = p["cover_label"].value_counts().rename_axis("cover").reset_index(name="policies")
            fig = px.pie(cover_mix, names="cover", values="policies", hole=0.58, title="Additional coverage mix")
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(chart_style(fig), use_container_width=True, config={"displayModeBar": False})

        a, b = st.columns(2)
        with a:
            top_brands = p["brand"].value_counts().head(12).rename_axis("brand").reset_index(name="policies")
            fig = px.bar(top_brands.sort_values("policies"), x="policies", y="brand", orientation="h", title="Top insured vehicle brands")
            fig.update_traces(marker_color="#00a6d6")
            st.plotly_chart(chart_style(fig, height=470, legend=False), use_container_width=True, config={"displayModeBar": False})
        with b:
            premium_cover = (
                p.groupby("cover_label")
                .agg(policies=("policy_number", "count"), avg_premium=("total_annual_premium", "mean"), median_car_value=("worth_car", "median"))
                .reset_index()
            )
            fig = px.bar(premium_cover, x="cover_label", y="avg_premium", text="policies", title="Average premium by cover type")
            fig.update_traces(marker_color="#0058a8", texttemplate="n=%{text:,}", textposition="outside")
            fig.update_yaxes(tickprefix="€")
            st.plotly_chart(chart_style(fig, height=470, legend=False), use_container_width=True, config={"displayModeBar": False})

    with t2:
        eligible = p.dropna(subset=["worth_car", "total_annual_premium"])
        sample = eligible.sample(min(2500, len(eligible)), random_state=42).copy()
        if sample["power_car"].notna().any():
            sample["power_car_size"] = sample["power_car"].fillna(sample["power_car"].median()).clip(lower=1)
            size_column = "power_car_size"
        else:
            size_column = None
        fig = px.scatter(
            sample,
            x="worth_car",
            y="total_annual_premium",
            color="cover_label",
            size=size_column,
            opacity=0.58,
            title="Vehicle value versus annual premium",
            labels={"worth_car": "Vehicle value (€)", "total_annual_premium": "Annual premium (€)", "cover_label": "Cover"},
            hover_data=["brand", "policyholder_age", "bonus_malus_percent"],
        )
        fig.update_xaxes(tickprefix="€")
        fig.update_yaxes(tickprefix="€")
        st.plotly_chart(chart_style(fig, height=520), use_container_width=True, config={"displayModeBar": False})

        bonus = p.dropna(subset=["bonus_malus_percent"]).copy()
        bonus["bonus_band"] = pd.cut(bonus["bonus_malus_percent"], bins=[-np.inf, 25, 50, 75, np.inf], labels=["≤25", "26-50", "51-75", "76+"])
        bonus_summary = bonus.groupby("bonus_band", observed=False).agg(policies=("policy_number", "count"), avg_premium=("total_annual_premium", "mean")).reset_index()
        fig = px.line(bonus_summary, x="bonus_band", y="avg_premium", markers=True, text="policies", title="Premium pattern by bonus-malus band")
        fig.update_yaxes(tickprefix="€")
        fig.update_traces(line=dict(color="#003781", width=3), marker=dict(size=10), texttemplate="n=%{text:,}", textposition="top center")
        st.plotly_chart(chart_style(fig, legend=False), use_container_width=True, config={"displayModeBar": False})

    with t3:
        n_clusters = st.slider("Number of customer segments", 2, 6, 4)
        with st.spinner("Building customer segments…"):
            segments = cached_segmentation(p, n_clusters)
        st.caption(f"The two-dimensional view retains {segments.pca_explained_variance:.0%} of the standardized feature variance.")
        sample_seg = segments.assignments.sample(min(4000, len(segments.assignments)), random_state=42)
        fig = px.scatter(
            sample_seg,
            x="pca_1",
            y="pca_2",
            color=sample_seg["segment"].astype(str),
            hover_data=["policyholder_age", "total_annual_premium", "worth_car", "brand"],
            title="K-means customer segments (PCA view)",
            labels={"color": "Segment", "pca_1": "Customer profile dimension 1", "pca_2": "Customer profile dimension 2"},
            opacity=0.65,
        )
        st.plotly_chart(chart_style(fig, height=530), use_container_width=True, config={"displayModeBar": False})
        st.dataframe(
            segments.profile.style.format({c: "{:,.1f}" for c in segments.profile.columns if c not in {"segment", "Customers"}}),
            use_container_width=True,
            hide_index=True,
        )


def regional_page(regional: pd.DataFrame) -> None:
    hero(
        "Geo-demographic opportunity",
        "Use postal-area signals to identify digital-ready markets and design distinct acquisition messages by income, life stage and online-shopping propensity.",
        eyebrow="Regional targeting",
    )
    scored = regional_opportunity(regional)
    provinces = sorted(scored["PROVINCE"].dropna().unique())
    selected = st.multiselect("Province", provinces, default=provinces)
    view = scored.loc[scored["PROVINCE"].isin(selected)] if selected else scored.iloc[0:0]
    if view.empty:
        st.warning("Select at least one province.")
        return

    online_top = view["SHOP_ONLINE"].ge(6).mean()
    middle_income = view["INCOME"].isin([2, 3]).mean()
    car_high = view["CAR"].ge(4).mean()
    avg_score = view["opportunity_score"].mean()
    cols = st.columns(4)
    with cols[0]: kpi("Postal areas", fmt_int(len(view)), "Current geographic selection")
    with cols[1]: kpi("Highest online-shopping bracket", fmt_pct(online_top), "SHOP_ONLINE = 6")
    with cols[2]: kpi("Upper-middle / middle income", fmt_pct(middle_income), "Income codes 2-3")
    with cols[3]: kpi("Opportunity score", f"{avg_score:.1f}/100", "Heuristic digital acquisition index")

    st.caption("The opportunity score is an exploratory index: 40% online shopping, 25% car ownership, 20% income strength and 15% savings. It is not a trained propensity model.")

    a, b = st.columns([1.05, 0.95])
    with a:
        prov = province_summary(view)
        fig = px.bar(
            prov.sort_values("opportunity_score"),
            x="opportunity_score",
            y="PROVINCE",
            orientation="h",
            text="postal_areas",
            title="Regional acquisition opportunity",
            labels={"opportunity_score": "Opportunity score", "PROVINCE": "Province", "postal_areas": "Postal areas"},
        )
        fig.update_traces(marker_color="#003781", texttemplate="n=%{text:,}", textposition="outside")
        st.plotly_chart(chart_style(fig, height=530, legend=False), use_container_width=True, config={"displayModeBar": False})
    with b:
        online = view["SHOP_ONLINE"].value_counts().sort_index().rename_axis("online_bracket").reset_index(name="postal_areas")
        fig = px.area(online, x="online_bracket", y="postal_areas", markers=True, title="Online-shopping propensity distribution")
        fig.update_traces(line=dict(color="#00a6d6", width=3), fillcolor="rgba(0,166,214,0.18)")
        fig.update_xaxes(dtick=1, title="SHOP_ONLINE bracket (higher = more digital)")
        st.plotly_chart(chart_style(fig, height=530, legend=False), use_container_width=True, config={"displayModeBar": False})

    a, b = st.columns(2)
    with a:
        life = view["life_stage_label"].value_counts().head(9).rename_axis("life_stage").reset_index(name="postal_areas")
        fig = px.bar(life.sort_values("postal_areas"), x="postal_areas", y="life_stage", orientation="h", title="Largest life-stage groups")
        fig.update_traces(marker_color="#0058a8")
        st.plotly_chart(chart_style(fig, height=500, legend=False), use_container_width=True, config={"displayModeBar": False})
    with b:
        heat = (
            view.groupby(["income_label", "life_stage_label"])
            .size()
            .reset_index(name="postal_areas")
            .pivot(index="life_stage_label", columns="income_label", values="postal_areas")
            .fillna(0)
        )
        fig = px.imshow(heat, aspect="auto", text_auto=True, title="Life stage by income profile", labels=dict(x="Income", y="Life stage", color="Postal areas"))
        st.plotly_chart(chart_style(fig, height=500, legend=False), use_container_width=True, config={"displayModeBar": False})

    section("Highest-opportunity postal areas", "Use these areas as candidates for look-alike targeting or controlled campaign tests.")
    display_cols = ["zipcode_link", "zip4", "PROVINCE", "income_label", "life_stage_label", "SHOP_ONLINE", "CAR", "SAVINGS", "opportunity_score"]
    st.dataframe(view.nlargest(50, "opportunity_score")[display_cols], use_container_width=True, hide_index=True)


def ml_page(funnel: pd.DataFrame, regional: pd.DataFrame) -> None:
    hero(
        "Machine-learning lab",
        "Compare classification models, tune the business decision threshold and inspect which quote and regional signals contribute most to predicted conversion.",
        eyebrow="Supervised acquisition scoring",
    )
    model_df = make_modeling_frame(funnel, regional, affinity="T&B")
    class_rate = model_df["converted"].mean()
    st.markdown(
        f"""
        <div class="insight-card"><b>Modelling population:</b> {len(model_df):,} T&B quote records with a {class_rate:.1%} conversion rate. Features exclude the final journey status to avoid target leakage.</div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        model_name = st.selectbox("Model", ["Logistic Regression", "Random Forest", "Gradient Boosting"])
    with c2:
        test_size = st.slider("Test-set share", 0.20, 0.35, 0.25, 0.05)
    with c3:
        random_state = st.number_input("Random seed", min_value=1, max_value=999, value=42, step=1)

    with st.spinner(f"Training {model_name}…"):
        result = cached_classifier(model_df, model_name, test_size, int(random_state))

    threshold = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05, help="Lower thresholds catch more potential buyers; higher thresholds protect follow-up capacity.")
    metrics, confusion = evaluate_threshold(result.y_test, result.probabilities, threshold)

    cols = st.columns(5)
    names = [("ROC AUC", metrics["roc_auc"]), ("Accuracy", metrics["accuracy"]), ("Precision", metrics["precision"]), ("Recall", metrics["recall"]), ("F1 score", metrics["f1"])]
    for col, (label, value) in zip(cols, names):
        with col: kpi(label, f"{value:.3f}", f"Threshold = {threshold:.2f}" if label != "ROC AUC" else "Ranking quality across thresholds")

    a, b = st.columns(2)
    with a:
        roc_fig = go.Figure()
        roc_fig.add_scatter(
            x=result.roc["false_positive_rate"], y=result.roc["true_positive_rate"], mode="lines", name=f"{model_name} (AUC {metrics['roc_auc']:.3f})", line=dict(color="#003781", width=3)
        )
        roc_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#a8b4c2", dash="dash"))
        roc_fig.update_layout(title="ROC curve")
        roc_fig.update_xaxes(title="False-positive rate", tickformat=".0%")
        roc_fig.update_yaxes(title="True-positive rate", tickformat=".0%")
        st.plotly_chart(chart_style(roc_fig), use_container_width=True, config={"displayModeBar": False})
    with b:
        cm_df = pd.DataFrame(confusion, index=["Actual: no", "Actual: yes"], columns=["Predicted: no", "Predicted: yes"])
        cm_fig = px.imshow(cm_df, text_auto=True, aspect="auto", title="Confusion matrix", color_continuous_scale="Blues")
        st.plotly_chart(chart_style(cm_fig, legend=False), use_container_width=True, config={"displayModeBar": False})

    a, b = st.columns([1.05, 0.95])
    with a:
        if result.feature_importance.empty:
            st.info("This model does not expose native feature importance.")
        else:
            imp = result.feature_importance.sort_values("importance")
            fig = px.bar(imp, x="importance", y="feature", orientation="h", title="Top model signals")
            fig.update_traces(marker_color="#00a6d6")
            st.plotly_chart(chart_style(fig, height=560, legend=False), use_container_width=True, config={"displayModeBar": False})
    with b:
        capacity = st.slider("Follow-up capacity (% of leads)", 5, 50, 20, 5)
        scored = pd.DataFrame({"actual": result.y_test.to_numpy(), "probability": result.probabilities}).sort_values("probability", ascending=False)
        top_n = max(1, int(len(scored) * capacity / 100))
        selected = scored.head(top_n)
        captured = selected["actual"].sum()
        total_buyers = scored["actual"].sum()
        capture_rate = captured / total_buyers if total_buyers else 0
        lift = selected["actual"].mean() / scored["actual"].mean() if scored["actual"].mean() else 0
        st.markdown("#### Campaign capacity simulation")
        st.metric("Prospects contacted", f"{top_n:,}", f"Top {capacity}% by score")
        st.metric("Actual buyers captured", f"{int(captured):,}", f"{capture_rate:.1%} of buyers in the test sample")
        st.metric("Conversion lift", f"{lift:.2f}×", "Versus contacting a random lead")
        st.caption("This is an out-of-sample simulation on the held-out test set, not a production forecast.")

    with st.expander("Model design and responsible-use notes"):
        st.markdown(
            """
            - The target is whether the quote ended as **Policycreated**.
            - Inputs use quote, vehicle and postcode-level regional variables; final status fields are excluded.
            - Gender is not included in the model. The case notes that gender does not affect pricing.
            - Precision and recall should be chosen according to follow-up cost and the cost of missing a likely buyer.
            - Before deployment, Allianz should test stability, calibration, fairness, drift and consent/privacy controls.
            """
        )


def data_page(funnel: pd.DataFrame, policies: pd.DataFrame, regional: pd.DataFrame) -> None:
    hero(
        "Data explorer and quality audit",
        "Inspect the three linked case data sets, examine missingness and export filtered views for deeper analysis.",
        eyebrow="CRISP-DM data understanding",
    )
    datasets = {"Funnel data": funnel, "Policy data": policies, "Regional data": regional}
    selected_name = st.selectbox("Dataset", list(datasets))
    df = datasets[selected_name]
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Rows", fmt_int(len(df)), "Observations")
    with c2: kpi("Columns", fmt_int(df.shape[1]), "Including engineered fields")
    with c3: kpi("Missing cells", fmt_pct(df.isna().mean().mean()), "Average cell missingness")
    with c4: kpi("Duplicate rows", fmt_int(df.duplicated().sum()), "Full-row duplicates")

    t1, t2 = st.tabs(["Explore rows", "Quality profile"])
    with t1:
        columns = st.multiselect("Columns to display", df.columns.tolist(), default=df.columns.tolist()[: min(12, len(df.columns))])
        search = st.text_input("Search displayed columns", placeholder="Type a brand, province, status or policy number…")
        view = df[columns].copy() if columns else df.iloc[:, 0:0]
        if search and not view.empty:
            mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
            view = view.loc[mask]
        st.caption(f"Showing {min(len(view), 1000):,} of {len(view):,} matching rows.")
        st.dataframe(view.head(1000), use_container_width=True, hide_index=True, height=520)
        csv = view.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered CSV", csv, file_name=f"{selected_name.lower().replace(' ', '_')}_filtered.csv", mime="text/csv")
    with t2:
        quality = data_quality_summary(df)
        fig = px.bar(
            quality.head(20).sort_values("missing_percent"),
            x="missing_percent",
            y="column",
            orientation="h",
            title="Highest-missingness fields",
            labels={"missing_percent": "Missing values (%)", "column": "Column"},
        )
        fig.update_traces(marker_color="#0058a8")
        st.plotly_chart(chart_style(fig, height=560, legend=False), use_container_width=True, config={"displayModeBar": False})
        st.dataframe(quality, use_container_width=True, hide_index=True)


def about_page() -> None:
    hero(
        "About this dashboard",
        "A classroom analytics application built around the Allianz Benelux customer-acquisition case and its three supporting data sets.",
        eyebrow="Project guide",
    )
    st.markdown(
        """
        ### Business question
        T&B is Allianz's self-service digital auto-insurance channel. It produces the largest quote volume but converts materially below Insuro and Seguros. The dashboard asks where prospects leave, who is most likely to buy, which regional markets look digitally ready and how analytics can improve customer acquisition without defaulting to blanket discounting.

        ### Analytical structure
        The application follows **CRISP-DM**: business understanding, data understanding, preparation, modelling, evaluation and an outline for deployment. It combines descriptive funnel analytics, customer value analysis, K-means segmentation and supervised classification.

        ### Important limitations
        The case data are disguised and sampled. Regional variables are postcode-level proxies, not individual attributes. The opportunity score is heuristic, while model results are demonstrations rather than a production underwriting or pricing system. Decisions should be validated through controlled experiments and governance checks.
        """
    )
    st.info("Keep the repository private or follow your institution's licensing instructions before uploading the case data to GitHub.")


def main() -> None:
    sidebar_brand()
    try:
        bundle = load_bundle()
    except Exception as exc:
        st.error("The dashboard could not load the case data.")
        st.exception(exc)
        st.stop()

    page = st.sidebar.radio(
        "Navigate",
        [
            "Executive overview",
            "Funnel diagnostics",
            "Customer value",
            "Regional opportunity",
            "Machine-learning lab",
            "Data explorer",
            "About",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Data: W27307, W27308, W27309 · Reference date: 16 Oct 2019")

    if page == "Executive overview":
        overview_page(bundle.funnel, bundle.policies, bundle.regional)
    elif page == "Funnel diagnostics":
        funnel_page(bundle.funnel)
    elif page == "Customer value":
        customer_value_page(bundle.funnel, bundle.policies)
    elif page == "Regional opportunity":
        regional_page(bundle.regional)
    elif page == "Machine-learning lab":
        ml_page(bundle.funnel, bundle.regional)
    elif page == "Data explorer":
        data_page(bundle.funnel, bundle.policies, bundle.regional)
    else:
        about_page()


if __name__ == "__main__":
    main()
