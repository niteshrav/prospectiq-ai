from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents import analyze_prospects
from adk_service import generate_ai_assessment


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ProspectIQ AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# COLOURS
# =========================================================

NAVY = "#0A2E50"
BLUE = "#1E88E5"
GREEN = "#00A65A"
ORANGE = "#F59E0B"
RED = "#D93025"

PAGE_BG = "#F5F7F9"
CARD_BG = "#FFFFFF"
TEXT_DARK = "#172B3A"
TEXT_MUTED = "#526575"
BORDER = "#D8E1E8"
GRID = "#E5EBF0"


# =========================================================
# UI STYLING
# =========================================================

st.markdown(
    f"""
<style>
.stApp {{
    background-color: {PAGE_BG};
    color: {TEXT_DARK};
}}

.block-container {{
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
    padding-bottom: 3rem;
}}

h1,
h2,
h3,
h4,
h5,
h6 {{
    color: {NAVY} !important;
}}

p,
label {{
    color: {TEXT_DARK};
}}

/* =====================================================
   SIDEBAR
   ===================================================== */

section[data-testid="stSidebar"] {{
    background-color: {NAVY};
    min-width: 310px !important;
    max-width: 310px !important;
}}

section[data-testid="stSidebar"] > div {{
    width: 310px !important;
}}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {{
    color: white !important;
}}

section[data-testid="stSidebar"] input {{
    color: {TEXT_DARK} !important;
    background-color: white !important;
}}

section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label p {{
    color: white !important;
    font-size: 0.95rem !important;
}}

section[data-testid="stSidebar"] div[data-testid="stCheckbox"] {{
    margin-top: -4px;
    margin-bottom: -4px;
}}

section[data-testid="stSidebar"] div[data-testid="stSlider"] span {{
    color: white !important;
}}

section[data-testid="stSidebar"] hr {{
    border-color: rgba(255, 255, 255, 0.20);
}}

/* =====================================================
   KPI CARDS
   ===================================================== */

div[data-testid="stMetric"] {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px;
    min-height: 105px;
    box-shadow: 0 2px 8px rgba(10, 46, 80, 0.06);
}}

div[data-testid="stMetricLabel"] p {{
    color: {TEXT_MUTED} !important;
    font-weight: 600;
}}

div[data-testid="stMetricValue"] {{
    color: {NAVY} !important;
}}

/* =====================================================
   CHARTS
   ===================================================== */

div[data-testid="stPlotlyChart"] {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 8px;
    box-shadow: 0 2px 8px rgba(10, 46, 80, 0.05);
}}

/* =====================================================
   TABS, TABLES, BUTTONS
   ===================================================== */

button[data-baseweb="tab"] p {{
    color: {TEXT_DARK} !important;
    font-weight: 600;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    overflow: hidden;
}}

.stButton button,
.stDownloadButton button {{
    border-radius: 8px;
    font-weight: 600;
}}
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_data() -> pd.DataFrame:
    return analyze_prospects()


df = load_data()


# =========================================================
# SIDEBAR FILTERS
# =========================================================

st.sidebar.title("ProspectIQ AI")
st.sidebar.caption("Multi-Agent Lending Intelligence")

st.sidebar.divider()
st.sidebar.subheader("Filters")

search_text = st.sidebar.text_input(
    "Search customer",
    placeholder="Name or customer ID",
)


# ---------------------------------------------------------
# LOAN TYPE CHECKBOXES
# ---------------------------------------------------------

st.sidebar.markdown("#### Requested loan type")

available_loan_types = sorted(
    df["requested_loan_type"]
    .dropna()
    .unique()
    .tolist()
)

selected_loan_types: list[str] = []

for loan_type in available_loan_types:
    selected = st.sidebar.checkbox(
        loan_type,
        value=True,
        key=f"loan_type_{loan_type}",
    )

    if selected:
        selected_loan_types.append(loan_type)


st.sidebar.divider()


# ---------------------------------------------------------
# LEAD QUALITY CHECKBOXES
# ---------------------------------------------------------

st.sidebar.markdown("#### Lead quality")

selected_lead_quality: list[str] = []

for quality in ["High", "Medium", "Low"]:
    selected = st.sidebar.checkbox(
        quality,
        value=True,
        key=f"lead_quality_{quality}",
    )

    if selected:
        selected_lead_quality.append(quality)


st.sidebar.divider()


# ---------------------------------------------------------
# RISK CATEGORY CHECKBOXES
# ---------------------------------------------------------

st.sidebar.markdown("#### Risk category")

selected_risk: list[str] = []

for risk in ["Low", "Medium", "High"]:
    selected = st.sidebar.checkbox(
        risk,
        value=True,
        key=f"risk_category_{risk}",
    )

    if selected:
        selected_risk.append(risk)


st.sidebar.divider()


# ---------------------------------------------------------
# MINIMUM SCORE
# ---------------------------------------------------------

minimum_score = st.sidebar.slider(
    "Minimum lead score",
    min_value=0,
    max_value=100,
    value=0,
)


# ---------------------------------------------------------
# APPLY FILTERS
# ---------------------------------------------------------

filtered_df = df[
    df["requested_loan_type"].isin(selected_loan_types)
    & df["lead_quality"].isin(selected_lead_quality)
    & df["risk_category"].isin(selected_risk)
    & (df["lead_score"] >= minimum_score)
].copy()

if search_text.strip():
    search_value = search_text.strip().lower()

    customer_name_match = (
        filtered_df["customer_name"]
        .astype(str)
        .str.lower()
        .str.contains(
            search_value,
            na=False,
        )
    )

    customer_id_match = (
        filtered_df["customer_id"]
        .astype(str)
        .str.lower()
        .str.contains(
            search_value,
            na=False,
        )
    )

    filtered_df = filtered_df[
        customer_name_match | customer_id_match
    ]


st.sidebar.divider()

st.sidebar.caption(
    "Python · Streamlit · Google ADK · Gemini · "
    "Vertex AI · Cloud Run"
)


# =========================================================
# HEADER
# =========================================================

st.title("🏦 ProspectIQ AI")

st.markdown(
    """
**AI-powered loan prospect qualification, repayment-capacity analysis,  
product matching, risk evaluation and explainable underwriting support.**
"""
)

st.info(
    "Google ADK sequential multi-agent workflow powered by Gemini. "
    "The deterministic scoring engine remains the source of truth."
)


if filtered_df.empty:
    st.warning(
        "No prospects match the selected filters. "
        "Select at least one value under each filter category."
    )
    st.stop()


# =========================================================
# EXECUTIVE METRICS
# =========================================================

total_prospects = len(filtered_df)

high_quality_count = len(
    filtered_df[
        filtered_df["lead_quality"] == "High"
    ]
)

low_risk_count = len(
    filtered_df[
        filtered_df["risk_category"] == "Low"
    ]
)

high_risk_count = len(
    filtered_df[
        filtered_df["risk_category"] == "High"
    ]
)

average_lead_score = round(
    filtered_df["lead_score"].mean(),
    1,
)

metric_1, metric_2, metric_3, metric_4, metric_5 = st.columns(5)

metric_1.metric(
    "Prospects",
    total_prospects,
)

metric_2.metric(
    "High-Quality Leads",
    high_quality_count,
)

metric_3.metric(
    "Low-Risk Prospects",
    low_risk_count,
)

metric_4.metric(
    "High-Risk Cases",
    high_risk_count,
)

metric_5.metric(
    "Average Lead Score",
    average_lead_score,
)


top_prospect = filtered_df.sort_values(
    by="lead_score",
    ascending=False,
).iloc[0]

conversion_ready_count = len(
    filtered_df[
        (filtered_df["lead_quality"] == "High")
        & (filtered_df["risk_category"] == "Low")
    ]
)

st.success(
    f"{conversion_ready_count} prospects are high-quality and low-risk. "
    f"The priority prospect is {top_prospect['customer_name']} "
    f"with a lead score of {top_prospect['lead_score']}."
)


# =========================================================
# TABS
# =========================================================

dashboard_tab, pipeline_tab, assessment_tab, architecture_tab = st.tabs(
    [
        "Executive Dashboard",
        "Prospect Pipeline",
        "AI Customer Assessment",
        "Agent Architecture",
    ]
)


# =========================================================
# CHART HELPER
# =========================================================

def apply_chart_style(
    figure: go.Figure,
    title: str,
    height: int,
    bottom_margin: int = 60,
) -> None:
    figure.update_layout(
        title={
            "text": title,
            "x": 0.02,
            "xanchor": "left",
            "font": {
                "size": 18,
                "color": NAVY,
                "family": "Arial, sans-serif",
            },
        },
        height=height,
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font={
            "family": "Arial, sans-serif",
            "size": 13,
            "color": TEXT_DARK,
        },
        margin={
            "l": 75,
            "r": 50,
            "t": 70,
            "b": bottom_margin,
        },
        hoverlabel={
            "bgcolor": CARD_BG,
            "font": {
                "color": TEXT_DARK,
                "size": 13,
            },
        },
    )

    figure.update_xaxes(
        tickfont={
            "size": 12,
            "color": TEXT_DARK,
        },
        title_font={
            "size": 13,
            "color": TEXT_DARK,
        },
        gridcolor=GRID,
        linecolor=BORDER,
        zeroline=False,
        automargin=True,
    )

    figure.update_yaxes(
        tickfont={
            "size": 12,
            "color": TEXT_DARK,
        },
        title_font={
            "size": 13,
            "color": TEXT_DARK,
        },
        gridcolor=GRID,
        linecolor=BORDER,
        zeroline=False,
        automargin=True,
    )


# =========================================================
# TAB 1 — EXECUTIVE DASHBOARD
# =========================================================

with dashboard_tab:
    st.subheader(
        "Portfolio Intelligence Overview"
    )

    chart_col_1, chart_col_2 = st.columns(2)


    # -----------------------------------------------------
    # LEAD QUALITY DISTRIBUTION
    # -----------------------------------------------------

    lead_quality_data = (
        filtered_df["lead_quality"]
        .value_counts()
        .reindex(
            ["High", "Medium", "Low"],
            fill_value=0,
        )
        .rename_axis("Lead Quality")
        .reset_index(name="Prospects")
    )

    lead_quality_chart = px.bar(
        lead_quality_data,
        x="Prospects",
        y="Lead Quality",
        orientation="h",
        color="Lead Quality",
        text="Prospects",
        color_discrete_map={
            "High": GREEN,
            "Medium": ORANGE,
            "Low": RED,
        },
        category_orders={
            "Lead Quality": [
                "Low",
                "Medium",
                "High",
            ]
        },
    )

    lead_quality_chart.update_traces(
        textposition="outside",
        textfont={
            "size": 14,
            "color": TEXT_DARK,
        },
        width=0.48,
        cliponaxis=False,
        marker_line_width=0,
    )

    apply_chart_style(
        lead_quality_chart,
        "Lead Quality Distribution",
        390,
    )

    lead_quality_chart.update_layout(
        showlegend=False,
        xaxis_title="Number of Prospects",
        yaxis_title="",
    )

    lead_quality_chart.update_xaxes(
        dtick=1,
        range=[
            0,
            max(
                int(lead_quality_data["Prospects"].max()) + 2,
                3,
            ),
        ],
    )

    chart_col_1.plotly_chart(
        lead_quality_chart,
        width="stretch",
        config={
            "displayModeBar": False,
        },
    )


    # -----------------------------------------------------
    # PORTFOLIO RISK MIX
    # -----------------------------------------------------

    risk_data = (
        filtered_df["risk_category"]
        .value_counts()
        .reindex(
            ["Low", "Medium", "High"],
            fill_value=0,
        )
        .rename_axis("Risk Category")
        .reset_index(name="Prospects")
    )

    risk_chart = px.pie(
        risk_data,
        names="Risk Category",
        values="Prospects",
        hole=0.58,
        color="Risk Category",
        color_discrete_map={
            "Low": GREEN,
            "Medium": ORANGE,
            "High": RED,
        },
    )

    risk_chart.update_traces(
        textinfo="label+value",
        textposition="inside",
        textfont={
            "size": 13,
            "color": "white",
        },
        marker={
            "line": {
                "color": "white",
                "width": 2,
            }
        },
    )

    apply_chart_style(
        risk_chart,
        "Portfolio Risk Mix",
        390,
        bottom_margin=90,
    )

    risk_chart.update_layout(
        legend={
            "title": {
                "text": "Risk Category",
                "font": {
                    "color": TEXT_DARK,
                },
            },
            "font": {
                "size": 12,
                "color": TEXT_DARK,
            },
            "orientation": "h",
            "yanchor": "top",
            "y": -0.08,
            "xanchor": "center",
            "x": 0.5,
        },
    )

    chart_col_2.plotly_chart(
        risk_chart,
        width="stretch",
        config={
            "displayModeBar": False,
        },
    )


    # -----------------------------------------------------
    # LOAN PRODUCT DEMAND
    # -----------------------------------------------------

    st.subheader(
        "Loan Product Demand"
    )

    loan_demand_data = (
        filtered_df["requested_loan_type"]
        .value_counts()
        .rename_axis("Loan Product")
        .reset_index(name="Prospects")
        .sort_values(
            "Prospects",
            ascending=True,
        )
    )

    loan_chart = px.bar(
        loan_demand_data,
        x="Prospects",
        y="Loan Product",
        orientation="h",
        text="Prospects",
        color_discrete_sequence=[
            BLUE
        ],
    )

    loan_chart.update_traces(
        textposition="outside",
        textfont={
            "size": 14,
            "color": TEXT_DARK,
        },
        width=0.52,
        cliponaxis=False,
        marker_line_width=0,
    )

    apply_chart_style(
        loan_chart,
        "Demand by Requested Loan Product",
        420,
    )

    loan_chart.update_layout(
        showlegend=False,
        xaxis_title="Number of Prospects",
        yaxis_title="",
    )

    loan_chart.update_xaxes(
        dtick=1,
        range=[
            0,
            max(
                int(loan_demand_data["Prospects"].max()) + 2,
                3,
            ),
        ],
    )

    st.plotly_chart(
        loan_chart,
        width="stretch",
        config={
            "displayModeBar": False,
        },
    )


    # -----------------------------------------------------
    # AFFORDABILITY AND RISK ANALYSIS
    # -----------------------------------------------------

    st.subheader(
        "Affordability and Risk Analysis"
    )

    affordability_chart = px.scatter(
        filtered_df,
        x="monthly_income",
        y="suggested_emi",
        size="lead_score",
        color="risk_category",
        hover_name="customer_name",
        hover_data={
            "requested_loan_type": True,
            "lead_quality": True,
            "repayment_capacity": True,
            "monthly_income": ":,.0f",
            "suggested_emi": ":,.0f",
            "lead_score": ":.1f",
        },
        labels={
            "monthly_income": "Monthly Income",
            "suggested_emi": "Suggested EMI",
            "risk_category": "Risk Category",
        },
        color_discrete_map={
            "Low": GREEN,
            "Medium": ORANGE,
            "High": RED,
        },
        size_max=22,
    )

    affordability_chart.update_traces(
        marker={
            "opacity": 0.88,
            "line": {
                "width": 1.5,
                "color": "white",
            },
        }
    )

    apply_chart_style(
        affordability_chart,
        "Monthly Income vs Suggested EMI",
        520,
        bottom_margin=125,
    )

    affordability_chart.update_layout(
        legend={
            "title": {
                "text": "Risk Category",
                "font": {
                    "color": TEXT_DARK,
                },
            },
            "font": {
                "size": 12,
                "color": TEXT_DARK,
            },
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "center",
            "x": 0.5,
        },
        xaxis_title="Monthly Income (₹)",
        yaxis_title="Suggested EMI (₹)",
    )

    affordability_chart.update_xaxes(
        tickprefix="₹",
        tickformat=",",
        title_standoff=20,
    )

    affordability_chart.update_yaxes(
        tickprefix="₹",
        tickformat=",",
        title_standoff=20,
    )

    st.plotly_chart(
        affordability_chart,
        width="stretch",
        config={
            "displayModeBar": False,
        },
    )


# =========================================================
# TAB 2 — PROSPECT PIPELINE
# =========================================================

with pipeline_tab:
    st.subheader(
        "Ranked Prospect Pipeline"
    )

    pipeline_columns = [
        "customer_id",
        "customer_name",
        "requested_loan_type",
        "lead_score",
        "lead_quality",
        "monthly_income",
        "disposable_income",
        "suggested_emi",
        "repayment_capacity",
        "eligible_products",
        "risk_category",
        "next_best_action",
    ]

    pipeline_df = filtered_df.sort_values(
        by=[
            "lead_score",
            "suggested_emi",
        ],
        ascending=[
            False,
            False,
        ],
    )[pipeline_columns].copy()

    st.dataframe(
        pipeline_df,
        width="stretch",
        hide_index=True,
        column_config={
            "customer_id": "Customer ID",
            "customer_name": "Customer Name",
            "requested_loan_type": "Requested Loan",

            "lead_score": st.column_config.ProgressColumn(
                "Lead Score",
                min_value=0,
                max_value=100,
                format="%.1f",
            ),

            "lead_quality": "Lead Quality",

            "monthly_income": st.column_config.NumberColumn(
                "Monthly Income",
                format="₹%d",
            ),

            "disposable_income": st.column_config.NumberColumn(
                "Disposable Income",
                format="₹%d",
            ),

            "suggested_emi": st.column_config.NumberColumn(
                "Suggested EMI",
                format="₹%d",
            ),

            "repayment_capacity": "Repayment Capacity",
            "eligible_products": "Eligible Products",
            "risk_category": "Risk",
            "next_best_action": "Next Best Action",
        },
    )

    pipeline_csv = pipeline_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Prospect Pipeline",
        data=pipeline_csv,
        file_name="prospectiq_pipeline.csv",
        mime="text/csv",
    )


# =========================================================
# TAB 3 — AI CUSTOMER ASSESSMENT
# =========================================================

with assessment_tab:
    st.subheader(
        "Customer-Level Decision Support"
    )

    selected_customer_id = st.selectbox(
        "Select a customer",
        options=filtered_df["customer_id"].tolist(),
        format_func=lambda customer_id: (
            filtered_df.loc[
                filtered_df["customer_id"] == customer_id,
                "customer_name",
            ].iloc[0]
            + f" ({customer_id})"
        ),
    )

    customer = filtered_df[
        filtered_df["customer_id"] == selected_customer_id
    ].iloc[0]

    detail_1, detail_2, detail_3, detail_4 = st.columns(4)

    detail_1.metric(
        "Lead Score",
        customer["lead_score"],
    )

    detail_2.metric(
        "Lead Quality",
        customer["lead_quality"],
    )

    detail_3.metric(
        "Risk Category",
        customer["risk_category"],
    )

    detail_4.metric(
        "Suggested EMI",
        f"₹{customer['suggested_emi']:,.0f}",
    )

    financial_1, financial_2, financial_3 = st.columns(3)

    financial_1.metric(
        "Monthly Income",
        f"₹{customer['monthly_income']:,.0f}",
    )

    financial_2.metric(
        "Disposable Income",
        f"₹{customer['disposable_income']:,.0f}",
    )

    financial_3.metric(
        "Repayment Capacity",
        customer["repayment_capacity"],
    )

    st.subheader(
        "Deterministic Decision Engine"
    )

    st.write(
        f"**Requested Product:** "
        f"{customer['requested_loan_type']}"
    )

    st.write(
        f"**Eligible Products:** "
        f"{customer['eligible_products']}"
    )

    st.write(
        f"**Next Best Action:** "
        f"{customer['next_best_action']}"
    )

    st.write(
        f"**Underwriting Recommendation:** "
        f"{customer['underwriting_recommendation']}"
    )

    st.divider()

    st.subheader(
        "Gemini Multi-Agent Assessment"
    )

    st.caption(
        "The deterministic scoring engine remains the source of truth. "
        "Gemini and Google ADK explain the results through a sequential "
        "specialist-agent workflow."
    )

    assessment_key = (
        f"assessment_{selected_customer_id}"
    )

    if st.button(
        "Generate Gemini Multi-Agent Report",
        type="primary",
    ):
        with st.spinner(
            "Running the Google ADK multi-agent workflow..."
        ):
            try:
                generated_report = generate_ai_assessment(
                    selected_customer_id
                )

                st.session_state[
                    assessment_key
                ] = generated_report

            except Exception as error:
                st.error(
                    "The Gemini assessment could not be generated."
                )

                st.exception(error)

    existing_report = st.session_state.get(
        assessment_key
    )

    if existing_report:
        st.markdown(
            existing_report
        )

    customer_report = pd.DataFrame(
        {
            "Field": [
                "Customer ID",
                "Customer Name",
                "Requested Loan",
                "Lead Score",
                "Lead Quality",
                "Monthly Income",
                "Disposable Income",
                "Suggested EMI",
                "Repayment Capacity",
                "Eligible Products",
                "Risk Category",
                "Next Best Action",
                "Underwriting Recommendation",
            ],
            "Value": [
                customer["customer_id"],
                customer["customer_name"],
                customer["requested_loan_type"],
                customer["lead_score"],
                customer["lead_quality"],
                customer["monthly_income"],
                customer["disposable_income"],
                customer["suggested_emi"],
                customer["repayment_capacity"],
                customer["eligible_products"],
                customer["risk_category"],
                customer["next_best_action"],
                customer["underwriting_recommendation"],
            ],
        }
    )

    customer_csv = customer_report.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Customer Summary",
        data=customer_csv,
        file_name=(
            f"{selected_customer_id}"
            "_underwriting_summary.csv"
        ),
        mime="text/csv",
    )


# =========================================================
# TAB 4 — AGENT ARCHITECTURE
# =========================================================

with architecture_tab:
    st.subheader(
        "Google ADK Sequential Multi-Agent Workflow"
    )

    st.write(
        "Every specialist agent runs in a fixed sequence. "
        "Each output is stored in shared ADK session state "
        "and passed to the next agent."
    )

    architecture_data = [
        {
            "Step": 1,
            "Agent": "Prospect Intelligence Agent",
            "Responsibility": (
                "Explains lead quality, customer intent and engagement."
            ),
            "Output": "prospect_analysis",
        },
        {
            "Step": 2,
            "Agent": "Repayment Capacity Agent",
            "Responsibility": (
                "Explains disposable income and EMI affordability."
            ),
            "Output": "repayment_analysis",
        },
        {
            "Step": 3,
            "Agent": "Loan Recommendation Agent",
            "Responsibility": (
                "Explains product suitability and next-best action."
            ),
            "Output": "product_analysis",
        },
        {
            "Step": 4,
            "Agent": "Underwriting Assistant Agent",
            "Responsibility": (
                "Explains risk and required verification."
            ),
            "Output": "underwriting_analysis",
        },
        {
            "Step": 5,
            "Agent": "Decision Report Agent",
            "Responsibility": (
                "Combines specialist outputs into one report."
            ),
            "Output": "final_report",
        },
    ]

    st.dataframe(
        pd.DataFrame(
            architecture_data
        ),
        width="stretch",
        hide_index=True,
    )

    st.code(
        """
Deterministic Prospect Snapshot
            ↓
Prospect Intelligence Agent
            ↓
Repayment Capacity Agent
            ↓
Loan Recommendation Agent
            ↓
Underwriting Assistant Agent
            ↓
Decision Report Agent
            ↓
Streamlit Executive Dashboard
""",
        language="text",
    )

    st.warning(
        "This prototype uses synthetic banking data. "
        "Final lending decisions require bank policy checks, "
        "customer consent, document verification, credit-bureau "
        "checks and authorized human review."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "ProspectIQ AI · IDBI Innovate 2026 · "
    "Python · Streamlit · Google ADK · Gemini · "
    "Vertex AI · Cloud Run"
)