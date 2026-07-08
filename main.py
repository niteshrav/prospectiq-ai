import streamlit as st
from agents import analyze_prospects

st.set_page_config(page_title="ProspectIQ AI", layout="wide")

df = analyze_prospects()

st.title("🏦 ProspectIQ AI")
st.subheader("AI-Powered Loan Prospect Intelligence Platform")

st.write(
    "ProspectIQ AI helps banks identify eligible, high-intent loan prospects using "
    "transaction behavior, repayment capacity, lead scoring, and AI-assisted underwriting insights."
)

high_quality = len(df[df["lead_quality"] == "High"])
high_risk = len(df[df["risk_category"] == "High"])
avg_lead_score = round(df["lead_score"].mean(), 2)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Prospects", len(df))
col2.metric("High Quality Leads", high_quality)
col3.metric("High Risk Cases", high_risk)
col4.metric("Average Lead Score", avg_lead_score)

st.divider()

st.header("Top Prospect Intelligence")
st.dataframe(df.sort_values(by="lead_score", ascending=False), width="stretch")

st.divider()

st.header("Loan Product Demand")
st.bar_chart(df["requested_loan_type"].value_counts())

st.divider()

st.header("Risk Category Distribution")
st.bar_chart(df["risk_category"].value_counts())

st.divider()

st.header("Underwriting Recommendations")
st.dataframe(
    df[
        [
            "customer_name",
            "requested_loan_type",
            "lead_score",
            "lead_quality",
            "repayment_capacity",
            "eligible_products",
            "risk_category",
            "underwriting_recommendation",
        ]
    ],
    width="stretch",
)

st.divider()

st.header("AI Agent Workflow")
st.markdown(
    """
**Prospect Intelligence Agent** → evaluates lead quality and customer intent  
**Repayment Capacity Agent** → estimates disposable income and EMI capacity  
**Loan Recommendation Agent** → suggests suitable loan products  
**Underwriting Assistant Agent** → produces risk category and underwriting recommendation
"""
)