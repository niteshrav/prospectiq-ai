# ProspectIQ AI

ProspectIQ AI is an AI-powered loan prospect intelligence platform developed for IDBI Innovate 2026 under Problem Statement 2: Prospect Assist AI.

It helps banking teams identify high-intent, financially capable loan prospects, assess repayment capacity, recommend suitable products, evaluate risk, and generate explainable underwriting decision-support reports.

## Problem Statement

Retail-lending teams often depend on traditional financial and demographic indicators to identify prospects.

This creates several challenges:

- Limited visibility into genuine customer intent
- Time-consuming manual assessment of repayment capacity
- Difficulty prioritizing conversion-ready leads
- Inconsistent product recommendations
- Limited explainability in prospect evaluation

Banks need a data-driven system that can identify eligible, financially capable, and genuinely interested prospects using transactional, behavioural, and affordability indicators.

## Proposed Solution

ProspectIQ AI combines:

1. A deterministic prospect-scoring and financial-analysis engine
2. A Gemini-powered sequential multi-agent workflow built using Google Agent Development Kit

The deterministic engine calculates:

- Lead score
- Lead-quality classification
- Disposable income
- Suggested EMI
- Repayment capacity
- Risk category
- Eligible loan products
- Next-best action
- Underwriting recommendation

Gemini and Google ADK then transform these results into an explainable banking decision-support report.

## Google ADK Multi-Agent Workflow

ProspectIQ AI uses a Google ADK SequentialAgent workflow.

The agents execute in this fixed order:

1. **Prospect Intelligence Agent**  
   Explains customer intent, engagement indicators, lead quality, and sales priority.

2. **Repayment Capacity Agent**  
   Explains disposable income, EMI affordability, repayment capacity, and verification requirements.

3. **Loan Recommendation Agent**  
   Explains product suitability and recommends the next-best sales action.

4. **Underwriting Assistant Agent**  
   Explains risk indicators, positive factors, concerns, and required human verification.

5. **Decision Report Agent**  
   Consolidates all specialist outputs into one explainable decision-support report.

Each agent stores its output in shared ADK session state for use by the next agent.

## Key Features

- Searchable and filterable prospect portfolio
- Lead-quality segmentation
- Repayment-capacity assessment
- Suggested EMI calculation
- Risk-category analysis
- Loan-product recommendation
- Ranked prospect pipeline
- Customer-level decision support
- Gemini-generated multi-agent assessment
- Downloadable prospect and customer reports
- Human-in-the-loop underwriting safeguards

## Technology Stack

- Python
- Streamlit
- Pandas
- Plotly
- Google Agent Development Kit
- Gemini 2.5 Flash
- Vertex AI
- Google Cloud Run
- Docker
- GitHub

## Architecture

```text
Synthetic Customer and Transaction Data
                    ↓
Deterministic Prospect Scoring Engine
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

Responsible AI

ProspectIQ AI is a decision-support prototype. It does not autonomously approve or reject loans.

The deterministic scoring engine remains the source of truth. Gemini explains and consolidates the calculated results but does not override them.

Final lending decisions require:

Bank-policy validation
Customer consent
Document verification
Credit-bureau checks
Authorized human review

The current prototype uses synthetic data for demonstration purposes.

Live Application

https://prospectiq-ai-rprbeonp4a-el.a.run.app

GitHub Repository

https://github.com/niteshrav/prospectiq-ai

Developed By
Nitesh Rav