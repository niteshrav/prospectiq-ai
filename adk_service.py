from __future__ import annotations

import asyncio
import json
import os
import random
import time
import uuid
from typing import Any

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents import analyze_prospects


# =========================================================
# CONFIGURATION
# =========================================================

APP_NAME = "prospectiq_ai"

MODEL_NAME = os.getenv(
    "PROSPECTIQ_GEMINI_MODEL",
    "gemini-2.5-flash",
)


# =========================================================
# CUSTOMER DATA
# =========================================================

def _convert_to_python_value(value: Any) -> Any:
    """
    Convert NumPy/Pandas scalar values into normal Python values
    so that the prospect snapshot can be serialized to JSON.
    """

    if hasattr(value, "item"):
        return value.item()

    if isinstance(value, float) and value != value:
        return None

    return value


def get_customer_snapshot(customer_id: str) -> dict[str, Any]:
    """
    Return the deterministic ProspectIQ result for one customer.
    """

    prospects = analyze_prospects()

    customer_result = prospects[
        prospects["customer_id"] == customer_id
    ]

    if customer_result.empty:
        raise ValueError(
            f"No customer was found with ID {customer_id}."
        )

    raw_record = customer_result.iloc[0].to_dict()

    cleaned_record = {
        key: _convert_to_python_value(value)
        for key, value in raw_record.items()
    }

    return cleaned_record


# =========================================================
# ADK SPECIALIST AGENTS
# =========================================================

prospect_intelligence_agent = LlmAgent(
    name="ProspectIntelligenceAgent",
    model=MODEL_NAME,
    description=(
        "Interprets prospect intent, engagement indicators "
        "and deterministic lead-quality results."
    ),
    instruction="""
You are the Prospect Intelligence Agent for a regulated bank.

The user message contains a deterministic ProspectIQ customer snapshot.

Analyze only the supplied information.

Explain:

1. The customer's lead-quality classification.
2. The strongest indicators of genuine loan interest.
3. The strongest digital or transactional engagement signals.
4. Any weak or uncertain engagement indicators.
5. The appropriate sales priority.

Important rules:

- Do not recalculate or change the lead score.
- Do not invent customer information.
- Do not approve or reject a loan.
- Treat the deterministic ProspectIQ values as the source of truth.
- Keep the response concise and under 160 words.
""",
    output_key="prospect_analysis",
)


repayment_capacity_agent = LlmAgent(
    name="RepaymentCapacityAgent",
    model=MODEL_NAME,
    description=(
        "Interprets disposable income, suggested EMI "
        "and repayment-capacity results."
    ),
    instruction="""
You are the Repayment Capacity Agent for a regulated bank.

Review the original deterministic customer snapshot and the prior
Prospect Intelligence Agent output below.

PROSPECT INTELLIGENCE OUTPUT:

{prospect_analysis}

Explain:

1. The customer's monthly income and expenses.
2. The disposable-income position.
3. The suggested EMI.
4. The repayment-capacity classification.
5. Affordability strengths.
6. Any financial information that requires verification.

Important rules:

- Do not change the calculated disposable income or suggested EMI.
- Do not invent credit-bureau data.
- Do not make a final lending decision.
- Treat the deterministic ProspectIQ values as the source of truth.
- Keep the response concise and under 160 words.
""",
    output_key="repayment_analysis",
)


loan_recommendation_agent = LlmAgent(
    name="LoanRecommendationAgent",
    model=MODEL_NAME,
    description=(
        "Interprets loan-product suitability "
        "and recommends a next-best sales action."
    ),
    instruction="""
You are the Loan Recommendation Agent for a regulated bank.

Use the original deterministic customer snapshot and these completed
specialist analyses.

PROSPECT INTELLIGENCE:

{prospect_analysis}

REPAYMENT CAPACITY:

{repayment_analysis}

Explain:

1. Why the listed eligible products may suit the customer.
2. Whether the requested loan product appears appropriate.
3. Which product should be discussed first.
4. The next-best action for the banking sales team.
5. Any product-suitability caveat.

Important rules:

- Do not invent loan products that are not listed in the snapshot.
- Do not change the deterministic eligibility result.
- Do not state that a loan has been approved.
- Keep the response concise and under 160 words.
""",
    output_key="product_analysis",
)


underwriting_assistant_agent = LlmAgent(
    name="UnderwritingAssistantAgent",
    model=MODEL_NAME,
    description=(
        "Interprets risk indicators and produces "
        "human-review and verification guidance."
    ),
    instruction="""
You are the Underwriting Assistant Agent for a regulated bank.

Use the original deterministic customer snapshot and the completed
specialist analyses below.

PROSPECT INTELLIGENCE:

{prospect_analysis}

REPAYMENT CAPACITY:

{repayment_analysis}

PRODUCT SUITABILITY:

{product_analysis}

Explain:

1. The deterministic risk category.
2. Positive underwriting indicators.
3. Risk or affordability concerns.
4. Documents or information that must be verified.
5. The recommended human underwriting action.

Important rules:

- Do not override the deterministic risk category.
- Never claim that the loan is finally approved.
- Clearly state that authorized human review is required.
- Do not invent credit history or bureau information.
- Keep the response concise and under 190 words.
""",
    output_key="underwriting_analysis",
)


decision_report_agent = LlmAgent(
    name="DecisionReportAgent",
    model=MODEL_NAME,
    description=(
        "Combines all specialist outputs into one "
        "explainable banking decision-support report."
    ),
    instruction="""
You are the final ProspectIQ Decision Report Agent.

Create one concise and professional banking decision-support report
from the specialist outputs below.

PROSPECT INTELLIGENCE:

{prospect_analysis}

REPAYMENT CAPACITY:

{repayment_analysis}

PRODUCT SUITABILITY:

{product_analysis}

UNDERWRITING REVIEW:

{underwriting_analysis}

Use exactly these headings:

### Executive Summary

### Lead Quality and Customer Intent

### Repayment Capacity

### Product Suitability

### Risk and Verification

### Next Best Action

### Human Review Notice

Requirements:

- Keep the complete report under 550 words.
- Do not invent facts.
- Do not recalculate deterministic values.
- Do not describe the result as final loan approval.
- State clearly that final lending decisions require bank-policy checks,
  document verification and authorized human review.
""",
    output_key="final_report",
)


# =========================================================
# SEQUENTIAL MULTI-AGENT WORKFLOW
# =========================================================

root_agent = SequentialAgent(
    name="ProspectIQSequentialWorkflow",
    description=(
        "Runs the ProspectIQ specialist agents in a fixed sequence "
        "and produces one consolidated decision-support report."
    ),
    sub_agents=[
        prospect_intelligence_agent,
        repayment_capacity_agent,
        loan_recommendation_agent,
        underwriting_assistant_agent,
        decision_report_agent,
    ],
)


# =========================================================
# ADK WORKFLOW EXECUTION
# =========================================================

async def _run_assessment(customer_id: str) -> str:
    """
    Run the complete Google ADK sequential workflow for one customer.
    """

    snapshot = get_customer_snapshot(customer_id)

    user_id = "prospectiq_streamlit_user"
    session_id = str(uuid.uuid4())

    session_service = InMemorySessionService()

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )

    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    snapshot_json = json.dumps(
        snapshot,
        indent=2,
        ensure_ascii=False,
    )

    user_message = types.Content(
        role="user",
        parts=[
            types.Part(
                text=(
                    "Run the complete ProspectIQ sequential multi-agent "
                    "assessment for the deterministic customer snapshot "
                    "below.\n\n"
                    f"{snapshot_json}"
                )
            )
        ],
    )

    final_report = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=user_message,
    ):
        if not event.is_final_response():
            continue

        if not event.content:
            continue

        if not event.content.parts:
            continue

        response_parts = []

        for part in event.content.parts:
            text = getattr(part, "text", None)

            if text:
                response_parts.append(text)

        if response_parts:
            # SequentialAgent generates final responses for its agents.
            # The last final response is produced by DecisionReportAgent.
            final_report = "\n".join(response_parts)

    if not final_report.strip():
        raise RuntimeError(
            "The Google ADK workflow completed without returning "
            "a final decision-support report."
        )

    return final_report


# =========================================================
# RETRY HANDLING
# =========================================================

def _is_retryable_error(error: Exception) -> bool:
    """
    Return True for temporary Gemini/Vertex AI capacity errors.
    """

    error_text = str(error).lower()

    retryable_markers = [
        "429",
        "resource_exhausted",
        "resource exhausted",
        "temporarily unavailable",
        "service unavailable",
        "503",
        "deadline exceeded",
        "timeout",
    ]

    return any(
        marker in error_text
        for marker in retryable_markers
    )


def generate_ai_assessment(customer_id: str) -> str:
    """
    Synchronous Streamlit wrapper with exponential-backoff retries.
    """

    maximum_attempts = 4
    base_delay_seconds = 4

    last_error: Exception | None = None

    for attempt_number in range(1, maximum_attempts + 1):
        try:
            return asyncio.run(
                _run_assessment(customer_id)
            )

        except Exception as error:
            last_error = error

            if not _is_retryable_error(error):
                raise

            if attempt_number == maximum_attempts:
                break

            exponential_delay = (
                base_delay_seconds
                * (2 ** (attempt_number - 1))
            )

            jitter = random.uniform(0.5, 2.0)

            time.sleep(
                exponential_delay + jitter
            )

    raise RuntimeError(
        "Gemini is temporarily busy after multiple attempts. "
        "Please wait approximately one minute and try again."
    ) from last_error