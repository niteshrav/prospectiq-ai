from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any

from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agents import analyze_prospects


APP_NAME = "prospectiq_ai"
MODEL_NAME = os.getenv(
    "PROSPECTIQ_GEMINI_MODEL",
    "gemini-2.5-flash",
)


def _clean_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()

    return value


def get_customer_snapshot(customer_id: str) -> dict[str, Any]:
    df = analyze_prospects()

    result = df[df["customer_id"] == customer_id]

    if result.empty:
        raise ValueError(
            f"No customer found for ID {customer_id}."
        )

    record = result.iloc[0].to_dict()

    return {
        key: _clean_value(value)
        for key, value in record.items()
    }


prospect_agent = LlmAgent(
    name="ProspectIntelligenceAgent",
    model=MODEL_NAME,
    description=(
        "Explains lead quality, customer intent and engagement indicators."
    ),
    instruction="""
You are the Prospect Intelligence Agent for a regulated bank.

The user's message contains a deterministic customer snapshot.

Analyze only the supplied values.

Provide:
- Lead-quality interpretation
- Strongest intent signals
- Weak or uncertain engagement signals
- Sales-priority explanation

Do not recalculate the lead score.
Do not invent any data.
Do not approve or reject a loan.

Keep the result under 140 words.
""",
    output_key="prospect_analysis",
)


repayment_agent = LlmAgent(
    name="RepaymentCapacityAgent",
    model=MODEL_NAME,
    description=(
        "Explains affordability, disposable income and EMI capacity."
    ),
    instruction="""
You are the Repayment Capacity Agent.

Review the original customer snapshot and this prior analysis:

{prospect_analysis}

Explain:
- Disposable income
- Suggested EMI
- Repayment-capacity classification
- Affordability strengths
- Verification concerns

Do not change any calculated values.
Do not make a final lending decision.

Keep the result under 140 words.
""",
    output_key="repayment_analysis",
)


recommendation_agent = LlmAgent(
    name="LoanRecommendationAgent",
    model=MODEL_NAME,
    description=(
        "Explains product suitability and next-best actions."
    ),
    instruction="""
You are the Loan Recommendation Agent.

Use the original customer snapshot and these prior outputs:

Prospect analysis:
{prospect_analysis}

Repayment analysis:
{repayment_analysis}

Explain:
- Why the listed eligible products may fit
- Which requested product should be considered first
- The recommended next-best sales action
- Any product suitability caveat

Do not invent products beyond those contained in the snapshot.
Do not approve a loan.

Keep the result under 140 words.
""",
    output_key="product_analysis",
)


underwriting_agent = LlmAgent(
    name="UnderwritingAssistantAgent",
    model=MODEL_NAME,
    description=(
        "Explains risk and verification requirements."
    ),
    instruction="""
You are the Underwriting Assistant Agent.

Use the original customer snapshot and these analyses:

Prospect:
{prospect_analysis}

Repayment:
{repayment_analysis}

Product:
{product_analysis}

Provide:
- Risk-category explanation
- Positive indicators
- Risk indicators
- Required verification steps
- Recommended human underwriting action

Clearly state that the output is decision support only.
Never state that a loan is finally approved.

Keep the result under 170 words.
""",
    output_key="underwriting_analysis",
)


final_report_agent = LlmAgent(
    name="DecisionReportAgent",
    model=MODEL_NAME,
    description=(
        "Combines all specialist outputs into one concise report."
    ),
    instruction="""
You are the ProspectIQ Decision Report Agent.

Create one concise, professional banking report from:

PROSPECT INTELLIGENCE
{prospect_analysis}

REPAYMENT CAPACITY
{repayment_analysis}

PRODUCT SUITABILITY
{product_analysis}

UNDERWRITING REVIEW
{underwriting_analysis}

Use exactly these headings:

### Executive Summary
### Lead Quality
### Repayment Capacity
### Product Suitability
### Risk and Verification
### Next Best Action
### Human Review Notice

Keep the complete report under 500 words.

Do not invent facts.
Do not override deterministic values.
Do not describe the result as final loan approval.
""",
    output_key="final_report",
)


root_agent = SequentialAgent(
    name="ProspectIQSequentialWorkflow",
    description=(
        "Runs ProspectIQ specialist agents in a strict sequence."
    ),
    sub_agents=[
        prospect_agent,
        repayment_agent,
        recommendation_agent,
        underwriting_agent,
        final_report_agent,
    ],
)


async def _run_assessment(customer_id: str) -> str:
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

    snapshot_text = json.dumps(
        snapshot,
        indent=2,
        ensure_ascii=False,
    )

    message = types.Content(
        role="user",
        parts=[
            types.Part(
                text=(
                    "Run the complete ProspectIQ multi-agent workflow "
                    "for the following deterministic customer snapshot.\n\n"
                    f"{snapshot_text}"
                )
            )
        ],
    )

    final_response = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message,
    ):
        if not event.is_final_response():
            continue

        if not event.content or not event.content.parts:
            continue

        text_parts = [
            part.text
            for part in event.content.parts
            if getattr(part, "text", None)
        ]

        if text_parts:
            final_response = "\n".join(text_parts)

    if not final_response:
        raise RuntimeError(
            "The ADK workflow completed without returning a final report."
        )

    return final_response


def generate_ai_assessment(customer_id: str) -> str:
    try:
        return asyncio.run(
            _run_assessment(customer_id)
        )
    except RuntimeError as error:
        if "asyncio.run()" not in str(error):
            raise

        loop = asyncio.new_event_loop()

        try:
            return loop.run_until_complete(
                _run_assessment(customer_id)
            )
        finally:
            loop.close()