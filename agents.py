from __future__ import annotations

from pathlib import Path

import pandas as pd


DATASET_PATH = Path(__file__).resolve().parent / "loan_dataset.csv"


REQUIRED_COLUMNS = {
    "customer_id",
    "customer_name",
    "age",
    "monthly_income",
    "monthly_expenses",
    "avg_balance",
    "transaction_count",
    "credit_utilization",
    "existing_loans",
    "loan_interest_score",
    "digital_activity_score",
    "requested_loan_type",
    "requested_loan_amount",
}


def _load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. "
            "Ensure loan_dataset.csv is present."
        )

    df = pd.read_csv(DATASET_PATH)

    missing_columns = REQUIRED_COLUMNS.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    numeric_columns = [
        "age",
        "monthly_income",
        "monthly_expenses",
        "avg_balance",
        "transaction_count",
        "credit_utilization",
        "existing_loans",
        "loan_interest_score",
        "digital_activity_score",
        "requested_loan_amount",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    return df


def _calculate_lead_score(row: pd.Series) -> float:
    interest_component = row["loan_interest_score"] * 0.30
    digital_component = row["digital_activity_score"] * 0.20

    transaction_component = min(
        row["transaction_count"] / 100 * 100,
        100,
    ) * 0.15

    balance_component = min(
        row["avg_balance"] / 200000 * 100,
        100,
    ) * 0.10

    disposable_income = max(
        row["monthly_income"] - row["monthly_expenses"],
        0,
    )

    income_component = min(
        disposable_income / 75000 * 100,
        100,
    ) * 0.15

    utilization_score = max(
        100 - row["credit_utilization"],
        0,
    )

    utilization_component = utilization_score * 0.10

    score = (
        interest_component
        + digital_component
        + transaction_component
        + balance_component
        + income_component
        + utilization_component
    )

    return round(min(max(score, 0), 100), 2)


def _classify_lead_quality(score: float) -> str:
    if score >= 75:
        return "High"

    if score >= 55:
        return "Medium"

    return "Low"


def _calculate_repayment_capacity(
    disposable_income: float,
) -> tuple[float, str]:
    suggested_emi = max(disposable_income * 0.40, 0)

    if suggested_emi >= 25000:
        capacity = "Strong"
    elif suggested_emi >= 12000:
        capacity = "Moderate"
    else:
        capacity = "Weak"

    return round(suggested_emi, 2), capacity


def _calculate_risk_category(row: pd.Series) -> str:
    risk_points = 0

    if row["credit_utilization"] >= 70:
        risk_points += 3
    elif row["credit_utilization"] >= 50:
        risk_points += 2
    elif row["credit_utilization"] >= 35:
        risk_points += 1

    if row["existing_loans"] >= 3:
        risk_points += 3
    elif row["existing_loans"] == 2:
        risk_points += 2
    elif row["existing_loans"] == 1:
        risk_points += 1

    if row["repayment_capacity"] == "Weak":
        risk_points += 3
    elif row["repayment_capacity"] == "Moderate":
        risk_points += 1

    if row["requested_loan_amount"] > row["monthly_income"] * 30:
        risk_points += 2

    if risk_points >= 6:
        return "High"

    if risk_points >= 3:
        return "Medium"

    return "Low"


def _recommend_products(row: pd.Series) -> str:
    products: list[str] = []

    requested_product = str(row["requested_loan_type"]).strip()

    if (
        row["repayment_capacity"] in {"Strong", "Moderate"}
        and row["risk_category"] != "High"
    ):
        products.append(requested_product)

    if (
        row["monthly_income"] >= 70000
        and row["risk_category"] == "Low"
    ):
        products.append("Pre-approved Personal Loan")

    if (
        row["avg_balance"] >= 100000
        and row["risk_category"] == "Low"
    ):
        products.append("Premium Credit Line")

    if (
        row["monthly_income"] >= 100000
        and row["repayment_capacity"] == "Strong"
    ):
        products.append("Home Loan Top-up")

    if not products:
        products.append("Manual Eligibility Review")

    unique_products = list(dict.fromkeys(products))

    return ", ".join(unique_products)


def _next_best_action(row: pd.Series) -> str:
    if (
        row["lead_quality"] == "High"
        and row["risk_category"] == "Low"
    ):
        return "Priority follow-up and document verification"

    if (
        row["lead_quality"] == "High"
        and row["risk_category"] == "Medium"
    ):
        return "Priority follow-up with enhanced risk verification"

    if row["lead_quality"] == "Medium":
        return "Nurture prospect and verify financial documents"

    return "Low-priority follow-up or manual review"


def _underwriting_recommendation(row: pd.Series) -> str:
    if (
        row["risk_category"] == "Low"
        and row["repayment_capacity"] == "Strong"
    ):
        return (
            "Proceed to policy and document verification for an "
            "eligible product."
        )

    if row["risk_category"] == "Low":
        return (
            "Proceed with document verification and affordability checks."
        )

    if row["risk_category"] == "Medium":
        return (
            "Perform enhanced underwriting review before any lending decision."
        )

    return (
        "Manual underwriting review required; do not proceed without "
        "additional verification."
    )


def analyze_prospects() -> pd.DataFrame:
    df = _load_dataset().copy()

    df["disposable_income"] = (
        df["monthly_income"] - df["monthly_expenses"]
    ).clip(lower=0)

    repayment_results = df["disposable_income"].apply(
        _calculate_repayment_capacity
    )

    df["suggested_emi"] = repayment_results.apply(
        lambda result: result[0]
    )

    df["repayment_capacity"] = repayment_results.apply(
        lambda result: result[1]
    )

    df["lead_score"] = df.apply(
        _calculate_lead_score,
        axis=1,
    )

    df["lead_quality"] = df["lead_score"].apply(
        _classify_lead_quality
    )

    df["risk_category"] = df.apply(
        _calculate_risk_category,
        axis=1,
    )

    df["eligible_products"] = df.apply(
        _recommend_products,
        axis=1,
    )

    df["next_best_action"] = df.apply(
        _next_best_action,
        axis=1,
    )

    df["underwriting_recommendation"] = df.apply(
        _underwriting_recommendation,
        axis=1,
    )

    return df.sort_values(
        by="lead_score",
        ascending=False,
    ).reset_index(drop=True)