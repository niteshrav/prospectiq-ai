import pandas as pd


def prospect_intelligence_agent(row):
    score = (
        row["loan_interest_score"] * 0.35
        + row["digital_activity_score"] * 0.25
        + min(row["transaction_count"], 100) * 0.20
        + (100 - row["credit_utilization"]) * 0.20
    )

    if score >= 80:
        quality = "High"
    elif score >= 65:
        quality = "Medium"
    else:
        quality = "Low"

    return round(score, 2), quality


def repayment_capacity_agent(row):
    disposable_income = row["monthly_income"] - row["monthly_expenses"]
    suggested_emi = disposable_income * 0.40

    if suggested_emi >= 25000:
        capacity = "Strong"
    elif suggested_emi >= 12000:
        capacity = "Moderate"
    else:
        capacity = "Weak"

    return int(disposable_income), int(suggested_emi), capacity


def loan_recommendation_agent(row, suggested_emi, lead_quality):
    income = row["monthly_income"]
    utilization = row["credit_utilization"]
    existing_loans = row["existing_loans"]

    eligible_products = []

    if income >= 45000 and utilization <= 65 and existing_loans <= 2:
        eligible_products.append("Personal Loan")

    if income >= 60000 and utilization <= 60 and existing_loans <= 2:
        eligible_products.append("Auto Loan")

    if income >= 90000 and suggested_emi >= 20000 and utilization <= 55:
        eligible_products.append("Home Loan")

    if income >= 120000 and suggested_emi >= 30000 and utilization <= 50:
        eligible_products.append("Mortgage Loan")

    if not eligible_products:
        eligible_products.append("Needs Manual Review")

    if lead_quality == "High" and "Needs Manual Review" not in eligible_products:
        action = "Priority follow-up"
    elif lead_quality == "Medium":
        action = "Nurture and verify documents"
    else:
        action = "Low priority / manual review"

    return eligible_products, action


def underwriting_assistant_agent(row, lead_score, repayment_capacity, eligible_products):
    risk_points = 0

    if row["credit_utilization"] > 70:
        risk_points += 2
    elif row["credit_utilization"] > 50:
        risk_points += 1

    if row["existing_loans"] >= 3:
        risk_points += 2
    elif row["existing_loans"] == 2:
        risk_points += 1

    if repayment_capacity == "Weak":
        risk_points += 2
    elif repayment_capacity == "Moderate":
        risk_points += 1

    if lead_score < 60:
        risk_points += 2

    if risk_points <= 2:
        risk = "Low"
        recommendation = "Approve for eligible product after document verification"
    elif risk_points <= 4:
        risk = "Medium"
        recommendation = "Proceed with caution and additional income verification"
    else:
        risk = "High"
        recommendation = "Manual underwriting review recommended"

    return risk, recommendation


def analyze_prospects(csv_path="loan_dataset.csv"):
    df = pd.read_csv(csv_path)

    results = []

    for _, row in df.iterrows():
        lead_score, lead_quality = prospect_intelligence_agent(row)
        disposable_income, suggested_emi, repayment_capacity = repayment_capacity_agent(row)
        eligible_products, action = loan_recommendation_agent(row, suggested_emi, lead_quality)
        risk, underwriting_recommendation = underwriting_assistant_agent(
            row, lead_score, repayment_capacity, eligible_products
        )

        results.append({
            "customer_id": row["customer_id"],
            "customer_name": row["customer_name"],
            "requested_loan_type": row["requested_loan_type"],
            "monthly_income": row["monthly_income"],
            "lead_score": lead_score,
            "lead_quality": lead_quality,
            "disposable_income": disposable_income,
            "suggested_emi": suggested_emi,
            "repayment_capacity": repayment_capacity,
            "eligible_products": ", ".join(eligible_products),
            "next_best_action": action,
            "risk_category": risk,
            "underwriting_recommendation": underwriting_recommendation
        })

    return pd.DataFrame(results)
