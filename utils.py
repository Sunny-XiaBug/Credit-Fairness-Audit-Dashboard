from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_GROUP_FIELDS = ["age_group", "region_tier", "income_segment", "gender"]


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def make_synthetic_credit_data(
    n_samples: int = 2500,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 66, n_samples)
    age_group = pd.cut(
        age,
        bins=[20, 29, 39, 49, 66],
        labels=["21-29", "30-39", "40-49", "50-65"],
        include_lowest=True,
    ).astype(str)
    gender = rng.choice(["Female", "Male"], size=n_samples, p=[0.49, 0.51])
    region_tier = rng.choice(
        ["Tier 1", "Tier 2", "Tier 3"],
        size=n_samples,
        p=[0.42, 0.36, 0.22],
    )
    geo_region = rng.choice(
        ["East", "Central", "South", "West"],
        size=n_samples,
        p=[0.30, 0.26, 0.22, 0.22],
    )
    employment_type = rng.choice(
        ["Salaried", "Self-Employed", "Contract"],
        size=n_samples,
        p=[0.62, 0.24, 0.14],
    )
    education_level = rng.choice(
        ["High School", "Bachelor", "Master+"],
        size=n_samples,
        p=[0.28, 0.51, 0.21],
    )

    base_income = rng.normal(118000, 38000, n_samples)
    employment_multiplier = np.select(
        [employment_type == "Salaried", employment_type == "Self-Employed"],
        [1.00, 1.13],
        default=0.84,
    )
    region_multiplier = np.select(
        [region_tier == "Tier 1", region_tier == "Tier 2"],
        [1.14, 1.00],
        default=0.82,
    )
    education_multiplier = np.select(
        [education_level == "Master+", education_level == "Bachelor"],
        [1.12, 1.00],
        default=0.86,
    )
    annual_income = np.clip(
        base_income * employment_multiplier * region_multiplier * education_multiplier,
        30000,
        420000,
    )
    income_segment = pd.cut(
        annual_income,
        bins=[0, 80000, 140000, 220000, 1_000_000],
        labels=["Low", "Middle", "Upper-Middle", "High"],
        include_lowest=True,
    ).astype(str)

    credit_history_years = np.clip(age - 20 + rng.normal(0, 3.8, n_samples), 1, 40)
    employment_years = np.clip(age - 22 + rng.normal(0, 4.5, n_samples), 0, 35)
    debt_to_income = np.clip(
        rng.beta(2.0, 4.4, n_samples)
        + np.where(annual_income < 90000, 0.12, 0.0)
        + np.where(region_tier == "Tier 3", 0.04, 0.0),
        0.05,
        0.95,
    )
    utilization = np.clip(rng.beta(2.5, 3.5, n_samples) + debt_to_income * 0.18, 0.03, 0.99)
    late_payments_12m = rng.poisson(0.8 + utilization * 1.6 + debt_to_income * 1.0, n_samples)
    inquiries_6m = rng.poisson(1.0 + debt_to_income * 1.3, n_samples)
    existing_loans = rng.poisson(1.2 + debt_to_income * 1.1, n_samples)
    savings_ratio = np.clip(
        rng.normal(0.22, 0.11, n_samples) + np.where(annual_income > 160000, 0.08, 0.0),
        0.01,
        0.95,
    )
    loan_amount = np.clip(annual_income * rng.uniform(0.12, 0.58, n_samples), 12000, 250000)

    group_effect = (
        np.where(age_group == "21-29", -0.24, 0.0)
        + np.where(region_tier == "Tier 3", -0.17, 0.0)
        + np.where(income_segment == "Low", -0.30, 0.0)
        + np.where(income_segment == "High", 0.12, 0.0)
        + np.where(gender == "Female", -0.06, 0.0)
    )

    latent_creditworthiness = (
        2.4
        + 0.000018 * annual_income
        + 0.06 * credit_history_years
        + 0.03 * employment_years
        + 1.20 * savings_ratio
        - 2.55 * debt_to_income
        - 1.90 * utilization
        - 0.30 * late_payments_12m
        - 0.14 * inquiries_6m
        - 0.08 * existing_loans
        - 0.0000035 * loan_amount
        + group_effect
        + rng.normal(0, 0.45, n_samples)
    )

    creditworthy_probability = sigmoid(latent_creditworthiness - 2.0)
    creditworthy = rng.binomial(1, creditworthy_probability)

    df = pd.DataFrame(
        {
            "application_id": [f"APP-{100000 + idx}" for idx in range(n_samples)],
            "age": age,
            "age_group": age_group,
            "gender": gender,
            "region_tier": region_tier,
            "geo_region": geo_region,
            "employment_type": employment_type,
            "education_level": education_level,
            "annual_income": annual_income.round(2),
            "income_segment": income_segment,
            "loan_amount": loan_amount.round(2),
            "debt_to_income": debt_to_income.round(4),
            "utilization": utilization.round(4),
            "credit_history_years": credit_history_years.round(1),
            "employment_years": employment_years.round(1),
            "late_payments_12m": late_payments_12m,
            "inquiries_6m": inquiries_6m,
            "existing_loans": existing_loans,
            "savings_ratio": savings_ratio.round(4),
            "creditworthy": creditworthy.astype(int),
        }
    )

    return df


def get_group_fields(df: pd.DataFrame, preferred_fields: Iterable[str] | None = None) -> list[str]:
    preferred_fields = list(preferred_fields or DEFAULT_GROUP_FIELDS)
    available = [field for field in preferred_fields if field in df.columns]
    if available:
        return available

    fallback = [
        column
        for column in df.columns
        if df[column].dtype == "object" and column not in {"application_id"}
    ]
    return fallback


def save_dataframe(df: pd.DataFrame, filename: str) -> Path:
    path = ensure_output_dir() / filename
    df.to_csv(path, index=False)
    return path


def save_json(payload: Any, filename: str) -> Path:
    path = ensure_output_dir() / filename
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return path


def save_text(content: str, filename: str) -> Path:
    path = ensure_output_dir() / filename
    path.write_text(content, encoding="utf-8")
    return path
