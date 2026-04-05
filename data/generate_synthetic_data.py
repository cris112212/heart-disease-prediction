# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""
Generate Synthetic Heart Disease Dataset
=========================================
Produces a realistic synthetic dataset (~500 rows) for coronary heart disease
prediction. The variable distributions and inter-variable correlations are
calibrated to resemble clinical epidemiological data.

Variables
---------
x1 : Systolic blood pressure (mmHg)
x2 : Cholesterol measure
x3 : Family history of coronary disease (0 = no, 1 = yes)
x4 : Obesity measure (e.g. BMI-like index)
x5 : Patient age (years)
x6 : Gender (0 = female, 1 = male)
x7 : Serum potassium level (mEq/L)
HeartDisease : Response variable (0 = no, 1 = yes)

Usage
-----
    python data/generate_synthetic_data.py

Output is saved to data/heart_disease.csv (semicolon-delimited, decimal point).
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────
SEED = 42
N = 500
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = OUTPUT_DIR / "heart_disease.csv"

np.random.seed(SEED)


def generate_dataset(n: int = N) -> pd.DataFrame:
    """Generate *n* synthetic patient records with realistic correlations."""

    # ── Base demographics ──────────────────────────────────────────────────
    age = np.random.normal(loc=50, scale=12, size=n).clip(25, 85).round(0)
    gender = np.random.binomial(1, 0.52, size=n)  # ~52 % male
    family_history = np.random.binomial(1, 0.35, size=n)  # ~35 % positive

    # ── Continuous clinical measures (correlated with age) ─────────────────
    # Systolic blood pressure: rises with age, slightly higher in males
    sbp = (
        100
        + 0.8 * age
        + 5 * gender
        + np.random.normal(0, 12, size=n)
    ).round(1)

    # Cholesterol measure (arbitrary 1-10 scale): mild age effect
    cholesterol = (
        3.0
        + 0.04 * age
        + 0.3 * gender
        + np.random.normal(0, 1.2, size=n)
    ).clip(1.0, 12.0).round(2)

    # Obesity measure: weakly correlated with age
    obesity = (
        25.0
        + 0.05 * age
        + np.random.normal(0, 4.5, size=n)
    ).clip(15, 50).round(1)

    # Serum potassium: mostly independent, narrow physiological range
    potassium = np.random.normal(loc=4.2, scale=0.5, size=n).clip(2.5, 6.5).round(2)

    # ── Response variable via logistic model ───────────────────────────────
    # Coefficients chosen so that:
    #   - sbp, cholesterol, age, family_history are strong predictors
    #   - obesity has a weak / non-significant effect
    #   - gender has a weak / non-significant effect
    #   - potassium has virtually no effect
    # This mirrors the original analysis findings.
    log_odds = (
        -10.0
        + 0.015 * sbp
        + 0.10 * cholesterol
        + 0.80 * family_history
        + 0.002 * obesity
        + 0.05 * age
        + 0.05 * gender
        + 0.01 * potassium
    )
    prob = 1.0 / (1.0 + np.exp(-log_odds))
    heart_disease = np.random.binomial(1, prob)

    # ── Assemble DataFrame ─────────────────────────────────────────────────
    df = pd.DataFrame(
        {
            "x1": sbp,
            "x2": cholesterol,
            "x3": family_history.astype(int),
            "x4": obesity,
            "x5": age.astype(int),
            "x6": gender.astype(int),
            "x7": potassium,
            "HeartDisease": heart_disease.astype(int),
        }
    )

    # Inject a small number of NAs to make the cleaning step meaningful
    rng = np.random.default_rng(SEED)
    na_indices = rng.choice(n, size=8, replace=False)
    for i, col in zip(na_indices, rng.choice(df.columns.tolist(), size=8)):
        df.loc[i, col] = np.nan

    return df


def main() -> None:
    df = generate_dataset()

    # Save as semicolon-delimited CSV (matches the original file format)
    df.to_csv(OUTPUT_FILE, sep=";", index=False)

    # Quick summary
    print(f"Dataset saved to {OUTPUT_FILE}")
    print(f"  Rows: {len(df)}  |  Columns: {list(df.columns)}")
    print(f"  NAs injected: {df.isna().sum().sum()}")
    print(f"  HeartDisease prevalence: {df['HeartDisease'].mean():.1%}")


if __name__ == "__main__":
    main()
