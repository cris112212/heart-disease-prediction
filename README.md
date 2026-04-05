# Coronary Heart Disease Prediction

Logistic regression and Generalized Additive Model (GAM) analysis for predicting coronary heart disease from clinical and demographic variables. The project follows a rigorous statistical pipeline: exploratory analysis, hypothesis testing, model building, diagnostics, and evaluation.

## Variable Dictionary

| Variable | Description | Type |
|----------|-------------|------|
| `x1` | Systolic blood pressure (mmHg) | Continuous |
| `x2` | Cholesterol measure | Continuous |
| `x3` | Family history of coronary disease | Binary (0 = no, 1 = yes) |
| `x4` | Obesity measure | Continuous |
| `x5` | Patient age (years) | Continuous |
| `x6` | Gender | Binary (0 = female, 1 = male) |
| `x7` | Serum potassium level (mEq/L) | Continuous |
| `HeartDisease` | Coronary heart disease diagnosis | Binary (0 = no, 1 = yes) |

## Statistical Methodology

The analysis follows a structured pipeline from exploratory data analysis through to predictive modelling:

### 1. Exploratory Data Analysis
- Descriptive statistics for all continuous variables (mean, median, SD, confidence intervals)
- Frequency tables for categorical variables (family history, gender)
- Scatter plots of each predictor against the response

### 2. Hypothesis Testing
- **Normality testing** -- Lilliefors (Kolmogorov-Smirnov) test applied overall and within each disease group
- **Parametric comparison** -- Two-sample Z-test for difference in means between disease and non-disease groups
- **Non-parametric comparison** -- Wilcoxon-Mann-Whitney test as a robust alternative when normality is violated
- **Independence testing** -- Chi-square test for association between categorical predictors and heart disease

### 3. Logistic Regression
- **Univariate models** -- Each predictor fitted individually to identify marginally significant variables
- **Multivariate model** -- Significant predictors combined; nested model comparison via likelihood ratio test (ANOVA with chi-square)
- **Goodness-of-fit** -- Hosmer-Lemeshow test, pseudo R-squared measures (McFadden, Cox-Snell, Nagelkerke)
- **Evaluation** -- ROC curve, AUC, optimal probability cutpoint, confusion matrix on held-out test data

### 4. Generalized Additive Models (GAM)
- Smooth spline terms fitted for each continuous predictor to detect non-linear relationships
- Visual inspection of partial effect plots to identify clinical risk thresholds

## Key Findings

- **Significant predictors**: Systolic blood pressure (`x1`), cholesterol (`x2`), patient age (`x5`), and family history (`x3`) are statistically significant predictors of coronary heart disease.
- **Non-significant predictors**: Obesity measure (`x4`), gender (`x6`), and serum potassium (`x7`) do not reach significance in the univariate logistic models.
- **Odds ratios**: Each unit increase in systolic BP raises odds of CHD by approximately 1--2%; each unit increase in cholesterol raises odds by roughly 10%; each additional year of age increases odds by about 5%; family history approximately doubles the odds.
- **Model performance**: The full logistic model (x1 + x2 + x3 + x5) achieves an AUC of approximately 0.75--0.80 on training data.
- **GAM insights**: Non-linear risk thresholds identified at approximately 170 mmHg for systolic BP, a cholesterol score of 6, and age 44 years.

## How to Run

### 1. Generate the synthetic dataset

The original CSV is not included. A Python script generates a realistic synthetic dataset with calibrated correlations:

```bash
pip install numpy pandas
python data/generate_synthetic_data.py
```

This creates `data/heart_disease.csv` (~500 rows).

### 2. Install R packages

```r
source("requirements.R")
```

### 3. Run the analysis

```r
source("analysis.R")
```

The script produces console output (test results, model summaries, confusion matrix) and diagnostic plots.

## Project Structure

```
heart-disease-prediction/
├── README.md
├── .gitignore
├── requirements.R              # Package installation script
├── analysis.R                  # Full statistical analysis pipeline
└── data/
    └── generate_synthetic_data.py  # Synthetic data generator
```

## Tech Stack

- **Language**: R 4.x
- **Core packages**: `fBasics`, `car`, `BSDA`, `nortest`, `gmodels`, `ResourceSelection`, `pROC`, `caret`, `mgcv`
- **Data generation**: Python 3.x with NumPy and Pandas