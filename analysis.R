# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
# =============================================================================
# Coronary Heart Disease Prediction -- Logistic Regression & GAM Analysis
# =============================================================================
#
# Variables
# ---------
# x1 : Systolic blood pressure (mmHg)
# x2 : Cholesterol measure
# x3 : Family history of coronary disease (binary: 0/1)
# x4 : Obesity measure
# x5 : Patient age (years)
# x6 : Gender (0 = female, 1 = male)
# x7 : Serum potassium level (mEq/L)
# HeartDisease : Response variable (binary: 0 = no, 1 = yes)
#
# Pipeline
# --------
# 0. Data preparation
# 1. Descriptive statistics
# 2. Normality tests (Lilliefors)
# 3. Group comparisons (Z-test, Wilcoxon-Mann-Whitney)
# 4. Chi-square independence tests (categorical predictors)
# 5. Univariate logistic regression
# 6. Train/test split
# 7. Multivariate logistic regression & model selection (ANOVA)
# 8. Pseudo R-squared & Hosmer-Lemeshow test
# 9. Odds ratio interpretation
# 10. Residual diagnostics
# 11. ROC / AUC analysis & optimal cutpoint
# 12. Confusion matrix on test set
# 13. Generalized Additive Models (GAM)
# =============================================================================

# ── Load required packages ───────────────────────────────────────────────────
source("requirements.R")

library(fBasics)
library(car)
library(PerformanceAnalytics)
library(Hmisc)
library(BSDA)
library(nortest)
library(gmodels)
library(ResourceSelection)
library(pROC)
library(caret)
library(mgcv)

# =============================================================================
# 0. DATA PREPARATION
# =============================================================================

df <- read.csv(file = "data/heart_disease.csv", dec = ".", sep = ";")

cat("── Raw data ──\n")
head(df)
summary(df)

# Remove rows with missing values
df <- na.omit(df)
cat("\nRows after NA removal:", nrow(df), "\n")

# Encode categorical variables as factors with informative labels
df$x3 <- factor(df$x3,
                levels = c(0, 1),
                labels = c("no history", "has history"))

df$x6 <- factor(df$x6,
                levels = c(0, 1),
                labels = c("female", "male"))

# Verify column types
cat("\nColumn classes:\n")
print(sapply(df[1, ], class))

# =============================================================================
# 1. DESCRIPTIVE STATISTICS
# =============================================================================

cat("\n── Descriptive statistics (continuous variables) ──\n")

cat("\nx1: Systolic blood pressure\n")
print(round(basicStats(df$x1, ci = 0.95), 3))

cat("\nx2: Cholesterol measure\n")
print(round(basicStats(df$x2, ci = 0.95), 3))

cat("\nx4: Obesity measure\n")
print(round(basicStats(df$x4, ci = 0.95), 3))

cat("\nx5: Patient age\n")
print(round(basicStats(df$x5, ci = 0.95), 3))

cat("\nx7: Serum potassium level\n")
print(round(basicStats(df$x7, ci = 0.95), 3))

cat("\n── Categorical variable summaries ──\n")
cat("\nx3: Family history of coronary disease\n")
print(summary(df$x3))

cat("\nx6: Gender\n")
print(summary(df$x6))

# Mean, median, and SD of systolic BP by disease status
cat("\n── Systolic BP by HeartDisease group ──\n")
print(aggregate(x1 ~ HeartDisease, data = df, FUN = mean))
print(aggregate(x1 ~ HeartDisease, data = df, FUN = median))
print(aggregate(x1 ~ HeartDisease, data = df, FUN = sd))

# Scatter plots of response vs. each continuous predictor
scatterplot(HeartDisease ~ x1, data = df,
            xlab = "Systolic blood pressure", ylab = "Heart disease")
scatterplot(HeartDisease ~ x2, data = df,
            xlab = "Cholesterol measure", ylab = "Heart disease")
scatterplot(HeartDisease ~ x4, data = df,
            xlab = "Obesity measure", ylab = "Heart disease")
scatterplot(HeartDisease ~ x5, data = df,
            xlab = "Patient age (years)", ylab = "Heart disease")
scatterplot(HeartDisease ~ x7, data = df,
            xlab = "Serum potassium level", ylab = "Heart disease")

# =============================================================================
# 2. NORMALITY TESTS (Lilliefors / Kolmogorov-Smirnov)
# =============================================================================

# Split data by disease outcome
event     <- df[df$HeartDisease == 1, ]
non_event <- df[df$HeartDisease == 0, ]

# Helper: run Lilliefors test overall and by group, then Z-test & Wilcoxon
run_group_tests <- function(var_name, var_overall, var_event, var_non_event,
                            overall_df, disease_col) {
  cat("\n──────────────────────────────────────────\n")
  cat("Variable:", var_name, "\n")
  cat("──────────────────────────────────────────\n")

  # Overall normality
  cat("\nLilliefors test (overall):\n")
  print(lillie.test(var_overall))

  # Normality by group
  cat("Lilliefors test (disease = 1):\n")
  print(lillie.test(var_event))
  cat("Lilliefors test (disease = 0):\n")
  print(lillie.test(var_non_event))

  # Parametric Z-test for difference in means
  # (valid when both groups are large enough)
  s_event     <- sd(var_event)
  s_non_event <- sd(var_non_event)
  cat("Z-test for difference in means:\n")
  print(z.test(var_event, var_non_event,
               alternative = "two.sided", mu = 0,
               sigma.x = s_event, sigma.y = s_non_event,
               conf.level = 0.95))

  # Non-parametric alternative: Wilcoxon-Mann-Whitney
  cat("Wilcoxon-Mann-Whitney test:\n")
  formula_obj <- as.formula(paste(var_name, "~ HeartDisease"))
  print(wilcox.test(formula_obj, data = overall_df))
}

# Run tests for each continuous predictor
run_group_tests("x1", df$x1, event$x1, non_event$x1, df, "HeartDisease")
run_group_tests("x2", df$x2, event$x2, non_event$x2, df, "HeartDisease")
run_group_tests("x4", df$x4, event$x4, non_event$x4, df, "HeartDisease")
run_group_tests("x5", df$x5, event$x5, non_event$x5, df, "HeartDisease")
run_group_tests("x7", df$x7, event$x7, non_event$x7, df, "HeartDisease")

# =============================================================================
# 3. CHI-SQUARE INDEPENDENCE TESTS (categorical predictors)
# =============================================================================

cat("\n── Chi-square test: Family history (x3) vs HeartDisease ──\n")
CrossTable(df$x3, df$HeartDisease,
           fisher = FALSE, chisq = TRUE, expected = FALSE,
           prop.c = FALSE, prop.t = FALSE, prop.chisq = FALSE,
           sresid = FALSE, format = "SPSS")

cat("\n── Chi-square test: Gender (x6) vs HeartDisease ──\n")
CrossTable(df$x6, df$HeartDisease,
           fisher = FALSE, chisq = TRUE, expected = FALSE,
           prop.c = FALSE, prop.t = FALSE, prop.chisq = FALSE,
           sresid = FALSE, format = "SPSS")

# =============================================================================
# 4. UNIVARIATE LOGISTIC REGRESSION
# =============================================================================

cat("\n── Univariate logistic regression ──\n")

vars <- c("x1", "x2", "x3", "x4", "x5", "x6", "x7")

for (v in vars) {
  cat("\n--- Predictor:", v, "---\n")
  model <- glm(as.formula(paste("HeartDisease ~", v)),
               family = binomial, data = df)
  print(summary(model))
}

# Expected findings:
#   x1 (systolic BP)      -- significant
#   x2 (cholesterol)      -- significant
#   x3 (family history)   -- significant
#   x4 (obesity)          -- not significant
#   x5 (age)              -- significant
#   x6 (gender)           -- not significant
#   x7 (potassium)        -- not significant

# =============================================================================
# 5. TRAIN / TEST SPLIT (80/20)
# =============================================================================

set.seed(1)
sample_idx <- sample(c(TRUE, FALSE), nrow(df),
                     replace = TRUE, prob = c(0.8, 0.2))
train <- df[sample_idx, ]
test  <- df[!sample_idx, ]

cat("\nTraining set size:", nrow(train), "\n")
cat("Test set size:    ", nrow(test), "\n")

# =============================================================================
# 6. MULTIVARIATE LOGISTIC REGRESSION & MODEL SELECTION
# =============================================================================

# Check correlations among continuous predictors (Spearman)
quant_cols <- train[, c("x1", "x2", "x4", "x5", "x7")]
cat("\n── Spearman correlation matrix (continuous predictors) ──\n")
print(round(cor(quant_cols, method = "spearman"), 3))

# Full model with the individually significant predictors
model_full <- glm(HeartDisease ~ x1 + x2 + x3 + x5,
                  family = binomial, data = train)
cat("\n── Full model (x1 + x2 + x3 + x5) ──\n")
print(summary(model_full))

# Reduced model (dropping x2)
model_reduced <- glm(HeartDisease ~ x1 + x3 + x5,
                     family = binomial, data = train)
cat("\n── Reduced model (x1 + x3 + x5) ──\n")
print(summary(model_reduced))

# Likelihood ratio test (ANOVA) to compare nested models
# H0: the reduced model is sufficient
cat("\n── ANOVA: Reduced vs. Full model ──\n")
print(anova(model_reduced, model_full, test = "Chisq"))
# If p < 0.05, we reject H0 and keep the full model

# =============================================================================
# 7. PSEUDO R-SQUARED & HOSMER-LEMESHOW TEST
# =============================================================================

logistic_pseudo_r2 <- function(model) {
  dev      <- model$deviance
  null_dev <- model$null.deviance
  n        <- length(model$fitted.values)

  mcfadden   <- 1 - dev / null_dev
  cox_snell  <- 1 - exp(-(null_dev - dev) / n)
  nagelkerke <- cox_snell / (1 - exp(-null_dev / n))

  cat("Pseudo R-squared for logistic regression\n")
  cat("  McFadden R2:   ", round(mcfadden, 3), "\n")
  cat("  Cox & Snell R2:", round(cox_snell, 3), "\n")
  cat("  Nagelkerke R2: ", round(nagelkerke, 3), "\n")
}

cat("\n── Pseudo R2: Full model ──\n")
logistic_pseudo_r2(model_full)
cat("\nHosmer-Lemeshow test (full model):\n")
print(hoslem.test(model_full$y, fitted(model_full), g = 10))

cat("\n── Pseudo R2: Reduced model ──\n")
logistic_pseudo_r2(model_reduced)
cat("\nHosmer-Lemeshow test (reduced model):\n")
print(hoslem.test(model_reduced$y, fitted(model_reduced), g = 10))

# =============================================================================
# 8. ODDS RATIO INTERPRETATION
# =============================================================================

cat("\n── Odds ratios (full model) ──\n")
print(exp(cbind(OR = coef(model_full), confint(model_full, level = 0.95))))

# Interpretation:
#   x1 - each unit increase in systolic BP raises odds of CHD by ~1-2 %
#   x2 - each unit increase in cholesterol raises odds by ~10 %
#   x3 - family history roughly doubles the odds of CHD
#   x5 - each additional year of age raises odds by ~5 %

# Contingency table for family history
cat("\n── Contingency: Family history vs HeartDisease (training set) ──\n")
print(table(train$HeartDisease, train$x3))
CrossTable(train$x3, train$HeartDisease,
           fisher = FALSE, chisq = TRUE, expected = FALSE,
           prop.c = FALSE, prop.t = FALSE, prop.chisq = FALSE,
           sresid = FALSE, format = "SPSS")

# =============================================================================
# 9. RESIDUAL DIAGNOSTICS
# =============================================================================

cat("\n── Residual diagnostics (full model) ──\n")

# Compute various residual / influence measures
fitted_vals  <- fitted(model_full)
std_resid    <- rstandard(model_full)
stu_resid    <- rstudent(model_full)
dfbeta_vals  <- dfbeta(model_full)
dffits_vals  <- dffits(model_full)
hat_vals     <- hatvalues(model_full)

# Residual plots
residualPlots(model_full)
plot(hat_vals, main = "Hat Values (Leverage)", ylab = "Hat value", xlab = "Index")

# =============================================================================
# 10. ROC / AUC ANALYSIS & OPTIMAL CUTPOINT
# =============================================================================

cat("\n── ROC / AUC analysis ──\n")

roc_analysis <- function(observed, predicted) {
  roc_obj <- roc(observed, predicted, quiet = TRUE)

  # Full coordinate table
  cutpoints  <- as.numeric(roc_obj$thresholds)
  coord      <- coords(roc_obj, x = cutpoints, transpose = TRUE,
                       input = "threshold", ret = c("sen", "spec"))
  sen <- as.numeric(coord[1, ])
  spe <- as.numeric(coord[2, ])
  coord_table <- data.frame(cutpoint = cutpoints, sensitivity = sen,
                            specificity = spe)

  # Best cutpoint (closest to top-left corner)
  best <- coords(roc_obj, x = "best", transpose = TRUE,
                 best.method = "closest.topleft",
                 ret = c("threshold", "sensitivity", "specificity"))

  list(
    AUC        = auc(roc_obj),
    cutpoint   = best["threshold"],
    sensitivity = best["sensitivity"],
    specificity = best["specificity"],
    coord_table = coord_table,
    roc_obj     = roc_obj
  )
}

rc <- roc_analysis(train$HeartDisease, model_full$fitted.values)

cat("AUC:", round(as.numeric(rc$AUC), 4), "\n")
cat("Optimal cutpoint:", round(rc$cutpoint, 4), "\n")
cat("Sensitivity:     ", round(rc$sensitivity, 4), "\n")
cat("Specificity:     ", round(rc$specificity, 4), "\n")

# Plot ROC curve
plot(rc$roc_obj, main = "ROC Curve -- Full Logistic Model",
     print.auc = TRUE, legacy.axes = TRUE)

# =============================================================================
# 11. CONFUSION MATRIX ON TEST SET
# =============================================================================

cat("\n── Predictions on test set ──\n")

# Predict probabilities on the test set
pred_probs <- predict(model_full, newdata = test, type = "response")

# Classify using the optimal cutpoint from the ROC analysis
pred_class <- ifelse(pred_probs > rc$cutpoint, 1, 0)

# Confusion matrix
conf_mat <- confusionMatrix(
  data      = factor(pred_class, levels = c(0, 1)),
  reference = factor(test$HeartDisease, levels = c(0, 1))
)
print(conf_mat)

# =============================================================================
# 12. GENERALIZED ADDITIVE MODELS (GAM)
# =============================================================================

cat("\n── GAM analysis (non-linear effects) ──\n")

# Fit univariate GAMs with smooth terms for each continuous predictor
gam_x1 <- gam(HeartDisease ~ s(x1), family = binomial, data = train)
gam_x2 <- gam(HeartDisease ~ s(x2), family = binomial, data = train)
gam_x4 <- gam(HeartDisease ~ s(x4), family = binomial, data = train)
gam_x5 <- gam(HeartDisease ~ s(x5), family = binomial, data = train)
gam_x7 <- gam(HeartDisease ~ s(x7), family = binomial, data = train)

cat("\nGAM: Systolic blood pressure (x1)\n")
print(summary(gam_x1))

cat("\nGAM: Cholesterol (x2)\n")
print(summary(gam_x2))

cat("\nGAM: Obesity (x4)\n")
print(summary(gam_x4))

cat("\nGAM: Age (x5)\n")
print(summary(gam_x5))

cat("\nGAM: Serum potassium (x7)\n")
print(summary(gam_x7))

# Visualize smooth terms
par(mfrow = c(2, 3))

plot(gam_x1, main = "GAM: Systolic BP")
abline(h = 0, lty = 2)

plot(gam_x2, main = "GAM: Cholesterol")
abline(h = 0, lty = 2)

plot(gam_x4, main = "GAM: Obesity")
abline(h = 0, lty = 2)

plot(gam_x5, main = "GAM: Age")
abline(h = 0, lty = 2)

plot(gam_x7, main = "GAM: Potassium")
abline(h = 0, lty = 2)

par(mfrow = c(1, 1))

# Interpretation:
#   - x1 (systolic BP): non-linear risk increase above ~170 mmHg
#   - x2 (cholesterol): risk inflection around score ~6
#   - x4 (obesity): approximately linear -- dichotomisation not needed
#   - x5 (age): risk increases markedly after ~44 years
#   - x7 (potassium): not statistically significant

cat("\n── Analysis complete ──\n")