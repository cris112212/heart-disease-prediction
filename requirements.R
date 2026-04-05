# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
# =============================================================================
# Required R Packages -- Heart Disease Prediction
# =============================================================================
# Run this script once to install all necessary packages.
#
# Usage:
#   source("requirements.R")
# =============================================================================

packages <- c(
  "fBasics",              # Descriptive statistics (basicStats)
  "car",                  # Scatter plots, residual plots, VIF
  "PerformanceAnalytics", # Correlation charts
  "Hmisc",                # Miscellaneous data analysis helpers
  "BSDA",                 # Z-test for two-sample means
  "nortest",              # Lilliefors (Kolmogorov-Smirnov) normality test
  "gmodels",              # CrossTable with chi-square test
  "ResourceSelection",    # Hosmer-Lemeshow goodness-of-fit test
  "pROC",                 # ROC curves and AUC computation
  "caret",                # Confusion matrix and classification metrics
  "mgcv"                  # Generalized Additive Models (GAM)
)

# Install any packages that are not already available
installed <- rownames(installed.packages())
to_install <- setdiff(packages, installed)

if (length(to_install) > 0) {
  cat("Installing packages:", paste(to_install, collapse = ", "), "\n")
  install.packages(to_install, repos = "https://cloud.r-project.org")
} else {
  cat("All required packages are already installed.\n")
}

# Verify
cat("\nPackage status:\n")
for (pkg in packages) {
  status <- ifelse(pkg %in% rownames(installed.packages()), "OK", "MISSING")
  cat(sprintf("  %-25s %s\n", pkg, status))
}