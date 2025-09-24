# 03_churn_model_regression_tree.R
# Author: Sowmya S.
# Purpose: quick churn modelling baseline (logistic vs tree) with simple, readable code.
# Notes:
# - Uses synthetic data only.
# - I care more about a clean baseline + evaluation than squeezing max AUC here.
# - TODO: add calibration plot + threshold tuning grid if needed.

suppressPackageStartupMessages({
  library(dplyr)
  library(tibble)
  library(ggplot2)
  library(caret)
  library(rpart)
  library(pROC)
})

set.seed(123)          # keep results reproducible
options(dplyr.summarise.inform = FALSE)

# -----------------------------
# 1) data generation (synthetic)
# -----------------------------
make_synth_churn <- function(n = 5000) {
  dat <- tibble(
    CustomerID   = seq_len(n),
    Age          = round(rnorm(n, mean = 35, sd = 8)),
    TenureMonths = round(runif(n, 1, 60)),
    SpendLast3M  = round(rlnorm(n, log(4000), 0.6)),           # skewed like real spend
    Satisfaction = sample(1:5, n, TRUE, c(0.1, 0.15, 0.25, 0.30, 0.20)),
    IsPromoUser  = rbinom(n, 1, 0.35)
  )

  # outcome: logit combines a few intuitive effects
  logit <- -2.0 +
    (-0.02 * dat$TenureMonths) +
    (-0.00015 * dat$SpendLast3M) +
    (-0.30 * dat$Satisfaction) +
    (0.40 * (1 - dat$IsPromoUser))

  p <- 1 / (1 + exp(-logit))
  dat$Churn <- rbinom(n, 1, p)

  dat
}

dat <- make_synth_churn()

# quick sanity (I always peek)
stopifnot(nrow(dat) > 0, all(c("Churn","TenureMonths","SpendLast3M") %in% names(dat)))

# -----------------------------
# 2) train / test split
# -----------------------------
idx  <- caret::createDataPartition(dat$Churn, p = 0.75, list = FALSE)
train <- dat[idx, ]
test  <- dat[-idx, ]

# helper so confusionMatrix doesn't nag about factor levels
as_bin_factor <- function(x) factor(x, levels = c(0, 1))

# -----------------------------
# 3) models
# -----------------------------
# 3a) logistic regression (baseline, interpretable)
glm_fit <- glm(
  Churn ~ Age + TenureMonths + SpendLast3M + Satisfaction + IsPromoUser,
  data = train, family = binomial()
)

glm_prob <- predict(glm_fit, newdata = test, type = "response")
glm_pred <- ifelse(glm_prob > 0.5, 1, 0)

glm_roc  <- pROC::roc(test$Churn, glm_prob, quiet = TRUE)
glm_auc  <- as.numeric(pROC::auc(glm_roc))

# 3b) decision tree (simple non-linear splits)
tree_fit <- rpart(
  Churn ~ Age + TenureMonths + SpendLast3M + Satisfaction + IsPromoUser,
  data = train, method = "class",
  control = rpart.control(cp = 0.01, minsplit = 20)
)

tree_prob <- predict(tree_fit, newdata = test, type = "prob")[, 2]
tree_pred <- ifelse(tree_prob > 0.5, 1, 0)

tree_roc <- pROC::roc(test$Churn, tree_prob, quiet = TRUE)
tree_auc <- as.numeric(pROC::auc(tree_roc))

# -----------------------------
# 4) evaluation
# -----------------------------
cat("=== Logistic Regression ===\n")
cat(sprintf("AUC: %.3f\n", glm_auc))
print(caret::confusionMatrix(as_bin_factor(glm_pred), as_bin_factor(test$Churn)))

cat("\n=== Decision Tree ===\n")
cat(sprintf("AUC: %.3f\n", tree_auc))
print(caret::confusionMatrix(as_bin_factor(tree_pred), as_bin_factor(test$Churn)))

# variable importance (rpart has it on the object)
cat("\nVariable Importance (Decision Tree):\n")
print(sort(tree_fit$variable.importance, decreasing = TRUE))

# quick ROC overlay (useful when reading the repo)
plot(glm_roc, col = "#1f77b4", main = "ROC: Logistic vs Tree")
plot(tree_roc, col = "#ff7f0e", add = TRUE)
legend("bottomright",
       legend = c(sprintf("GLM (AUC=%.3f)", glm_auc), sprintf("Tree (AUC=%.3f)", tree_auc)),
       lty = 1, col = c("#1f77b4", "#ff7f0e"), bty = "n")

# -----------------------------
# 5) small model summary (human readable)
# -----------------------------
cat("\n=== Coefficient Summary (GLM) ===\n")
print(coef(summary(glm_fit))[, c("Estimate", "Std. Error", "Pr(>|z|)")])

# TODOs I would normally leave for myself:
# - try caret::train() with CV and a small grid for tree cp / logistic class weights
# - tune threshold by maximizing F1 or Youden's J instead of fixed 0.5
# - add calibration curve (reliability plot)
# - push this into an RMarkdown for nicer reporting if stakeholders want visuals
