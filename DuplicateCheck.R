# 01_duplicate_check.R
# Author: Sowmya Suresh
# Quick utility to check duplicates in a dataset
# (demo with synthetic data, not client data)

suppressPackageStartupMessages(library(dplyr))

set.seed(101)   # reproducibility

# ----------------------
# 1. Create sample data
# ----------------------
df <- tibble(
  CustomerID = sample(1001:1100, 200, replace = TRUE),
  TransactionDate = sample(
    seq(as.Date("2024-01-01"), as.Date("2024-01-31"), by = "day"),
    200, replace = TRUE
  ),
  Amount = round(runif(200, 50, 500), 2)
)

# Inject a few duplicates (simulate dirty data)
df <- bind_rows(df, df[1:5, ])

# ----------------------
# 2. Function: check duplicates
# ----------------------
check_duplicates <- function(data, keys) {
  dupes <- data %>%
    group_by(across(all_of(keys))) %>%
    filter(n() > 1) %>%
    ungroup()
  
  message("Checked on keys: ", paste(keys, collapse = ", "))
  message("Duplicates found: ", nrow(dupes))
  
  return(dupes)
}

# ----------------------
# 3. Run the check
# ----------------------
dupes_found <- check_duplicates(df, c("CustomerID", "TransactionDate"))

# quick peek
if (nrow(dupes_found) > 0) {
  print(head(dupes_found, 10))
} else {
  message("No duplicates found.")
}

# TODO:
# - write output to CSV/log if running in production
# - extend function to allow tolerance (e.g. ignore if Amount differs)
