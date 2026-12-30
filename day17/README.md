# Day 17 – Risk Scoring and Anomaly Detection

Implements a complete, explainable fraud-risk scoring and anomaly detection pipeline in `day17/risk.py` that reads the existing repository payment dataset (`day3/data/vendor_payments.csv`) **without modifying any Day 1–Day 16 files**.

## Dataset Findings (`day3/data/vendor_payments.csv`)

Before writing the pipeline, the existing repository was inspected:

- **Rows × Columns:** 3 rows × 7 columns (`vendor_id`, `vendor_name`, `invoice_number`, `invoice_date`, `payment_date`, `amount`, `status`).
- **Seeded fraud patterns in Day 3 CSV:**
  - `day3/data/vendor_payments.csv` contains **no** duplicate invoice numbers.
  - It does **not** include a `bank_account` column.
  - It does **not** include a ground-truth fraud label column (`is_fraud`, `fraud_type`, etc.).
  - All 3 payments are round amounts (`5000`, `7500`, `3000`).
- **Note on Precision@10:** When run on `day3/data/vendor_payments.csv`, `risk.py` prints `Precision@3: N/A (ground-truth fraud label column not present in this dataset)` rather than fabricating a metric. When run against an expanded CSV that includes `bank_account` and `is_fraud` (via `--input`), it activates bank-account-change detection and computes the exact `Precision@10`.

## Methodology

1. **Step 1 – Data Exploration (`explore_dataset`)**
   - Loads `day3/data/vendor_payments.csv` read-only.
   - Reports shape, columns, missing values, unique vendors, total amount, duplicate invoices, and whether optional `bank_account` / `is_fraud` / `fraud_type` columns exist.

2. **Step 2 – Rule-Based Detection (`apply_rule_based_detection`)**
   - **Duplicate payments:** Flags duplicate `invoice_number` (+55 pts) or repeated `(vendor, amount)` pairs (+45 pts).
   - **Bank account changes:** When a bank account column is present, sorts chronologically per vendor and flags payments where the bank account changed from the previous payment (+45 pts). Skips safely when the column is absent.
   - **Unusual round-number amounts:** Graduated scoring for exact multiples of 10,000 (+30 pts), 5,000 (+25 pts), 1,000 (+20 pts), and 500 (+10 pts).
   - Capped at `100.0`, with a human-readable reason for every payment.

3. **Step 3 – Isolation Forest (`run_isolation_forest`)**
   - Uses `sklearn.ensemble.IsolationForest` with fixed `random_state=42`.
   - Builds strictly numerical, **leak-free** features (`amount_num`, `amount_log`, `payment_delay_days`, `is_round_1000`, `vendor_amount_zscore`, `vendor_payment_count`, `duplicate_flag`, `bank_change_flag`).
   - Imputes missing values with column medians (falling back to `0.0` if an entire column is missing).
   - Normalizes inverted `decision_function` scores to `0–100` (higher = more anomalous).

4. **Step 4 – Score Combination (`combine_risk_scores`)**
   - Combines rule-based and Isolation Forest scores transparently:
     `final_risk_score = 0.60 * rule_score + 0.40 * iso_score`
   - Assigns risk levels: `Low` (<25), `Medium` (25–49.9), `High` (50–69.9), `Critical` (≥70).

5. **Step 5 – Top 10 & Precision@10 (`rank_and_evaluate`)**
   - Ranks payments deterministically by `final_risk_score`, `rule_score`, `iso_score`, `amount`, and row index.
   - Displays the top 10 (or all rows if fewer than 10 exist) with payment details, component scores, final risk score, and a one-line reason.
   - Computes `Precision@10` using ground-truth fraud labels **only at evaluation time** (never passed to rules or Isolation Forest).

## Files

- `risk.py` – complete risk scoring and anomaly detection pipeline.
- `test_risk.py` – pytest suite covering the real Day 3 dataset, all three fraud rules, missing values, duplicates, reproducibility, no-leakage guarantee, and `Precision@10`.
- `requirements.txt` – Python dependencies (`pandas`, `numpy`, `scikit-learn`, `pytest`).
- `scored_payments.csv` – generated output table when `risk.py` runs.

## Setup & Execution (PowerShell)

```powershell
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day17

# Install dependencies if needed (repo already has day8\.venv with scikit-learn)
pip install -r requirements.txt

# Run the pipeline on the existing Day 3 dataset
python risk.py

# Or run using the existing repo virtual environment
..\day8\.venv\Scripts\python.exe risk.py

# Run on a custom CSV with bank_account and is_fraud columns
python risk.py --input path\to\payments.csv --output scored_payments.csv

# Run tests
python -m pytest -v
```
