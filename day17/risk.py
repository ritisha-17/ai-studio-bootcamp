"""Day 17 - Risk Scoring and Anomaly Detection Pipeline.

Loads payment records (defaulting to the existing Day 3 dataset at
`day3/data/vendor_payments.csv` in read-only mode), explores the schema and
any seeded fraud patterns, applies explainable rule-based checks, runs a
leak-free scikit-learn IsolationForest model, combines both signals into a
transparent final risk score (0-100), prints the top 10 suspicious payments,
and computes Precision@10 when ground-truth fraud labels are available.

Usage:
    python risk.py
    python risk.py --input path/to/payments.csv --output scored_payments.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DAY17_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY17_DIR.parent
DEFAULT_INPUT_PATH = REPO_ROOT / "day3" / "data" / "vendor_payments.csv"
DEFAULT_OUTPUT_PATH = DAY17_DIR / "scored_payments.csv"

# Candidate column names supported for optional fraud/bank columns.
BANK_ACCOUNT_CANDIDATES = (
    "bank_account",
    "vendor_bank_account",
    "account_number",
    "bank_account_number",
)
LABEL_CANDIDATES = (
    "is_fraud",
    "fraud_label",
    "is_suspicious",
    "ground_truth_fraud",
    "label",
)
FRAUD_TYPE_CANDIDATES = (
    "fraud_type",
    "fraud_pattern",
    "anomaly_type",
    "seeded_pattern",
)

# Weights used to combine rule-based risk score and Isolation Forest score.
RULE_WEIGHT = 0.60
ISO_WEIGHT = 0.40
DEFAULT_RANDOM_STATE = 42
DEFAULT_CONTAMINATION = "auto"

# Numerical feature columns passed to Isolation Forest (never includes labels).
MODEL_FEATURE_COLUMNS = [
    "amount_num",
    "amount_log",
    "payment_delay_days",
    "is_round_1000",
    "vendor_amount_zscore",
    "vendor_payment_count",
    "duplicate_flag",
    "bank_change_flag",
]


@dataclass
class DatasetSummary:
    """Summary of the loaded payment dataset (Step 1 exploration)."""

    source_path: str
    row_count: int
    column_count: int
    columns: List[str]
    missing_values: Dict[str, int]
    unique_vendors: int
    total_amount: float
    duplicate_invoice_count: int
    bank_account_col: Optional[str]
    label_col: Optional[str]
    fraud_type_col: Optional[str]
    fraud_count: Optional[int]
    fraud_type_counts: Dict[str, int]
    seeded_patterns: List[str]


@dataclass
class PipelineResult:
    """Structured output returned by `run_pipeline`."""

    summary: DatasetSummary
    scored_df: pd.DataFrame
    top_n_df: pd.DataFrame
    precision_at_10: Optional[float]
    precision_k_used: int
    fraud_hits_in_top_k: Optional[int]


def _find_first_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    """Return the first matching column name (case-insensitive), or None."""
    lower_map = {col.lower().strip(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _normalize_text(series: pd.Series) -> pd.Series:
    """Normalize string values safely while preserving missing values as NA."""
    result = series.astype("string").str.strip().str.lower()
    return result.mask(result.eq(""), pd.NA)


def _coerce_binary_label(series: pd.Series) -> pd.Series:
    """Convert common ground-truth label values (0/1, True/False, yes/no) to Int64."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("Int64")

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == series.notna().sum():
        return (numeric > 0).astype("Int64").where(series.notna(), pd.NA)

    text = _normalize_text(series)
    mapping = {
        "1": 1,
        "true": 1,
        "yes": 1,
        "y": 1,
        "fraud": 1,
        "0": 0,
        "false": 0,
        "no": 0,
        "n": 0,
        "legit": 0,
        "normal": 0,
    }
    return text.map(mapping).astype("Int64")


def load_payments(csv_path: Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load the payment CSV read-only and standardize expected helper columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Payment dataset not found: {path}")

    df = pd.read_csv(path)
    df.columns = [str(col).strip() for col in df.columns]
    # Preserve the original CSV row position for deterministic tie-breaking/debugging.
    df["_row_id"] = np.arange(len(df), dtype=int)
    return df


def explore_dataset(df: pd.DataFrame, source_path: Path | str) -> DatasetSummary:
    """Step 1: Inspect dataset schema, missing values, and seeded fraud patterns."""
    visible_cols = [c for c in df.columns if not c.startswith("_")]
    missing = {col: int(df[col].isna().sum()) for col in visible_cols if df[col].isna().sum() > 0}

    bank_col = _find_first_column(visible_cols, BANK_ACCOUNT_CANDIDATES)
    label_col = _find_first_column(visible_cols, LABEL_CANDIDATES)
    fraud_type_col = _find_first_column(visible_cols, FRAUD_TYPE_CANDIDATES)

    # Vendor and amount stats (safe against missing columns or bad strings).
    if "vendor_name" in df.columns:
        unique_vendors = int(_normalize_text(df["vendor_name"]).dropna().nunique())
    elif "vendor_id" in df.columns:
        unique_vendors = int(df["vendor_id"].dropna().nunique())
    else:
        unique_vendors = 0

    amounts = pd.to_numeric(df["amount"], errors="coerce") if "amount" in df.columns else pd.Series(dtype=float)
    total_amount = float(amounts.fillna(0.0).sum())

    if "invoice_number" in df.columns:
        norm_inv = _normalize_text(df["invoice_number"])
        dup_inv_count = int(norm_inv.duplicated(keep=False).fillna(False).where(norm_inv.notna(), False).sum())
    else:
        dup_inv_count = 0

    fraud_count: Optional[int] = None
    fraud_type_counts: Dict[str, int] = {}
    seeded_patterns: List[str] = []

    if label_col is not None:
        labels = _coerce_binary_label(df[label_col])
        fraud_count = int((labels == 1).sum())
        seeded_patterns.append(f"Ground-truth column '{label_col}' found with {fraud_count} fraud row(s).")
    else:
        seeded_patterns.append("No ground-truth fraud label column found (e.g., is_fraud).")

    if fraud_type_col is not None:
        counts = df[fraud_type_col].dropna().astype(str).str.strip()
        counts = counts[counts.str.lower().ne("none") & counts.ne("")]
        fraud_type_counts = {str(k): int(v) for k, v in counts.value_counts().to_dict().items()}
        if fraud_type_counts:
            seeded_patterns.append(f"Fraud pattern column '{fraud_type_col}' values: {fraud_type_counts}.")

    if bank_col is None:
        seeded_patterns.append("No bank account column found; bank-account-change rule will be skipped safely.")

    if dup_inv_count > 0:
        seeded_patterns.append(f"Found {dup_inv_count} row(s) sharing duplicate invoice numbers.")
    else:
        seeded_patterns.append("No duplicate invoice numbers found in the dataset.")

    if len(amounts.dropna()) > 0:
        round_1000 = int(((amounts.dropna() > 0) & (np.isclose(amounts.dropna() % 1000, 0))).sum())
        seeded_patterns.append(f"Found {round_1000}/{len(amounts.dropna())} payment(s) with exact multiple-of-1,000 amounts.")

    return DatasetSummary(
        source_path=str(source_path),
        row_count=len(df),
        column_count=len(visible_cols),
        columns=visible_cols,
        missing_values=missing,
        unique_vendors=unique_vendors,
        total_amount=total_amount,
        duplicate_invoice_count=dup_inv_count,
        bank_account_col=bank_col,
        label_col=label_col,
        fraud_type_col=fraud_type_col,
        fraud_count=fraud_count,
        fraud_type_counts=fraud_type_counts,
        seeded_patterns=seeded_patterns,
    )


def apply_rule_based_detection(
    df: pd.DataFrame,
    bank_account_col: Optional[str] = None,
) -> pd.DataFrame:
    """Step 2: Apply explainable rule-based fraud checks.

    Rules implemented (never uses any ground-truth fraud label):
    1. Duplicate payments:
       - Duplicate `invoice_number` (+55 pts)
       - Duplicate `(vendor_name, amount)` on different/missing invoices (+45 pts)
         (or duplicate `(vendor_id, amount, payment_date)` when `vendor_name` is absent)
    2. Bank account changes:
       - When a bank account column is present, flags a payment whose bank account
         differs from the vendor's previous payment sorted by `payment_date` (+45 pts).
       - If no bank account column exists, marks the rule as not applicable cleanly.
    3. Unusual round-number amounts:
       - Multiple of 10,000 (+30 pts)
       - Else multiple of 5,000 (+25 pts)
       - Else multiple of 1,000 (+20 pts)
       - Else multiple of 500 and >= 500 (+10 pts)

    Rule score is capped at 100.0 so it stays on an intuitive 0-100 scale.
    """
    out = df.copy()
    n = len(out)

    # Coerce amounts and dates safely without mutating the original columns.
    out["amount_num"] = (
        pd.to_numeric(out["amount"], errors="coerce")
        if "amount" in out.columns
        else pd.Series(np.nan, index=out.index, dtype=float)
    )
    out["invoice_dt"] = (
        pd.to_datetime(out["invoice_date"], errors="coerce")
        if "invoice_date" in out.columns
        else pd.Series(pd.NaT, index=out.index)
    )
    out["payment_dt"] = (
        pd.to_datetime(out["payment_date"], errors="coerce")
        if "payment_date" in out.columns
        else pd.Series(pd.NaT, index=out.index)
    )

    if bank_account_col is None:
        bank_account_col = _find_first_column(out.columns, BANK_ACCOUNT_CANDIDATES)

    # Prepare normalized keys for vendor and invoice checks.
    vendor_key = (
        _normalize_text(out["vendor_name"])
        if "vendor_name" in out.columns
        else (
            _normalize_text(out["vendor_id"])
            if "vendor_id" in out.columns
            else pd.Series(pd.NA, index=out.index, dtype="string")
        )
    )
    inv_key = (
        _normalize_text(out["invoice_number"])
        if "invoice_number" in out.columns
        else pd.Series(pd.NA, index=out.index, dtype="string")
    )

    # --- Rule 1: Duplicate payments ---
    dup_invoice = pd.Series(False, index=out.index)
    if inv_key.notna().any():
        dup_invoice = inv_key.duplicated(keep=False) & inv_key.notna()

    # Also detect repeated (vendor, amount) payments (e.g., same amount billed twice).
    dup_vendor_amount = pd.Series(False, index=out.index)
    if vendor_key.notna().any() and out["amount_num"].notna().any():
        pair_df = pd.DataFrame({"vendor": vendor_key, "amount": out["amount_num"].round(2)})
        valid_pair = pair_df["vendor"].notna() & pair_df["amount"].notna()
        dup_vendor_amount = pair_df.duplicated(keep=False) & valid_pair

    # --- Rule 2: Bank account changes ---
    bank_changed = pd.Series(False, index=out.index)
    prev_bank_account = pd.Series(pd.NA, index=out.index, dtype="string")
    if bank_account_col is not None and bank_account_col in out.columns:
        bank_key = _normalize_text(out[bank_account_col])
        sort_frame = pd.DataFrame(
            {
                "vendor": vendor_key,
                "payment_dt": out["payment_dt"],
                "bank": bank_key,
                "_row_id": out["_row_id"],
            },
            index=out.index,
        )
        # Sort chronologically per vendor; missing dates go last, tie-break by _row_id.
        sort_frame = sort_frame.sort_values(
            by=["vendor", "payment_dt", "_row_id"],
            na_position="last",
            kind="mergesort",
        )
        last_seen_by_vendor: Dict[str, str] = {}
        for idx, row in sort_frame.iterrows():
            v = row["vendor"]
            b = row["bank"]
            if pd.isna(v) or pd.isna(b):
                continue
            v_str, b_str = str(v), str(b)
            if v_str in last_seen_by_vendor and last_seen_by_vendor[v_str] != b_str:
                bank_changed.loc[idx] = True
                prev_bank_account.loc[idx] = last_seen_by_vendor[v_str]
            last_seen_by_vendor[v_str] = b_str

    # --- Rule 3: Unusual round-number amounts & reason assembly ---
    rule_scores = np.zeros(n, dtype=float)
    reasons_list: List[List[str]] = []
    dup_flags = np.zeros(n, dtype=float)
    bank_flags = np.zeros(n, dtype=float)
    round_flags = np.zeros(n, dtype=float)

    for pos, idx in enumerate(out.index):
        score = 0.0
        reasons: List[str] = []

        if bool(dup_invoice.loc[idx]):
            score += 55.0
            dup_flags[pos] = 1.0
            inv_val = out.loc[idx, "invoice_number"] if "invoice_number" in out.columns else "unknown"
            reasons.append(f"Duplicate invoice number ({inv_val})")
        elif bool(dup_vendor_amount.loc[idx]):
            score += 45.0
            dup_flags[pos] = 1.0
            amt_val = out.loc[idx, "amount_num"]
            reasons.append(f"Duplicate vendor+amount payment ({amt_val:,.2f})")

        if bool(bank_changed.loc[idx]):
            score += 45.0
            bank_flags[pos] = 1.0
            curr_b = str(out.loc[idx, bank_account_col]).strip()
            prev_b = str(prev_bank_account.loc[idx]).strip()
            reasons.append(f"Bank account changed ({prev_b} -> {curr_b})")

        amt = out.loc[idx, "amount_num"]
        if pd.notna(amt) and amt > 0:
            if np.isclose(amt % 10000, 0):
                score += 30.0
                round_flags[pos] = 1.0
                reasons.append(f"Unusual round amount ({amt:,.0f}, multiple of 10,000)")
            elif np.isclose(amt % 5000, 0):
                score += 25.0
                round_flags[pos] = 1.0
                reasons.append(f"Round amount ({amt:,.0f}, multiple of 5,000)")
            elif np.isclose(amt % 1000, 0):
                score += 20.0
                round_flags[pos] = 1.0
                reasons.append(f"Round amount ({amt:,.0f}, multiple of 1,000)")
            elif amt >= 500 and np.isclose(amt % 500, 0):
                score += 10.0
                round_flags[pos] = 1.0
                reasons.append(f"Round amount ({amt:,.0f}, multiple of 500)")
        elif pd.isna(amt):
            reasons.append("Missing payment amount (imputed for model)")

        if not reasons:
            reasons.append("No rule flags triggered")

        rule_scores[pos] = min(100.0, score)
        reasons_list.append(reasons)

    out["duplicate_flag"] = dup_flags
    out["bank_change_flag"] = bank_flags
    out["round_amount_flag"] = round_flags
    out["rule_score"] = np.round(rule_scores, 2)
    out["rule_reasons"] = ["; ".join(r) for r in reasons_list]
    out["rule_flag_count"] = [
        0 if (len(r) == 1 and r[0].startswith(("No rule flags", "Missing payment"))) else len(r)
        for r in reasons_list
    ]
    return out


def build_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly numerical, leak-free features for Isolation Forest."""
    feat = pd.DataFrame(index=df.index)

    amount = pd.to_numeric(df["amount_num"], errors="coerce")
    feat["amount_num"] = amount
    feat["amount_log"] = np.log1p(np.maximum(amount, 0.0))

    # Days between invoice and payment (missing if either date is missing/invalid).
    feat["payment_delay_days"] = (df["payment_dt"] - df["invoice_dt"]).dt.days.astype(float)

    # Round-number indicator (multiple of 1,000).
    is_round = (amount > 0) & np.isclose(amount % 1000, 0)
    feat["is_round_1000"] = is_round.where(amount.notna(), np.nan).astype(float)

    # Vendor-level statistics using only payment attributes (no labels).
    if "vendor_name" in df.columns:
        vendor_grp = _normalize_text(df["vendor_name"]).fillna("__unknown__")
    elif "vendor_id" in df.columns:
        vendor_grp = df["vendor_id"].astype("string").fillna("__unknown__")
    else:
        vendor_grp = pd.Series("__all__", index=df.index)

    grp_mean = amount.groupby(vendor_grp).transform("mean")
    grp_std = amount.groupby(vendor_grp).transform("std").replace(0.0, np.nan)
    zscore = (amount - grp_mean) / grp_std
    feat["vendor_amount_zscore"] = zscore.fillna(0.0)
    feat["vendor_payment_count"] = vendor_grp.groupby(vendor_grp).transform("count").astype(float)

    feat["duplicate_flag"] = pd.to_numeric(df["duplicate_flag"], errors="coerce").fillna(0.0)
    feat["bank_change_flag"] = pd.to_numeric(df["bank_change_flag"], errors="coerce").fillna(0.0)

    # Handle missing values safely using column median, falling back to 0.0 if all-NaN.
    for col in MODEL_FEATURE_COLUMNS:
        series = pd.to_numeric(feat[col], errors="coerce")
        median = series.median()
        fill_value = 0.0 if pd.isna(median) else float(median)
        feat[col] = series.fillna(fill_value)

    return feat[MODEL_FEATURE_COLUMNS]


def run_isolation_forest(
    df: pd.DataFrame,
    random_state: int = DEFAULT_RANDOM_STATE,
    contamination: str | float = DEFAULT_CONTAMINATION,
) -> pd.DataFrame:
    """Step 3: Fit IsolationForest and generate normalized 0-100 anomaly scores."""
    out = df.copy()
    if len(out) == 0:
        out["iso_raw_score"] = pd.Series(dtype=float)
        out["iso_anomaly_flag"] = pd.Series(dtype=int)
        out["iso_score"] = pd.Series(dtype=float)
        return out

    features = build_model_features(out)

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(features)

    # decision_function returns higher values for normal points and lower for anomalies.
    raw_decision = model.decision_function(features)
    preds = model.predict(features)  # -1 = anomaly, 1 = normal

    # Invert so higher raw anomaly score means MORE suspicious.
    inverted = -raw_decision
    min_val = float(np.min(inverted))
    max_val = float(np.max(inverted))

    if np.isclose(max_val, min_val):
        # All points scored identically (common on tiny datasets with uniform features).
        normalized = np.zeros(len(out), dtype=float)
    else:
        normalized = 100.0 * (inverted - min_val) / (max_val - min_val)

    out["iso_raw_score"] = np.round(raw_decision, 6)
    out["iso_anomaly_flag"] = (preds == -1).astype(int)
    out["iso_score"] = np.round(normalized, 2)
    return out


def combine_risk_scores(
    df: pd.DataFrame,
    rule_weight: float = RULE_WEIGHT,
    iso_weight: float = ISO_WEIGHT,
) -> pd.DataFrame:
    """Step 4: Combine rule-based and Isolation Forest scores into final risk score."""
    out = df.copy()
    total_w = rule_weight + iso_weight
    if total_w <= 0:
        raise ValueError("Sum of rule_weight and iso_weight must be positive.")

    rw = rule_weight / total_w
    iw = iso_weight / total_w

    final_score = rw * out["rule_score"].astype(float) + iw * out["iso_score"].astype(float)
    out["final_risk_score"] = np.round(np.clip(final_score, 0.0, 100.0), 2)

    def _risk_level(score: float) -> str:
        if score >= 70.0:
            return "Critical"
        if score >= 50.0:
            return "High"
        if score >= 25.0:
            return "Medium"
        return "Low"

    out["risk_level"] = out["final_risk_score"].apply(_risk_level)

    # Build a concise, explainable one-line reason combining both signals.
    one_liners: List[str] = []
    for _, row in out.iterrows():
        base_reason = str(row["rule_reasons"])
        if int(row["iso_anomaly_flag"]) == 1:
            iso_note = f"Isolation Forest anomaly (score {row['iso_score']:.1f})"
        elif float(row["iso_score"]) >= 60.0:
            iso_note = f"High Isolation Forest score ({row['iso_score']:.1f})"
        else:
            iso_note = ""

        if base_reason == "No rule flags triggered" and iso_note:
            one_liners.append(iso_note)
        elif iso_note:
            one_liners.append(f"{base_reason}; {iso_note}")
        else:
            one_liners.append(base_reason)

    out["reason"] = one_liners
    return out


def rank_and_evaluate(
    scored_df: pd.DataFrame,
    label_col: Optional[str] = None,
    top_k: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[float], int, Optional[int]]:
    """Step 5: Rank payments by final risk score and compute Precision@10."""
    sort_cols = ["final_risk_score", "rule_score", "iso_score", "amount_num", "_row_id"]
    ascending = [False, False, False, False, True]
    ranked = scored_df.sort_values(by=sort_cols, ascending=ascending, na_position="last").reset_index(drop=True)
    ranked["risk_rank"] = np.arange(1, len(ranked) + 1, dtype=int)

    k_actual = min(top_k, len(ranked))
    top_df = ranked.head(k_actual).copy()

    if label_col is None or label_col not in ranked.columns or k_actual == 0:
        return ranked, top_df, None, k_actual, None

    labels = _coerce_binary_label(top_df[label_col])
    if labels.isna().all():
        return ranked, top_df, None, k_actual, None

    fraud_hits = int((labels == 1).sum())
    # Standard Precision@K divides by K (here top_k=10, or dataset size if fewer than 10 rows).
    precision = fraud_hits / float(k_actual)
    return ranked, top_df, precision, k_actual, fraud_hits


def run_pipeline(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Optional[Path] = DEFAULT_OUTPUT_PATH,
    random_state: int = DEFAULT_RANDOM_STATE,
    rule_weight: float = RULE_WEIGHT,
    iso_weight: float = ISO_WEIGHT,
) -> PipelineResult:
    """Execute the full Day 17 risk scoring and anomaly detection pipeline."""
    raw_df = load_payments(input_path)
    summary = explore_dataset(raw_df, input_path)

    # Strictly keep labels out of rule scoring and Isolation Forest training.
    scored = apply_rule_based_detection(raw_df, bank_account_col=summary.bank_account_col)
    scored = run_isolation_forest(scored, random_state=random_state)
    scored = combine_risk_scores(scored, rule_weight=rule_weight, iso_weight=iso_weight)
    ranked, top_df, precision, k_used, fraud_hits = rank_and_evaluate(
        scored,
        label_col=summary.label_col,
        top_k=10,
    )

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_cols = [
            c
            for c in [
                "risk_rank",
                "vendor_id",
                "vendor_name",
                "invoice_number",
                "invoice_date",
                "payment_date",
                "amount",
                "status",
                summary.bank_account_col,
                "rule_score",
                "iso_score",
                "iso_anomaly_flag",
                "final_risk_score",
                "risk_level",
                "reason",
                summary.label_col,
                summary.fraud_type_col,
            ]
            if c is not None and c in ranked.columns
        ]
        ranked[export_cols].to_csv(out_path, index=False)

    return PipelineResult(
        summary=summary,
        scored_df=ranked,
        top_n_df=top_df,
        precision_at_10=precision,
        precision_k_used=k_used,
        fraud_hits_in_top_k=fraud_hits,
    )


def print_report(result: PipelineResult, output_path: Optional[Path] = None) -> None:
    """Print a clear, beginner-friendly report of all 5 assignment steps."""
    s = result.summary
    print("=" * 72)
    print("DAY 17 - RISK SCORING AND ANOMALY DETECTION REPORT")
    print("=" * 72)

    print("\n[Step 1] Dataset Exploration")
    print(f"  Source file        : {s.source_path}")
    print(f"  Shape              : {s.row_count} rows x {s.column_count} columns")
    print(f"  Columns            : {', '.join(s.columns)}")
    print(f"  Unique vendors     : {s.unique_vendors}")
    print(f"  Total amount       : {s.total_amount:,.2f}")
    print(f"  Missing values     : {s.missing_values if s.missing_values else 'None'}")
    print("  Seeded pattern findings:")
    for note in s.seeded_patterns:
        print(f"    - {note}")

    print("\n[Step 2-4] Scoring Configuration")
    print(f"  Rule-based weight  : {RULE_WEIGHT:.0%}")
    print(f"  Isolation Forest   : {ISO_WEIGHT:.0%} (random_state={DEFAULT_RANDOM_STATE})")
    print("  Fraud labels used as model input? NO (strictly evaluation-only)")

    print("\n[Step 5] Top 10 Suspicious Payments")
    if len(result.top_n_df) < 10:
        print(
            f"  (Note: dataset contains {len(result.top_n_df)} row(s), so showing all "
            f"{len(result.top_n_df)} ranked payment(s).)"
        )
    print("-" * 72)
    for _, row in result.top_n_df.iterrows():
        inv = row.get("invoice_number", "N/A")
        vendor = row.get("vendor_name", "N/A")
        amt = pd.to_numeric(row.get("amount", np.nan), errors="coerce")
        amt_str = f"{amt:,.2f}" if pd.notna(amt) else "MISSING"
        pdate = row.get("payment_date", "N/A")
        status = row.get("status", "N/A")
        label_suffix = ""
        if s.label_col and s.label_col in row:
            label_suffix = f" | {s.label_col}={row[s.label_col]}"
        print(
            f"#{int(row['risk_rank']):<2} | {inv} | {vendor} | Amount: {amt_str} | "
            f"Paid: {pdate} | Status: {status}{label_suffix}"
        )
        print(
            f"     Rule: {row['rule_score']:5.1f} | IsoForest: {row['iso_score']:5.1f} | "
            f"Final Risk: {row['final_risk_score']:5.1f} ({row['risk_level']})"
        )
        print(f"     Reason: {row['reason']}")

    print("-" * 72)
    if result.precision_at_10 is not None:
        print(
            f"Precision@{result.precision_k_used}: {result.precision_at_10:.2%} "
            f"({result.fraud_hits_in_top_k}/{result.precision_k_used} ground-truth fraud in top "
            f"{result.precision_k_used})"
        )
    else:
        print(
            f"Precision@{result.precision_k_used}: N/A (ground-truth fraud label column "
            "not present in this dataset)"
        )

    if output_path is not None:
        print(f"\nScored payment table saved to: {output_path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Day 17 - Risk Scoring and Anomaly Detection on vendor payments."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to input payment CSV (default: ../day3/data/vendor_payments.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to save scored payment CSV (default: ./scored_payments.csv).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Fixed random state for IsolationForest reproducibility (default: 42).",
    )
    args = parser.parse_args(argv)

    result = run_pipeline(
        input_path=args.input,
        output_path=args.output,
        random_state=args.random_state,
    )
    print_report(result, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
