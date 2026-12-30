"""Unit and integration tests for Day 17 Risk Scoring and Anomaly Detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risk import (
    DEFAULT_INPUT_PATH,
    apply_rule_based_detection,
    build_model_features,
    combine_risk_scores,
    explore_dataset,
    main,
    run_isolation_forest,
    run_pipeline,
)


def _write_csv(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _sample_labeled_payments() -> list[dict]:
    """Synthetic fixture used ONLY in tests to verify fraud rules and Precision@10."""
    return [
        # Normal payments
        {"vendor_id": 101, "vendor_name": "Alpha Supplies", "invoice_number": "INV-001", "invoice_date": "2026-01-01", "payment_date": "2026-01-05", "amount": 1245.50, "status": "Paid", "bank_account": "ACC-1001", "is_fraud": 0, "fraud_type": "none"},
        {"vendor_id": 101, "vendor_name": "Alpha Supplies", "invoice_number": "INV-002", "invoice_date": "2026-01-03", "payment_date": "2026-01-09", "amount": 1310.25, "status": "Paid", "bank_account": "ACC-1001", "is_fraud": 0, "fraud_type": "none"},
        {"vendor_id": 102, "vendor_name": "Beta Logistics", "invoice_number": "INV-003", "invoice_date": "2026-01-04", "payment_date": "2026-01-12", "amount": 875.40, "status": "Paid", "bank_account": "ACC-2001", "is_fraud": 0, "fraud_type": "none"},
        {"vendor_id": 102, "vendor_name": "Beta Logistics", "invoice_number": "INV-004", "invoice_date": "2026-01-06", "payment_date": "2026-01-14", "amount": 920.80, "status": "Paid", "bank_account": "ACC-2001", "is_fraud": 0, "fraud_type": "none"},
        {"vendor_id": 103, "vendor_name": "Gamma Office", "invoice_number": "INV-005", "invoice_date": "2026-01-07", "payment_date": "2026-01-15", "amount": 412.60, "status": "Paid", "bank_account": "ACC-3001", "is_fraud": 0, "fraud_type": "none"},
        {"vendor_id": 103, "vendor_name": "Gamma Office", "invoice_number": "INV-006", "invoice_date": "2026-01-08", "payment_date": "2026-01-16", "amount": 468.90, "status": "Paid", "bank_account": "ACC-3001", "is_fraud": 0, "fraud_type": "none"},
        {"vendor_id": 104, "vendor_name": "Delta Tech", "invoice_number": "INV-007", "invoice_date": "2026-01-09", "payment_date": "2026-01-17", "amount": 2134.15, "status": "Paid", "bank_account": "ACC-4001", "is_fraud": 0, "fraud_type": "none"},
        {"vendor_id": 104, "vendor_name": "Delta Tech", "invoice_number": "INV-008", "invoice_date": "2026-01-10", "payment_date": "2026-01-18", "amount": 2088.75, "status": "Paid", "bank_account": "ACC-4001", "is_fraud": 0, "fraud_type": "none"},
        # Fraud 1 & 2: Duplicate invoice number
        {"vendor_id": 101, "vendor_name": "Alpha Supplies", "invoice_number": "INV-DUP", "invoice_date": "2026-01-11", "payment_date": "2026-01-12", "amount": 5000.00, "status": "Paid", "bank_account": "ACC-1001", "is_fraud": 1, "fraud_type": "duplicate"},
        {"vendor_id": 101, "vendor_name": "Alpha Supplies", "invoice_number": "INV-DUP", "invoice_date": "2026-01-11", "payment_date": "2026-01-13", "amount": 5000.00, "status": "Paid", "bank_account": "ACC-1001", "is_fraud": 1, "fraud_type": "duplicate"},
        # Fraud 3: Bank account change + round amount
        {"vendor_id": 102, "vendor_name": "Beta Logistics", "invoice_number": "INV-009", "invoice_date": "2026-01-19", "payment_date": "2026-01-20", "amount": 10000.00, "status": "Paid", "bank_account": "ACC-9999", "is_fraud": 1, "fraud_type": "bank_change"},
        # Fraud 4: Unusual round amount spike
        {"vendor_id": 103, "vendor_name": "Gamma Office", "invoice_number": "INV-010", "invoice_date": "2026-01-21", "payment_date": "2026-01-22", "amount": 20000.00, "status": "Pending", "bank_account": "ACC-3001", "is_fraud": 1, "fraud_type": "round_amount"},
    ]


def test_runs_on_real_day3_dataset(tmp_path: Path) -> None:
    """Pipeline runs cleanly on the real Day 3 CSV without fabricating labels."""
    output_csv = tmp_path / "scored.csv"
    result = run_pipeline(input_path=DEFAULT_INPUT_PATH, output_path=output_csv)

    assert output_csv.exists()
    assert result.summary.row_count == 3
    assert result.summary.bank_account_col is None
    assert result.summary.label_col is None
    assert result.precision_at_10 is None
    assert result.precision_k_used == 3
    assert len(result.scored_df) == 3
    assert result.scored_df["final_risk_score"].notna().all()
    assert (result.scored_df["final_risk_score"].between(0, 100)).all()
    assert result.scored_df["reason"].notna().all()


def test_duplicate_bank_change_and_round_rules(tmp_path: Path) -> None:
    """All three rule-based checks fire with explainable reasons."""
    csv_path = _write_csv(tmp_path / "payments.csv", _sample_labeled_payments())
    result = run_pipeline(input_path=csv_path, output_path=None)

    df = result.scored_df
    dup_rows = df[df["invoice_number"] == "INV-DUP"]
    assert len(dup_rows) == 2
    assert (dup_rows["duplicate_flag"] == 1.0).all()
    assert dup_rows["reason"].str.contains("Duplicate invoice", case=False).all()

    bank_row = df[df["invoice_number"] == "INV-009"].iloc[0]
    assert bank_row["bank_change_flag"] == 1.0
    assert "Bank account changed" in bank_row["reason"]

    round_row = df[df["invoice_number"] == "INV-010"].iloc[0]
    assert round_row["round_amount_flag"] == 1.0
    assert "10,000" in round_row["reason"]


def test_precision_at_10_with_ground_truth(tmp_path: Path) -> None:
    """Precision@10 matches the exact ground-truth fraud count in the top 10."""
    csv_path = _write_csv(tmp_path / "payments.csv", _sample_labeled_payments())
    result = run_pipeline(input_path=csv_path, output_path=None)

    assert result.precision_k_used == 10
    assert result.fraud_hits_in_top_k == 4
    assert result.precision_at_10 == pytest.approx(0.4)


def test_handles_missing_values_and_duplicates_safely(tmp_path: Path) -> None:
    """Pipeline handles NaN amounts, invalid dates, and missing bank accounts."""
    rows = [
        {"vendor_id": 1, "vendor_name": "V1", "invoice_number": "A1", "invoice_date": None, "payment_date": "bad-date", "amount": None, "status": "Paid", "bank_account": None},
        {"vendor_id": 1, "vendor_name": "V1", "invoice_number": "A1", "invoice_date": "2026-01-01", "payment_date": "2026-01-05", "amount": 5000, "status": "Paid", "bank_account": "B1"},
        {"vendor_id": 2, "vendor_name": "V2", "invoice_number": "A2", "invoice_date": "2026-01-02", "payment_date": "2026-01-06", "amount": 123.45, "status": "Pending", "bank_account": "B2"},
    ]
    csv_path = _write_csv(tmp_path / "messy.csv", rows)
    result = run_pipeline(input_path=csv_path, output_path=None)

    assert len(result.scored_df) == 3
    assert result.scored_df["rule_score"].notna().all()
    assert result.scored_df["iso_score"].notna().all()
    assert result.scored_df["final_risk_score"].notna().all()
    assert (result.scored_df["duplicate_flag"] == 1.0).sum() == 2


def test_no_label_leakage_and_reproducibility(tmp_path: Path) -> None:
    """Flipping ground-truth labels must not change any feature or risk score."""
    rows_a = _sample_labeled_payments()
    rows_b = [dict(r, is_fraud=1 - int(r["is_fraud"])) for r in rows_a]

    res_a = run_pipeline(input_path=_write_csv(tmp_path / "a.csv", rows_a), output_path=None, random_state=42)
    res_b = run_pipeline(input_path=_write_csv(tmp_path / "b.csv", rows_b), output_path=None, random_state=42)

    cols = ["invoice_number", "rule_score", "iso_score", "final_risk_score"]
    pd.testing.assert_frame_equal(
        res_a.scored_df[cols].reset_index(drop=True),
        res_b.scored_df[cols].reset_index(drop=True),
    )

    # Confirm no label columns appear in model features.
    df = pd.DataFrame(rows_a)
    df["_row_id"] = np.arange(len(df))
    scored = apply_rule_based_detection(df, bank_account_col="bank_account")
    features = build_model_features(scored)
    assert "is_fraud" not in features.columns
    assert "fraud_type" not in features.columns


def test_cli_outputs_top10_and_precision(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI prints Top 10 header and Precision@K line."""
    output_csv = tmp_path / "cli_out.csv"
    rc = main(["--input", str(DEFAULT_INPUT_PATH), "--output", str(output_csv)])
    captured = capsys.readouterr().out

    assert rc == 0
    assert output_csv.exists()
    assert "[Step 5] Top 10 Suspicious Payments" in captured
    assert "Precision@" in captured
