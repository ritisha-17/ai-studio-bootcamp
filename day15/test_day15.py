"""Day 15 – Automated unit & integration tests for Invoice Document AI pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from approval_queue import evaluate_routing, route_invoices
from confidence import score_invoice
from extract import extract_invoice
from schema import (
    ExtractedInvoiceRecord,
    ExtractionMetadata,
    Invoice,
    export_json_schema,
    is_valid_gstin_checksum,
    is_valid_gstin_format,
    make_synthetic_gstin,
)
from validate import validate_invoice

DAY15_DIR = Path(__file__).resolve().parent


def _sample_valid_invoice_dict(inter_state: bool = False) -> dict:
    sup_gstin = make_synthetic_gstin("29", "AAACK1024A")
    cust_gstin = make_synthetic_gstin("27" if inter_state else "29", "AABCD4091B")
    pos = "Maharashtra" if inter_state else "Karnataka"
    pos_code = "27" if inter_state else "29"
    if inter_state:
        cgst, sgst, igst = 0.0, 0.0, 1800.0
    else:
        cgst, sgst, igst = 900.0, 900.0, 0.0
    return {
        "invoice_number": "TST/2026/001",
        "invoice_date": "2026-10-15",
        "supplier_name": "Kaveri Test Supplies Pvt. Ltd.",
        "supplier_gstin": sup_gstin,
        "supplier_state": "Karnataka",
        "supplier_state_code": "29",
        "customer_name": "Deccan Test Buyer LLP",
        "customer_gstin": cust_gstin,
        "place_of_supply": pos,
        "place_of_supply_code": pos_code,
        "currency": "INR",
        "line_items": [
            {
                "description": "Cloud Server Rack Kit",
                "hsn_sac": "8517",
                "quantity": 2,
                "unit_price": 5000.0,
                "taxable_value": 10000.0,
                "gst_rate": 18.0,
                "cgst": cgst,
                "sgst": sgst,
                "igst": igst,
                "line_total": 11800.0,
            }
        ],
        "taxable_value": 10000.0,
        "gst_rate": 18.0,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "round_off": 0.0,
        "grand_total": 11800.0,
    }


def _make_record(invoice_id: str, fields: dict, mean_conf: float = 0.96, schema_valid: bool = True) -> ExtractedInvoiceRecord:
    return ExtractedInvoiceRecord(
        invoice_id=invoice_id,
        extracted_fields=fields,
        field_raw_confidences={k: mean_conf for k in fields if fields[k] is not None},
        schema_valid=schema_valid,
        schema_errors=[] if schema_valid else ["schema mismatch"],
        metadata=ExtractionMetadata(
            source_file=f"{invoice_id}.pdf",
            file_type="pdf",
            extraction_method="test",
            ocr_engine="test",
            mean_ocr_confidence=mean_conf,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Schema & GSTIN Tests
# ---------------------------------------------------------------------------

def test_valid_invoice_schema_intra_and_inter_state():
    inv_intra = Invoice.model_validate(_sample_valid_invoice_dict(inter_state=False))
    assert inv_intra.is_inter_state is False
    assert inv_intra.supplier_state == "Karnataka"

    inv_inter = Invoice.model_validate(_sample_valid_invoice_dict(inter_state=True))
    assert inv_inter.is_inter_state is True
    assert inv_inter.place_of_supply == "Maharashtra"


def test_gstin_format_and_checksum_helpers():
    valid_gstin = make_synthetic_gstin("29", "AAACK1024A")
    assert is_valid_gstin_format(valid_gstin) is True
    assert is_valid_gstin_checksum(valid_gstin) is True

    # Tampered last check digit still matches format regex, fails checksum
    wrong_check = valid_gstin[:-1] + ("B" if valid_gstin[-1] != "B" else "C")
    assert is_valid_gstin_format(wrong_check) is True
    assert is_valid_gstin_checksum(wrong_check) is False

    # Bad state code 99 or wrong length fails format
    assert is_valid_gstin_format("99AAACK1024A1Z5") is False
    assert is_valid_gstin_format("27INVALID1234X") is False


def test_invalid_schema_rejects_bad_gstin_and_negative_amounts():
    bad_gstin = _sample_valid_invoice_dict()
    bad_gstin["supplier_gstin"] = "27BADGSTIN"
    with pytest.raises(ValidationError):
        Invoice.model_validate(bad_gstin)

    bad_qty = _sample_valid_invoice_dict()
    bad_qty["line_items"][0]["quantity"] = 0
    with pytest.raises(ValidationError):
        Invoice.model_validate(bad_qty)

    bad_price = _sample_valid_invoice_dict()
    bad_price["line_items"][0]["unit_price"] = -10.0
    with pytest.raises(ValidationError):
        Invoice.model_validate(bad_price)


def test_json_schema_export_contains_required_fields():
    schema = export_json_schema()
    props = schema["properties"]
    for name in (
        "invoice_number",
        "invoice_date",
        "supplier_name",
        "supplier_gstin",
        "customer_name",
        "line_items",
        "taxable_value",
        "gst_rate",
        "cgst",
        "sgst",
        "igst",
        "grand_total",
    ):
        assert name in props


# ---------------------------------------------------------------------------
# 2. GST & Arithmetic Validation Tests
# ---------------------------------------------------------------------------

def test_validation_passes_clean_intra_and_inter_state():
    res_intra = validate_invoice("T-INTRA", _sample_valid_invoice_dict(inter_state=False))
    assert res_intra.is_valid is True
    assert res_intra.transaction_type == "intra-state"
    assert res_intra.errors == []

    res_inter = validate_invoice("T-INTER", _sample_valid_invoice_dict(inter_state=True))
    assert res_inter.is_valid is True
    assert res_inter.transaction_type == "inter-state"
    assert res_inter.errors == []


def test_validation_passes_multi_slab_intra_state_invoice():
    inv = _sample_valid_invoice_dict(inter_state=False)
    inv["line_items"] = [
        {
            "description": "Paper",
            "quantity": 10,
            "unit_price": 100.0,
            "taxable_value": 1000.0,
            "gst_rate": 12.0,
            "cgst": 60.0,
            "sgst": 60.0,
            "igst": 0.0,
            "line_total": 1120.0,
        },
        {
            "description": "Scale",
            "quantity": 2,
            "unit_price": 1000.0,
            "taxable_value": 2000.0,
            "gst_rate": 18.0,
            "cgst": 180.0,
            "sgst": 180.0,
            "igst": 0.0,
            "line_total": 2360.0,
        },
    ]
    inv["taxable_value"] = 3000.0
    inv["gst_rate"] = 18.0
    inv["cgst"] = 240.0
    inv["sgst"] = 240.0
    inv["igst"] = 0.0
    inv["grand_total"] = 3480.0
    res = validate_invoice("T-MULTI", inv)
    assert res.is_valid is True, res.errors


def test_validation_handles_minor_rounding_as_warning_only():
    inv = _sample_valid_invoice_dict(inter_state=False)
    inv["grand_total"] = 11800.36
    res = validate_invoice("T-ROUND", inv)
    assert res.is_valid is True
    assert any(w.code == "GRAND_TOTAL_MISMATCH_ROUNDING" for w in res.warnings)


def test_validation_catches_arithmetic_and_tax_type_errors():
    # Grand total mismatch
    bad_total = _sample_valid_invoice_dict()
    bad_total["grand_total"] = 12300.0
    res_total = validate_invoice("T-TOTAL", bad_total)
    assert res_total.is_valid is False
    assert any(e.code == "GRAND_TOTAL_MISMATCH" for e in res_total.errors)

    # Line Qty x Price mismatch
    bad_line = _sample_valid_invoice_dict()
    bad_line["line_items"][0]["taxable_value"] = 9000.0
    res_line = validate_invoice("T-LINE", bad_line)
    assert res_line.is_valid is False
    assert any(e.code == "LINE_QTY_PRICE_MISMATCH" for e in res_line.errors)
    assert any(e.code == "TAXABLE_SUM_MISMATCH" for e in res_line.errors)

    # Wrong tax type: inter-state billed with CGST+SGST
    wrong_inter = _sample_valid_invoice_dict(inter_state=True)
    wrong_inter["cgst"] = 900.0
    wrong_inter["sgst"] = 900.0
    wrong_inter["igst"] = 0.0
    wrong_inter["line_items"][0]["cgst"] = 900.0
    wrong_inter["line_items"][0]["sgst"] = 900.0
    wrong_inter["line_items"][0]["igst"] = 0.0
    res_wrong = validate_invoice("T-INTER-BUG", wrong_inter)
    assert res_wrong.is_valid is False
    assert any(e.code == "WRONG_TAX_TYPE_INTER_STATE" for e in res_wrong.errors)

    # Missing required GSTIN
    missing_gstin = _sample_valid_invoice_dict()
    missing_gstin["supplier_gstin"] = None
    res_miss = validate_invoice("T-MISS", missing_gstin)
    assert res_miss.is_valid is False
    assert any(e.code == "MISSING_REQUIRED_FIELD" and e.field == "supplier_gstin" for e in res_miss.errors)


# ---------------------------------------------------------------------------
# 3. Confidence Scoring Tests
# ---------------------------------------------------------------------------

def test_confidence_scoring_does_not_trust_inflated_model_self_confidence():
    bad = _sample_valid_invoice_dict()
    bad["grand_total"] = 99999.0
    val = validate_invoice("T-CONF", bad)
    conf = score_invoice(
        "T-CONF",
        bad,
        {k: 0.99 for k in bad},
        val,
        mean_ocr_confidence=0.99,
        model_self_confidence=0.99,
    )
    assert conf.overall_confidence <= 0.72
    assert conf.cap_reason == "validation_error_cap_0.72"
    assert conf.model_self_confidence_gap is not None
    assert conf.model_self_confidence_gap > 0.25


def test_confidence_scoring_clean_vs_missing_field():
    clean = _sample_valid_invoice_dict()
    val_clean = validate_invoice("T-OK", clean)
    conf_clean = score_invoice("T-OK", clean, {k: 0.97 for k in clean}, val_clean)
    assert conf_clean.overall_confidence >= 0.90
    assert conf_clean.reliability_tier == "high"

    missing = _sample_valid_invoice_dict()
    missing["supplier_gstin"] = None
    val_miss = validate_invoice("T-NO-GSTIN", missing)
    conf_miss = score_invoice("T-NO-GSTIN", missing, {k: 0.97 for k in missing}, val_miss)
    assert conf_miss.overall_confidence <= 0.69
    assert conf_miss.reliability_tier == "low"
    assert "supplier_gstin" in conf_miss.missing_required_fields


# ---------------------------------------------------------------------------
# 4. Human Approval Routing Tests
# ---------------------------------------------------------------------------

def test_approval_routing_separates_clean_and_flagged_invoices():
    clean = _sample_valid_invoice_dict()
    clean_rec = _make_record("INV-OK", clean, mean_conf=0.96, schema_valid=True)
    clean_val = validate_invoice("INV-OK", clean)
    clean_conf = score_invoice("INV-OK", clean, clean_rec.field_raw_confidences, clean_val)

    low_conf_rec = _make_record("INV-LOW", clean, mean_conf=0.62, schema_valid=True)
    low_conf_val = validate_invoice("INV-LOW", clean)
    low_conf_score = score_invoice("INV-LOW", clean, low_conf_rec.field_raw_confidences, low_conf_val)

    bad = _sample_valid_invoice_dict()
    bad["supplier_gstin"] = None
    bad_rec = _make_record("INV-BAD", bad, mean_conf=0.95, schema_valid=False)
    bad_val = validate_invoice("INV-BAD", bad)
    bad_conf = score_invoice("INV-BAD", bad, bad_rec.field_raw_confidences, bad_val)

    needs_review, reasons, _, _ = evaluate_routing(clean_rec, clean_val, clean_conf)
    assert needs_review is False and reasons == []

    queue, approved = route_invoices(
        [
            (clean_rec, clean_val, clean_conf),
            (low_conf_rec, low_conf_val, low_conf_score),
            (bad_rec, bad_val, bad_conf),
        ],
        confidence_threshold=0.80,
    )
    flagged_ids = {item["invoice_id"] for item in queue["approval_queue"]}
    approved_ids = {item["invoice_id"] for item in approved["approved_invoices"]}
    assert flagged_ids == {"INV-LOW", "INV-BAD"}
    assert approved_ids == {"INV-OK"}
    assert flagged_ids.isdisjoint(approved_ids)


# ---------------------------------------------------------------------------
# 5. End-to-End Repository Artifact & Extraction Integration Tests
# ---------------------------------------------------------------------------

def test_generated_sample_dataset_and_artifacts_exist():
    samples = list((DAY15_DIR / "sample_invoices").glob("*"))
    assert len(samples) == 15

    gt = json.loads((DAY15_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    assert len(gt) == 15

    extracted_files = list((DAY15_DIR / "extracted").glob("*.json"))
    assert len(extracted_files) == 15

    queue = json.loads((DAY15_DIR / "approval_queue.json").read_text(encoding="utf-8"))
    approved = json.loads((DAY15_DIR / "approved_invoices.json").read_text(encoding="utf-8"))
    q_ids = {x["invoice_id"] for x in queue["approval_queue"]}
    a_ids = {x["invoice_id"] for x in approved["approved_invoices"]}
    assert q_ids.isdisjoint(a_ids)
    assert len(q_ids) + len(a_ids) == 15

    # Deliberately defective invoices MUST appear in the human approval queue
    assert {"INV-010", "INV-011", "INV-012", "INV-015"}.issubset(q_ids)

    # accuracy.csv exists and includes OVERALL_INVOICE_FIELDS row
    with open(DAY15_DIR / "accuracy.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fields = {r["field"] for r in rows}
    assert "OVERALL_INVOICE_FIELDS" in fields
    assert "supplier_gstin" in fields
    assert "grand_total" in fields


def test_real_extraction_digital_and_scanned_pdf():
    digital = extract_invoice(DAY15_DIR / "sample_invoices" / "INV-001.pdf", backend="auto")
    assert digital.metadata.ocr_engine == "pymupdf-text"
    assert digital.extracted_fields["invoice_number"] == "KOS/2026/001"
    assert digital.extracted_fields["grand_total"] == 18816.0
    assert digital.schema_valid is True

    scanned = extract_invoice(DAY15_DIR / "sample_invoices" / "INV-014.pdf", backend="auto")
    assert scanned.metadata.fallback_used is True
    assert "rapidocr" in scanned.metadata.ocr_engine or scanned.metadata.ocr_engine == "tesseract"
    assert scanned.extracted_fields["invoice_number"] == "VDS/2026/630"
    assert scanned.extracted_fields["grand_total"] == 55460.0
