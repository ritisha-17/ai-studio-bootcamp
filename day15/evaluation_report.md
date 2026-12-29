# Day 15 – Invoice Extraction Evaluation Report

Generated directly from actual extraction outputs (`day15/extracted/`) vs `day15/ground_truth.json`.

## Headline Metrics

- **Invoices Evaluated:** 15 / 15
- **Overall Field Accuracy:** 202/210 (**96.19%**)
- **GST / Total Validation Passed:** 10
- **GST / Total Validation Failed:** 5
- **Total Validation Warnings:** 1
- **Auto-Approved Invoices:** 10
- **Flagged for Human Approval Queue:** 5 (High priority: 5, Medium priority: 0)

## Field-Wise Accuracy

| Field | Correct | Total | Accuracy | Mismatches |
|---|---:|---:|---:|---|
| `invoice_number` | 15 | 15 | 100.00% | — |
| `invoice_date` | 15 | 15 | 100.00% | — |
| `supplier_name` | 13 | 15 | 86.67% | INV-013(pred='Rajputana Hardware DepotPvt.Ltd.', gt='Rajputana Hardware Depot Pvt. Ltd.'); INV-015(pred='Tapi GreenEnergySolutions', gt='Tapi Green Energy Solutions') |
| `supplier_gstin` | 15 | 15 | 100.00% | — |
| `customer_name` | 14 | 15 | 93.33% | INV-015(pred='WesternSolarCampusTrust', gt='Western Solar Campus Trust') |
| `customer_gstin` | 15 | 15 | 100.00% | — |
| `place_of_supply` | 15 | 15 | 100.00% | — |
| `taxable_value` | 15 | 15 | 100.00% | — |
| `gst_rate` | 15 | 15 | 100.00% | — |
| `cgst` | 15 | 15 | 100.00% | — |
| `sgst` | 15 | 15 | 100.00% | — |
| `igst` | 15 | 15 | 100.00% | — |
| `grand_total` | 15 | 15 | 100.00% | — |
| `line_items_exact` | 10 | 15 | 66.67% | INV-008; INV-012; INV-013; INV-014; INV-015 |
| `line_item_description` | 19 | 27 | 70.37% | INV-008(0/2); INV-012(1/2); INV-013(0/2); INV-014(0/2); INV-015(0/1) |
| `quantity` | 25 | 27 | 92.59% | INV-013(0/2) |
| `unit_price` | 25 | 27 | 92.59% | INV-013(0/2) |
| `line_total` | 27 | 27 | 100.00% | — |
| `OVERALL_INVOICE_FIELDS` | 202 | 210 | 96.19% | — |

## Validation Failure Breakdown

| Error Code | Count |
|---|---:|
| `LINE_QTY_PRICE_MISMATCH` | 2 |
| `LINE_CGST_MISMATCH` | 2 |
| `LINE_SGST_MISMATCH` | 2 |
| `LINE_TOTAL_MISMATCH` | 2 |
| `GRAND_TOTAL_MISMATCH` | 1 |
| `LINE_IGST_MISMATCH` | 1 |
| `LINE_UNEXPECTED_CGST_SGST` | 1 |
| `IGST_MISMATCH` | 1 |
| `WRONG_TAX_TYPE_INTER_STATE` | 1 |
| `MISSING_REQUIRED_FIELD` | 1 |
| `TAXABLE_SUM_MISMATCH` | 1 |
| `INVALID_GSTIN_FORMAT` | 1 |

## Per-Invoice Summary

| Invoice | File | Engine | Scenario | Accuracy | Validation | Warnings | Confidence | Tier | Mismatches |
|---|---|---|---|---:|---|---:|---:|---|---|
| `INV-001` | `INV-001.pdf` | `pymupdf-text` | clean_intra_state_12 | 100.0% | PASS | 0 | 0.981 | high | — |
| `INV-002` | `INV-002.pdf` | `pymupdf-text` | clean_intra_state_18 | 100.0% | PASS | 0 | 0.981 | high | — |
| `INV-003` | `INV-003.pdf` | `pymupdf-text` | clean_intra_state_5 | 100.0% | PASS | 0 | 0.981 | high | — |
| `INV-004` | `INV-004.pdf` | `pymupdf-text` | clean_intra_state_28 | 100.0% | PASS | 0 | 0.981 | high | — |
| `INV-005` | `INV-005.pdf` | `pymupdf-text` | clean_intra_state_multi_slab | 100.0% | PASS | 0 | 0.981 | high | — |
| `INV-006` | `INV-006.pdf` | `pymupdf-text` | clean_inter_state_18 | 100.0% | PASS | 0 | 0.981 | high | — |
| `INV-007` | `INV-007.pdf` | `pymupdf-text` | clean_inter_state_12 | 100.0% | PASS | 0 | 0.981 | high | — |
| `INV-008` | `INV-008.png` | `rapidocr-onnxruntime` | clean_inter_state_png | 92.9% | PASS | 0 | 0.994 | high | line_items |
| `INV-009` | `INV-009.pdf` | `pymupdf-text` | minor_rounding_warning | 100.0% | PASS | 1 | 0.971 | high | — |
| `INV-010` | `INV-010.pdf` | `pymupdf-text` | arithmetic_error_grand_total | 100.0% | FAIL | 0 | 0.720 | medium | — |
| `INV-011` | `INV-011.pdf` | `pymupdf-text` | wrong_tax_type_inter_state | 100.0% | FAIL | 0 | 0.720 | medium | — |
| `INV-012` | `INV-012.png` | `rapidocr-onnxruntime` | missing_supplier_gstin | 92.9% | FAIL | 0 | 0.690 | low | line_items |
| `INV-013` | `INV-013.png` | `rapidocr-onnxruntime` | noisy_skewed_scan_png | 85.7% | FAIL | 0 | 0.705 | medium | supplier_name, line_items |
| `INV-014` | `INV-014.pdf` | `rapidocr-onnxruntime` | scanned_image_only_pdf | 92.9% | PASS | 0 | 0.991 | high | line_items |
| `INV-015` | `INV-015.jpg` | `rapidocr-onnxruntime` | invalid_gstin_jpg | 78.6% | FAIL | 0 | 0.720 | medium | supplier_name, customer_name, line_items |
