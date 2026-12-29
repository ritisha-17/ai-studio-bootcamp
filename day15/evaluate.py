"""Day 15 – Accuracy evaluation against `ground_truth.json`.

Computes REAL extraction accuracy from the actual JSON files written by `extract.py`
in `day15/extracted/`. Never fabricates or hardcodes results.

Outputs:
  - `day15/accuracy.csv`           Field-wise correct counts, total counts, accuracy %.
  - `day15/evaluation_report.md`   Summary report covering overall accuracy, field-level
                                   metrics, validation failures, and approval queue stats.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

DAY15_DIR = Path(__file__).resolve().parent
GROUND_TRUTH_PATH = DAY15_DIR / "ground_truth.json"
EXTRACTED_DIR = DAY15_DIR / "extracted"
QUEUE_PATH = DAY15_DIR / "approval_queue.json"
APPROVED_PATH = DAY15_DIR / "approved_invoices.json"
ACCURACY_CSV_PATH = DAY15_DIR / "accuracy.csv"
REPORT_PATH = DAY15_DIR / "evaluation_report.md"

HEADER_FIELDS = [
    "invoice_number",
    "invoice_date",
    "supplier_name",
    "supplier_gstin",
    "customer_name",
    "customer_gstin",
    "place_of_supply",
    "taxable_value",
    "gst_rate",
    "cgst",
    "sgst",
    "igst",
    "grand_total",
]

NUMERIC_FIELDS = {"taxable_value", "gst_rate", "cgst", "sgst", "igst", "grand_total"}


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _norm_num(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return round(float(val), 2)
    except (TypeError, ValueError):
        return None


def _values_match(field: str, predicted: Any, actual: Any) -> bool:
    if actual is None:
        return predicted is None or str(predicted).strip() == ""
    if field in NUMERIC_FIELDS:
        p = _norm_num(predicted)
        a = _norm_num(actual)
        return p is not None and a is not None and abs(p - a) <= 0.01
    if field in {"supplier_gstin", "customer_gstin"}:
        return _norm_str(predicted).replace(" ", "") == _norm_str(actual).replace(" ", "")
    return _norm_str(predicted) == _norm_str(actual)


def _compare_line_items(pred_items: List[Dict[str, Any]], actual_items: List[Dict[str, Any]]) -> Tuple[bool, Dict[str, Tuple[int, int]]]:
    """Compare line items both as a full structure and per individual item attribute."""
    sub_counts: Dict[str, List[int]] = {
        "line_item_description": [0, 0],
        "quantity": [0, 0],
        "unit_price": [0, 0],
        "line_total": [0, 0],
    }

    all_match = len(pred_items) == len(actual_items)
    for idx, act in enumerate(actual_items):
        pred = pred_items[idx] if idx < len(pred_items) else {}
        for attr in ("description", "quantity", "unit_price", "line_total"):
            key = "line_item_description" if attr == "description" else attr
            sub_counts[key][1] += 1
            if attr == "description":
                ok = _norm_str(pred.get(attr)) == _norm_str(act.get(attr))
            else:
                p = _norm_num(pred.get(attr))
                a = _norm_num(act.get(attr))
                ok = p is not None and a is not None and abs(p - a) <= 0.01
            if ok:
                sub_counts[key][0] += 1
            else:
                all_match = False

    return all_match, {k: (v[0], v[1]) for k, v in sub_counts.items()}


def evaluate(
    ground_truth_path: Path = GROUND_TRUTH_PATH,
    extracted_dir: Path = EXTRACTED_DIR,
    accuracy_csv_path: Path = ACCURACY_CSV_PATH,
    report_path: Path = REPORT_PATH,
    queue_path: Path = QUEUE_PATH,
    approved_path: Path = APPROVED_PATH,
) -> Dict[str, Any]:
    """Compare extracted JSONs against ground truth and write CSV + Markdown report."""
    ground_truth: Dict[str, Dict[str, Any]] = json.loads(
        ground_truth_path.read_text(encoding="utf-8")
    )

    stats: Dict[str, Dict[str, Any]] = {
        f: {"correct": 0, "total": 0, "mismatches": []} for f in HEADER_FIELDS
    }
    stats["line_items_exact"] = {"correct": 0, "total": 0, "mismatches": []}
    for sub in ("line_item_description", "quantity", "unit_price", "line_total"):
        stats[sub] = {"correct": 0, "total": 0, "mismatches": []}

    invoice_rows: List[Dict[str, Any]] = []
    validation_passed_count = 0
    validation_failed_count = 0
    validation_error_codes: Dict[str, int] = {}
    warning_count_total = 0
    missing_extracted = 0

    for inv_id in sorted(ground_truth.keys()):
        gt = ground_truth[inv_id]
        ext_file = extracted_dir / f"{inv_id}.json"
        if not ext_file.exists():
            missing_extracted += 1
            continue

        ext_data = json.loads(ext_file.read_text(encoding="utf-8"))
        pred_fields = ext_data.get("extracted_fields", {})
        val_info = ext_data.get("validation", {})
        conf_info = ext_data.get("confidence", {})
        meta_info = ext_data.get("metadata", {})

        inv_correct = 0
        inv_total = 0
        inv_mismatches: List[str] = []

        for field in HEADER_FIELDS:
            stats[field]["total"] += 1
            inv_total += 1
            ok = _values_match(field, pred_fields.get(field), gt.get(field))
            if ok:
                stats[field]["correct"] += 1
                inv_correct += 1
            else:
                stats[field]["mismatches"].append(
                    f"{inv_id}(pred={pred_fields.get(field)!r}, gt={gt.get(field)!r})"
                )
                inv_mismatches.append(field)

        # Line item comparison
        stats["line_items_exact"]["total"] += 1
        inv_total += 1
        li_ok, sub_res = _compare_line_items(
            pred_fields.get("line_items") or [],
            gt.get("line_items") or [],
        )
        if li_ok:
            stats["line_items_exact"]["correct"] += 1
            inv_correct += 1
        else:
            stats["line_items_exact"]["mismatches"].append(inv_id)
            inv_mismatches.append("line_items")

        for sub_key, (c, t) in sub_res.items():
            stats[sub_key]["correct"] += c
            stats[sub_key]["total"] += t
            if c < t:
                stats[sub_key]["mismatches"].append(f"{inv_id}({c}/{t})")

        v_passed = bool(val_info.get("is_valid", False))
        if v_passed:
            validation_passed_count += 1
        else:
            validation_failed_count += 1
            for err in val_info.get("errors", []):
                code = err.get("code", "UNKNOWN")
                validation_error_codes[code] = validation_error_codes.get(code, 0) + 1
        warning_count_total += len(val_info.get("warnings", []))

        invoice_rows.append(
            {
                "invoice_id": inv_id,
                "source_file": meta_info.get("source_file", ""),
                "engine": meta_info.get("ocr_engine", ""),
                "scenario": gt.get("scenario", ""),
                "field_accuracy_pct": round(100.0 * inv_correct / inv_total, 1) if inv_total else 0.0,
                "correct": inv_correct,
                "total": inv_total,
                "mismatches": inv_mismatches,
                "validation": "PASS" if v_passed else "FAIL",
                "errors": len(val_info.get("errors", [])),
                "warnings": len(val_info.get("warnings", [])),
                "confidence": conf_info.get("overall_confidence", 0.0),
                "tier": conf_info.get("reliability_tier", ""),
            }
        )

    # Write accuracy.csv (header fields + line_items_exact + line-item subfields)
    csv_rows: List[Dict[str, Any]] = []
    overall_correct = 0
    overall_total = 0

    ordered_fields = HEADER_FIELDS + [
        "line_items_exact",
        "line_item_description",
        "quantity",
        "unit_price",
        "line_total",
    ]
    for field in ordered_fields:
        c = stats[field]["correct"]
        t = stats[field]["total"]
        pct = round(100.0 * c / t, 2) if t else 0.0
        csv_rows.append(
            {
                "field": field,
                "correct": c,
                "total": t,
                "accuracy_pct": pct,
                "mismatches": "; ".join(stats[field]["mismatches"][:5]),
            }
        )
        # Avoid double-counting line_item subfields inside headline invoice field score
        if field in HEADER_FIELDS or field == "line_items_exact":
            overall_correct += c
            overall_total += t

    overall_pct = round(100.0 * overall_correct / overall_total, 2) if overall_total else 0.0
    csv_rows.append(
        {
            "field": "OVERALL_INVOICE_FIELDS",
            "correct": overall_correct,
            "total": overall_total,
            "accuracy_pct": overall_pct,
            "mismatches": "",
        }
    )

    accuracy_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(accuracy_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["field", "correct", "total", "accuracy_pct", "mismatches"])
        writer.writeheader()
        writer.writerows(csv_rows)

    queue_data = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.exists() else {}
    approved_data = json.loads(approved_path.read_text(encoding="utf-8")) if approved_path.exists() else {}
    q_sum = queue_data.get("summary", {})
    a_sum = approved_data.get("summary", {})

    # Write Markdown summary report
    lines = [
        "# Day 15 – Invoice Extraction Evaluation Report",
        "",
        "Generated directly from actual extraction outputs (`day15/extracted/`) vs `day15/ground_truth.json`.",
        "",
        "## Headline Metrics",
        "",
        f"- **Invoices Evaluated:** {len(invoice_rows)} / {len(ground_truth)}"
        + (f" ({missing_extracted} missing)" if missing_extracted else ""),
        f"- **Overall Field Accuracy:** {overall_correct}/{overall_total} (**{overall_pct:.2f}%**)",
        f"- **GST / Total Validation Passed:** {validation_passed_count}",
        f"- **GST / Total Validation Failed:** {validation_failed_count}",
        f"- **Total Validation Warnings:** {warning_count_total}",
        f"- **Auto-Approved Invoices:** {a_sum.get('auto_approved_count', 0)}",
        f"- **Flagged for Human Approval Queue:** {q_sum.get('flagged_for_human_review', 0)} "
        f"(High priority: {q_sum.get('high_priority_count', 0)}, Medium priority: {q_sum.get('medium_priority_count', 0)})",
        "",
        "## Field-Wise Accuracy",
        "",
        "| Field | Correct | Total | Accuracy | Mismatches |",
        "|---|---:|---:|---:|---|",
    ]
    for r in csv_rows:
        mm = r["mismatches"] if r["mismatches"] else "—"
        lines.append(f"| `{r['field']}` | {r['correct']} | {r['total']} | {r['accuracy_pct']:.2f}% | {mm} |")

    lines.extend(
        [
            "",
            "## Validation Failure Breakdown",
            "",
        ]
    )
    if validation_error_codes:
        lines.append("| Error Code | Count |")
        lines.append("|---|---:|")
        for code, cnt in sorted(validation_error_codes.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{code}` | {cnt} |")
    else:
        lines.append("No validation errors recorded.")

    lines.extend(
        [
            "",
            "## Per-Invoice Summary",
            "",
            "| Invoice | File | Engine | Scenario | Accuracy | Validation | Warnings | Confidence | Tier | Mismatches |",
            "|---|---|---|---|---:|---|---:|---:|---|---|",
        ]
    )
    for row in invoice_rows:
        mm = ", ".join(row["mismatches"]) if row["mismatches"] else "—"
        lines.append(
            f"| `{row['invoice_id']}` | `{row['source_file']}` | `{row['engine']}` | "
            f"{row['scenario']} | {row['field_accuracy_pct']:.1f}% | {row['validation']} | "
            f"{row['warnings']} | {row['confidence']:.3f} | {row['tier']} | {mm} |"
        )

    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Overall field accuracy: {overall_correct}/{overall_total} ({overall_pct:.2f}%)")
    print(f"Validation: {validation_passed_count} passed, {validation_failed_count} failed, {warning_count_total} warnings")
    print(f"Approval Queue: {q_sum.get('flagged_for_human_review', 0)} flagged | Auto-Approved: {a_sum.get('auto_approved_count', 0)}")
    print(f"Saved: {accuracy_csv_path}")
    print(f"Saved: {report_path}")

    return {
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "overall_accuracy_pct": overall_pct,
        "validation_passed": validation_passed_count,
        "validation_failed": validation_failed_count,
        "warning_count": warning_count_total,
        "field_stats": csv_rows,
        "invoice_rows": invoice_rows,
    }


if __name__ == "__main__":
    evaluate()
