"""Day 15 – Human-in-the-loop approval queue router.

Routes invoices to `approval_queue.json` if ANY of these conditions hold:
  1. Missing required field(s)
  2. Invoice-level confidence score below threshold (default: 0.80)
  3. One or more GST/total/GSTIN validation errors
  4. Strict Pydantic `Invoice` schema validation failure

Successfully validated, high-confidence invoices are saved separately to
`approved_invoices.json` so the approval queue contains only flagged items.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from schema import ExtractedInvoiceRecord, InvoiceConfidence, ValidationResult

DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))


def evaluate_routing(
    record: ExtractedInvoiceRecord,
    validation: ValidationResult,
    confidence: InvoiceConfidence,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Tuple[bool, List[str], List[str], str]:
    """Return `(needs_review, reasons, fields_needing_review, priority)`."""
    reasons: List[str] = []
    fields_needing_review: set[str] = set()

    if confidence.missing_required_fields:
        reasons.append(
            f"Missing required field(s): {', '.join(confidence.missing_required_fields)}"
        )
        fields_needing_review.update(confidence.missing_required_fields)

    if not validation.is_valid:
        error_codes = sorted({err.code for err in validation.errors})
        reasons.append(
            f"Failed GST/total validation ({len(validation.errors)} error(s): {', '.join(error_codes)})"
        )
        fields_needing_review.update(validation.failed_fields)

    if confidence.overall_confidence < confidence_threshold:
        reasons.append(
            f"Low invoice confidence ({confidence.overall_confidence:.2f} < threshold {confidence_threshold:.2f})"
        )
        for fc in confidence.field_confidences:
            if fc.confidence < confidence_threshold:
                fields_needing_review.add(fc.field_name)

    if not record.schema_valid:
        reasons.append(
            f"Strict Pydantic schema validation failed ({len(record.schema_errors)} issue(s))"
        )

    needs_review = len(reasons) > 0
    if not needs_review:
        return False, [], [], "none"

    critical_codes = {
        "MISSING_REQUIRED_FIELD",
        "INVALID_GSTIN_FORMAT",
        "WRONG_TAX_TYPE_INTER_STATE",
        "WRONG_TAX_TYPE_INTRA_STATE",
        "GRAND_TOTAL_MISMATCH",
    }
    has_critical_error = any(e.code in critical_codes for e in validation.errors)
    if (
        confidence.missing_required_fields
        or len(validation.errors) >= 2
        or has_critical_error
        or confidence.overall_confidence < 0.65
    ):
        priority = "high"
    else:
        priority = "medium"

    return True, reasons, sorted(fields_needing_review), priority


def route_invoices(
    items: List[Tuple[ExtractedInvoiceRecord, ValidationResult, InvoiceConfidence]],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    queue_output_path: Path | None = None,
    approved_output_path: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split invoices into human approval queue vs auto-approved list."""
    timestamp = datetime.now(timezone.utc).isoformat()
    flagged: List[Dict[str, Any]] = []
    approved: List[Dict[str, Any]] = []

    for record, validation, confidence in items:
        needs_review, reasons, fields_needing_review, priority = evaluate_routing(
            record, validation, confidence, confidence_threshold=confidence_threshold
        )
        base_entry = {
            "invoice_id": record.invoice_id,
            "source_file": record.metadata.source_file,
            "extraction_method": record.metadata.extraction_method,
            "invoice_number": record.extracted_fields.get("invoice_number"),
            "supplier_name": record.extracted_fields.get("supplier_name"),
            "grand_total": record.extracted_fields.get("grand_total"),
            "transaction_type": validation.transaction_type,
            "overall_confidence": confidence.overall_confidence,
            "reliability_tier": confidence.reliability_tier,
            "validation_passed": validation.is_valid,
            "validation_error_count": len(validation.errors),
            "validation_warning_count": len(validation.warnings),
            "schema_valid": record.schema_valid,
        }

        if needs_review:
            flagged.append(
                {
                    **base_entry,
                    "status": "pending_human_review",
                    "priority": priority,
                    "reasons": reasons,
                    "fields_needing_review": fields_needing_review,
                    "validation_errors": [e.model_dump() for e in validation.errors],
                    "validation_warnings": [w.model_dump() for w in validation.warnings],
                    "schema_errors": record.schema_errors,
                }
            )
        else:
            approved.append(
                {
                    **base_entry,
                    "status": "auto_approved",
                    "validation_warnings": [w.model_dump() for w in validation.warnings],
                }
            )

    # Sort queue by priority (high first) then lowest confidence first
    priority_order = {"high": 0, "medium": 1, "none": 2}
    flagged.sort(key=lambda x: (priority_order.get(x["priority"], 2), x["overall_confidence"]))

    queue_payload: Dict[str, Any] = {
        "generated_at": timestamp,
        "confidence_threshold": confidence_threshold,
        "summary": {
            "total_invoices_processed": len(items),
            "flagged_for_human_review": len(flagged),
            "auto_approved_separate_count": len(approved),
            "high_priority_count": sum(1 for x in flagged if x["priority"] == "high"),
            "medium_priority_count": sum(1 for x in flagged if x["priority"] == "medium"),
        },
        "approval_queue": flagged,
    }

    approved_payload: Dict[str, Any] = {
        "generated_at": timestamp,
        "confidence_threshold": confidence_threshold,
        "summary": {
            "auto_approved_count": len(approved),
            "with_warnings_count": sum(1 for x in approved if x["validation_warning_count"] > 0),
        },
        "approved_invoices": approved,
    }

    if queue_output_path is not None:
        queue_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(queue_output_path, "w", encoding="utf-8") as f:
            json.dump(queue_payload, f, indent=2)

    if approved_output_path is not None:
        approved_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(approved_output_path, "w", encoding="utf-8") as f:
            json.dump(approved_payload, f, indent=2)

    return queue_payload, approved_payload
