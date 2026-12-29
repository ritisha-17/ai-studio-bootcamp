"""Day 15 – Field-level and invoice-level confidence scoring.

Scoring principle:
  - Never blindly trust a model's own reported confidence score.
  - Combine three independent signals:
      1. Weighted Field Reliability (65%): OCR/extraction confidence penalized
         directly by field-level validation errors and warnings.
      2. Required Field Completeness (15%): fraction of required fields present.
      3. Validation Pass Rate (20%): checks_passed / checks_run minus explicit
         penalties for errors (-0.08 each) and warnings (-0.02 each).
  - Safety caps prevent defective invoices from scoring as high-confidence:
      - Any missing required field caps overall confidence at 0.69.
      - Any validation error caps overall confidence at 0.72.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from schema import (
    FieldConfidence,
    InvoiceConfidence,
    REQUIRED_INVOICE_FIELDS,
    ValidationResult,
)

TRACKED_FIELDS: Dict[str, float] = {
    "invoice_number": 1.5,
    "invoice_date": 1.2,
    "supplier_name": 1.0,
    "supplier_gstin": 1.6,
    "customer_name": 1.0,
    "place_of_supply": 0.9,
    "line_items": 1.5,
    "taxable_value": 1.5,
    "gst_rate": 1.1,
    "cgst": 1.0,
    "sgst": 1.0,
    "igst": 1.0,
    "grand_total": 1.6,
}


def _is_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    if isinstance(value, list) and len(value) == 0:
        return False
    return True


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _tier(score: float) -> str:
    if score >= 0.85:
        return "high"
    if score >= 0.70:
        return "medium"
    return "low"


def _field_matches_issue(field_name: str, issue_field: str) -> bool:
    if issue_field == field_name:
        return True
    if field_name == "line_items" and issue_field.startswith("line_items["):
        return True
    return False


def score_invoice(
    invoice_id: str,
    extracted_fields: Dict[str, Any],
    field_raw_confidences: Dict[str, float],
    validation: ValidationResult,
    *,
    mean_ocr_confidence: Optional[float] = None,
    model_self_confidence: Optional[float] = None,
) -> InvoiceConfidence:
    """Compute transparent field-level and invoice-level confidence scores."""
    field_confidences: List[FieldConfidence] = []
    missing_required: List[str] = []

    weighted_sum = 0.0
    total_weight = 0.0

    for field_name, weight in TRACKED_FIELDS.items():
        val = extracted_fields.get(field_name)
        present = _is_present(val)
        is_required = field_name in REQUIRED_INVOICE_FIELDS

        if not present:
            if is_required:
                missing_required.append(field_name)
                fc = FieldConfidence(
                    field_name=field_name,
                    value_present=False,
                    extraction_confidence=0.0,
                    validation_penalty=1.0,
                    confidence=0.0,
                    status="low",
                    notes="Required field is missing.",
                )
                field_confidences.append(fc)
                total_weight += weight
                continue
            # Optional field absent (e.g., place_of_supply) — don't falsely treat as zero if inferred
            raw_conf = 0.50
            penalty = 0.25
            final_conf = round(_clamp(raw_conf * (1.0 - penalty)), 4)
            field_confidences.append(
                FieldConfidence(
                    field_name=field_name,
                    value_present=False,
                    extraction_confidence=raw_conf,
                    validation_penalty=penalty,
                    confidence=final_conf,
                    status=_tier(final_conf),  # type: ignore[arg-type]
                    notes="Optional field not extracted.",
                )
            )
            weighted_sum += final_conf * weight
            total_weight += weight
            continue

        # Base extraction confidence: prefer actual OCR/extractor score for this field,
        # falling back to overall OCR mean (slightly discounted) or conservative 0.75.
        if field_name in field_raw_confidences:
            raw_conf = _clamp(float(field_raw_confidences[field_name]))
        elif mean_ocr_confidence is not None:
            raw_conf = _clamp(float(mean_ocr_confidence) * 0.92)
        else:
            raw_conf = 0.75

        # Do NOT let model self-confidence artificially inflate low OCR evidence.
        field_errors = [e for e in validation.errors if _field_matches_issue(field_name, e.field)]
        field_warnings = [w for w in validation.warnings if _field_matches_issue(field_name, w.field)]

        penalty = 0.0
        notes_parts: List[str] = []
        if field_errors:
            penalty = min(0.85, 0.50 + 0.15 * (len(field_errors) - 1))
            notes_parts.append(f"{len(field_errors)} validation error(s): {', '.join(e.code for e in field_errors)}")
        elif field_warnings:
            penalty = min(0.25, 0.08 * len(field_warnings))
            notes_parts.append(f"{len(field_warnings)} warning(s): {', '.join(w.code for w in field_warnings)}")
        else:
            notes_parts.append("Extracted and passed validation.")

        final_conf = round(_clamp(raw_conf * (1.0 - penalty)), 4)
        field_confidences.append(
            FieldConfidence(
                field_name=field_name,
                value_present=True,
                extraction_confidence=round(raw_conf, 4),
                validation_penalty=round(penalty, 4),
                confidence=final_conf,
                status=_tier(final_conf),  # type: ignore[arg-type]
                notes="; ".join(notes_parts),
            )
        )
        weighted_sum += final_conf * weight
        total_weight += weight

    weighted_field_score = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    completeness_score = 1.0 - (len(missing_required) / len(REQUIRED_INVOICE_FIELDS))

    if validation.checks_run > 0:
        base_val = validation.checks_passed / validation.checks_run
    else:
        base_val = 0.0
    validation_score = _clamp(base_val - 0.08 * len(validation.errors) - 0.02 * len(validation.warnings))

    raw_overall = (0.65 * weighted_field_score) + (0.15 * completeness_score) + (0.20 * validation_score)
    overall = _clamp(raw_overall)

    cap_applied = None
    if missing_required and overall > 0.69:
        overall = 0.69
        cap_applied = "missing_required_field_cap_0.69"
    elif validation.errors and overall > 0.72:
        overall = 0.72
        cap_applied = "validation_error_cap_0.72"

    overall = round(overall, 4)

    gap: Optional[float] = None
    if model_self_confidence is not None:
        gap = round(float(model_self_confidence) - overall, 4)

    breakdown = {
        "weighted_field_score": round(weighted_field_score, 4),
        "completeness_score": round(completeness_score, 4),
        "validation_score": round(validation_score, 4),
        "raw_overall_before_cap": round(raw_overall, 4),
        "final_overall_confidence": overall,
    }

    return InvoiceConfidence(
        invoice_id=invoice_id,
        overall_confidence=overall,
        reliability_tier=_tier(overall),  # type: ignore[arg-type]
        field_confidences=field_confidences,
        missing_required_fields=missing_required,
        validation_error_count=len(validation.errors),
        validation_warning_count=len(validation.warnings),
        model_self_confidence=model_self_confidence,
        model_self_confidence_gap=gap,
        cap_reason=cap_applied,
        scoring_breakdown=breakdown,
    )
