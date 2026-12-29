"""Day 15 – Automatic GST and arithmetic invoice validator.

Validates extracted invoice dictionaries against Indian GST rules:
  - Required field presence and valid date/GSTIN format
  - Line item math: Quantity × Unit Price = Taxable Value
  - Line item GST: CGST + SGST (intra-state) or IGST (inter-state)
  - Line item total: Taxable Value + applicable GST = Line Total
  - Sum of line items taxable values = Invoice Taxable Value
  - Sum of line items taxes = Invoice CGST / SGST / IGST
  - Invoice total: Taxable Value + CGST + SGST + IGST (+ round_off) = Grand Total
  - Graceful rounding tolerance (exact <= ₹0.01; warning <= ₹1.00; error > ₹1.00)
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from schema import (
    INDIAN_STATE_CODES,
    REQUIRED_INVOICE_FIELDS,
    VALID_GST_SLABS,
    ValidationIssue,
    ValidationResult,
    is_valid_gstin_checksum,
    is_valid_gstin_format,
)

EXACT_TOLERANCE = 0.01
ROUNDING_WARNING_TOLERANCE = 1.00


def _to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("₹", "").replace("Rs.", "").replace("INR", "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, list) and len(value) == 0:
        return True
    return False


def _detect_transaction_type(fields: Dict[str, Any]) -> Tuple[str, Optional[str], Optional[str]]:
    """Determine intra-state vs inter-state using supplier GSTIN and place of supply."""
    sup_gstin = str(fields.get("supplier_gstin") or "").strip().upper()
    cust_gstin = str(fields.get("customer_gstin") or "").strip().upper()

    sup_code = str(fields.get("supplier_state_code") or "").strip().zfill(2) if fields.get("supplier_state_code") else None
    if not sup_code and len(sup_gstin) >= 2 and sup_gstin[:2].isdigit():
        sup_code = sup_gstin[:2]

    pos_code = str(fields.get("place_of_supply_code") or "").strip().zfill(2) if fields.get("place_of_supply_code") else None
    if not pos_code and len(cust_gstin) >= 2 and cust_gstin[:2].isdigit():
        pos_code = cust_gstin[:2]
    if not pos_code:
        pos_name = str(fields.get("place_of_supply") or "").strip().lower()
        if pos_name:
            for code, state_name in INDIAN_STATE_CODES.items():
                if state_name.lower() == pos_name or state_name.lower() in pos_name:
                    pos_code = code
                    break

    if sup_code and pos_code:
        return ("inter-state" if sup_code != pos_code else "intra-state"), sup_code, pos_code

    # Fallback inference from reported taxes when supply state is unreadable
    cgst = _to_float(fields.get("cgst")) or 0.0
    sgst = _to_float(fields.get("sgst")) or 0.0
    igst = _to_float(fields.get("igst")) or 0.0
    if igst > 0 and cgst == 0 and sgst == 0:
        return "inter-state", sup_code, pos_code
    if (cgst > 0 or sgst > 0) and igst == 0:
        return "intra-state", sup_code, pos_code
    return "unknown", sup_code, pos_code


def _check_amount(
    *,
    checks_run: List[int],
    checks_passed: List[int],
    errors: List[ValidationIssue],
    warnings: List[ValidationIssue],
    failed_fields: set[str],
    code: str,
    field: str,
    expected: float,
    actual: float,
    label: str,
    exact_tol: float = EXACT_TOLERANCE,
    rounding_tol: float = ROUNDING_WARNING_TOLERANCE,
) -> None:
    checks_run[0] += 1
    diff = round(actual - expected, 2)
    abs_diff = abs(diff)
    if abs_diff <= exact_tol:
        checks_passed[0] += 1
    elif abs_diff <= rounding_tol:
        checks_passed[0] += 1
        warnings.append(
            ValidationIssue(
                code=f"{code}_ROUNDING",
                severity="warning",
                field=field,
                message=f"{label}: minor rounding difference of Rs.{abs_diff:.2f} (within Rs.{rounding_tol:.2f} tolerance).",
                expected=round(expected, 2),
                actual=round(actual, 2),
                difference=diff,
            )
        )
    else:
        failed_fields.add(field)
        errors.append(
            ValidationIssue(
                code=code,
                severity="error",
                field=field,
                message=f"{label}: expected {expected:.2f}, got {actual:.2f} (diff {diff:+.2f}).",
                expected=round(expected, 2),
                actual=round(actual, 2),
                difference=diff,
            )
        )


def validate_invoice(
    invoice_id: str,
    fields: Dict[str, Any],
    *,
    exact_tolerance: float = EXACT_TOLERANCE,
    rounding_tolerance: float = ROUNDING_WARNING_TOLERANCE,
    verify_gstin_checksum: bool = True,
) -> ValidationResult:
    """Run all GST and arithmetic validation checks on an extracted invoice."""
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []
    failed_fields: set[str] = set()
    checks_run = [0]
    checks_passed = [0]

    # 1. Required fields check
    for req_field in REQUIRED_INVOICE_FIELDS:
        checks_run[0] += 1
        if _is_missing(fields.get(req_field)):
            failed_fields.add(req_field)
            errors.append(
                ValidationIssue(
                    code="MISSING_REQUIRED_FIELD",
                    severity="error",
                    field=req_field,
                    message=f"Required field '{req_field}' is missing or empty.",
                )
            )
        else:
            checks_passed[0] += 1

    # 2. Invoice date format & sanity
    raw_date = fields.get("invoice_date")
    if not _is_missing(raw_date):
        checks_run[0] += 1
        try:
            parsed_date = raw_date if isinstance(raw_date, date) else date.fromisoformat(str(raw_date).strip())
            checks_passed[0] += 1
            if parsed_date > date.today():
                warnings.append(
                    ValidationIssue(
                        code="FUTURE_INVOICE_DATE",
                        severity="warning",
                        field="invoice_date",
                        message=f"Invoice date {parsed_date.isoformat()} is in the future.",
                        actual=parsed_date.isoformat(),
                    )
                )
        except ValueError:
            failed_fields.add("invoice_date")
            errors.append(
                ValidationIssue(
                    code="INVALID_DATE_FORMAT",
                    severity="error",
                    field="invoice_date",
                    message=f"Invoice date '{raw_date}' is not valid ISO YYYY-MM-DD.",
                    actual=str(raw_date),
                )
            )

    # 3. Supplier GSTIN format & checksum
    sup_gstin = fields.get("supplier_gstin")
    if not _is_missing(sup_gstin):
        sup_gstin_str = str(sup_gstin).strip().upper()
        checks_run[0] += 1
        if not is_valid_gstin_format(sup_gstin_str):
            failed_fields.add("supplier_gstin")
            errors.append(
                ValidationIssue(
                    code="INVALID_GSTIN_FORMAT",
                    severity="error",
                    field="supplier_gstin",
                    message=f"Supplier GSTIN '{sup_gstin_str}' does not match valid 15-character GSTIN format/state code.",
                    actual=sup_gstin_str,
                )
            )
        else:
            checks_passed[0] += 1
            if verify_gstin_checksum:
                checks_run[0] += 1
                if not is_valid_gstin_checksum(sup_gstin_str):
                    warnings.append(
                        ValidationIssue(
                            code="GSTIN_CHECKSUM_MISMATCH",
                            severity="warning",
                            field="supplier_gstin",
                            message=f"Supplier GSTIN '{sup_gstin_str}' failed modulo-36 checksum verification.",
                            actual=sup_gstin_str,
                        )
                    )
                else:
                    checks_passed[0] += 1

    # 4. Customer GSTIN format (optional field)
    cust_gstin = fields.get("customer_gstin")
    if not _is_missing(cust_gstin):
        cust_gstin_str = str(cust_gstin).strip().upper()
        checks_run[0] += 1
        if not is_valid_gstin_format(cust_gstin_str):
            failed_fields.add("customer_gstin")
            errors.append(
                ValidationIssue(
                    code="INVALID_CUSTOMER_GSTIN_FORMAT",
                    severity="error",
                    field="customer_gstin",
                    message=f"Customer GSTIN '{cust_gstin_str}' does not match valid 15-character GSTIN format.",
                    actual=cust_gstin_str,
                )
            )
        else:
            checks_passed[0] += 1

    # 5. Detect transaction type (intra-state vs inter-state)
    tx_type, sup_code, pos_code = _detect_transaction_type(fields)

    # 6. Validate non-negative invoice totals & parse numbers
    taxable_value = _to_float(fields.get("taxable_value"))
    gst_rate = _to_float(fields.get("gst_rate"))
    cgst = _to_float(fields.get("cgst")) or 0.0
    sgst = _to_float(fields.get("sgst")) or 0.0
    igst = _to_float(fields.get("igst")) or 0.0
    round_off = _to_float(fields.get("round_off")) or 0.0
    grand_total = _to_float(fields.get("grand_total"))

    for fld_name, val in [
        ("taxable_value", taxable_value),
        ("cgst", cgst),
        ("sgst", sgst),
        ("igst", igst),
        ("grand_total", grand_total),
    ]:
        if val is not None and val < 0:
            failed_fields.add(fld_name)
            errors.append(
                ValidationIssue(
                    code="NEGATIVE_AMOUNT",
                    severity="error",
                    field=fld_name,
                    message=f"Field '{fld_name}' cannot be negative (got {val:.2f}).",
                    actual=val,
                )
            )

    if gst_rate is not None:
        checks_run[0] += 1
        if gst_rate < 0 or gst_rate > 100:
            failed_fields.add("gst_rate")
            errors.append(
                ValidationIssue(
                    code="INVALID_GST_RATE",
                    severity="error",
                    field="gst_rate",
                    message=f"GST rate {gst_rate}% is outside valid bounds [0, 100].",
                    actual=gst_rate,
                )
            )
        else:
            checks_passed[0] += 1
            if not any(abs(gst_rate - slab) < 0.01 for slab in VALID_GST_SLABS):
                warnings.append(
                    ValidationIssue(
                        code="NON_STANDARD_GST_SLAB",
                        severity="warning",
                        field="gst_rate",
                        message=f"GST rate {gst_rate}% is not a standard Indian GST slab {VALID_GST_SLABS}.",
                        actual=gst_rate,
                    )
                )

    # 7. Line item validation
    line_items = fields.get("line_items")
    line_taxable_sum = 0.0
    line_cgst_sum = 0.0
    line_sgst_sum = 0.0
    line_igst_sum = 0.0
    has_complete_line_taxable = False
    has_complete_line_taxes = False
    line_rates: set[float] = set()

    if isinstance(line_items, list) and len(line_items) > 0:
        has_complete_line_taxable = True
        has_complete_line_taxes = True

        for idx, item in enumerate(line_items, start=1):
            prefix = f"line_items[{idx - 1}]"
            qty = _to_float(item.get("quantity"))
            unit_price = _to_float(item.get("unit_price"))
            l_taxable = _to_float(item.get("taxable_value"))
            l_rate = _to_float(item.get("gst_rate"))
            if l_rate is None:
                l_rate = gst_rate
            l_cgst = _to_float(item.get("cgst"))
            l_sgst = _to_float(item.get("sgst"))
            l_igst = _to_float(item.get("igst"))
            l_total = _to_float(item.get("line_total"))

            if l_rate is not None:
                line_rates.add(round(l_rate, 2))
                if not any(abs(l_rate - slab) < 0.01 for slab in VALID_GST_SLABS):
                    warnings.append(
                        ValidationIssue(
                            code="LINE_NON_STANDARD_GST_SLAB",
                            severity="warning",
                            field=f"{prefix}.gst_rate",
                            message=f"Line {idx} GST rate {l_rate}% is not a standard Indian GST slab.",
                            actual=l_rate,
                        )
                    )

            # Quantity × Unit Price = Line Taxable Value
            if qty is not None and unit_price is not None and l_taxable is not None:
                expected_line_taxable = round(qty * unit_price, 2)
                _check_amount(
                    checks_run=checks_run,
                    checks_passed=checks_passed,
                    errors=errors,
                    warnings=warnings,
                    failed_fields=failed_fields,
                    code="LINE_QTY_PRICE_MISMATCH",
                    field=f"{prefix}.taxable_value",
                    expected=expected_line_taxable,
                    actual=l_taxable,
                    label=f"Line {idx} (Qty {qty} × Unit Price {unit_price:.2f})",
                    exact_tol=exact_tolerance,
                    rounding_tol=rounding_tolerance,
                )
            elif qty is None or unit_price is None or l_taxable is None:
                has_complete_line_taxable = False
                failed_fields.add("line_items")
                errors.append(
                    ValidationIssue(
                        code="LINE_MISSING_NUMERIC",
                        severity="error",
                        field=prefix,
                        message=f"Line {idx} is missing quantity, unit_price, or taxable_value.",
                    )
                )

            if l_taxable is not None:
                line_taxable_sum += l_taxable
            else:
                has_complete_line_taxable = False

            # Line-level tax breakdown (only if explicitly provided on line item)
            if l_cgst is not None or l_sgst is not None or l_igst is not None:
                lc = l_cgst or 0.0
                ls = l_sgst or 0.0
                li = l_igst or 0.0
                line_cgst_sum += lc
                line_sgst_sum += ls
                line_igst_sum += li

                if l_taxable is not None and l_rate is not None:
                    if tx_type == "intra-state":
                        half_tax = round(l_taxable * (l_rate / 200.0), 2)
                        _check_amount(
                            checks_run=checks_run,
                            checks_passed=checks_passed,
                            errors=errors,
                            warnings=warnings,
                            failed_fields=failed_fields,
                            code="LINE_CGST_MISMATCH",
                            field=f"{prefix}.cgst",
                            expected=half_tax,
                            actual=lc,
                            label=f"Line {idx} CGST ({l_rate / 2:.2f}%)",
                            exact_tol=exact_tolerance,
                            rounding_tol=rounding_tolerance,
                        )
                        _check_amount(
                            checks_run=checks_run,
                            checks_passed=checks_passed,
                            errors=errors,
                            warnings=warnings,
                            failed_fields=failed_fields,
                            code="LINE_SGST_MISMATCH",
                            field=f"{prefix}.sgst",
                            expected=half_tax,
                            actual=ls,
                            label=f"Line {idx} SGST ({l_rate / 2:.2f}%)",
                            exact_tol=exact_tolerance,
                            rounding_tol=rounding_tolerance,
                        )
                        if li > exact_tolerance:
                            failed_fields.add(f"{prefix}.igst")
                            errors.append(
                                ValidationIssue(
                                    code="LINE_UNEXPECTED_IGST",
                                    severity="error",
                                    field=f"{prefix}.igst",
                                    message=f"Line {idx}: intra-state supply should not charge IGST (got {li:.2f}).",
                                    expected=0.0,
                                    actual=li,
                                    difference=li,
                                )
                            )
                    elif tx_type == "inter-state":
                        full_tax = round(l_taxable * (l_rate / 100.0), 2)
                        _check_amount(
                            checks_run=checks_run,
                            checks_passed=checks_passed,
                            errors=errors,
                            warnings=warnings,
                            failed_fields=failed_fields,
                            code="LINE_IGST_MISMATCH",
                            field=f"{prefix}.igst",
                            expected=full_tax,
                            actual=li,
                            label=f"Line {idx} IGST ({l_rate:.2f}%)",
                            exact_tol=exact_tolerance,
                            rounding_tol=rounding_tolerance,
                        )
                        if lc > exact_tolerance or ls > exact_tolerance:
                            failed_fields.add(f"{prefix}.cgst")
                            errors.append(
                                ValidationIssue(
                                    code="LINE_UNEXPECTED_CGST_SGST",
                                    severity="error",
                                    field=prefix,
                                    message=f"Line {idx}: inter-state supply should charge IGST, not CGST ({lc:.2f}) / SGST ({ls:.2f}).",
                                    expected=0.0,
                                    actual=round(lc + ls, 2),
                                    difference=round(lc + ls, 2),
                                )
                            )

                if l_taxable is not None and l_total is not None:
                    _check_amount(
                        checks_run=checks_run,
                        checks_passed=checks_passed,
                        errors=errors,
                        warnings=warnings,
                        failed_fields=failed_fields,
                        code="LINE_TOTAL_MISMATCH",
                        field=f"{prefix}.line_total",
                        expected=round(l_taxable + lc + ls + li, 2),
                        actual=l_total,
                        label=f"Line {idx} Total (Taxable + GST)",
                        exact_tol=exact_tolerance,
                        rounding_tol=rounding_tolerance,
                    )
            else:
                has_complete_line_taxes = False
                # Even without explicit line tax columns, check line_total against qty*price*(1+rate) or qty*price
                if l_taxable is not None and l_total is not None:
                    if l_rate is not None:
                        expected_with_tax = round(l_taxable * (1.0 + l_rate / 100.0), 2)
                        if abs(l_total - expected_with_tax) <= rounding_tolerance:
                            checks_run[0] += 1
                            checks_passed[0] += 1
                        elif abs(l_total - l_taxable) <= rounding_tolerance:
                            checks_run[0] += 1
                            checks_passed[0] += 1
                        else:
                            _check_amount(
                                checks_run=checks_run,
                                checks_passed=checks_passed,
                                errors=errors,
                                warnings=warnings,
                                failed_fields=failed_fields,
                                code="LINE_TOTAL_MISMATCH",
                                field=f"{prefix}.line_total",
                                expected=expected_with_tax,
                                actual=l_total,
                                label=f"Line {idx} Total",
                                exact_tol=exact_tolerance,
                                rounding_tol=rounding_tolerance,
                            )

        # Sum of line items = Invoice Taxable Value
        if has_complete_line_taxable and taxable_value is not None:
            _check_amount(
                checks_run=checks_run,
                checks_passed=checks_passed,
                errors=errors,
                warnings=warnings,
                failed_fields=failed_fields,
                code="TAXABLE_SUM_MISMATCH",
                field="taxable_value",
                expected=round(line_taxable_sum, 2),
                actual=taxable_value,
                label="Sum of line items vs Invoice Taxable Value",
                exact_tol=exact_tolerance,
                rounding_tol=rounding_tolerance,
            )

    # 8. Invoice-level GST tax-type and rate validation
    if taxable_value is not None:
        if has_complete_line_taxes and len(line_items or []) > 0:
            expected_cgst = round(line_cgst_sum, 2)
            expected_sgst = round(line_sgst_sum, 2)
            expected_igst = round(line_igst_sum, 2)
            # Also check invoice header against single-rate formula if uniform slab
            if len(line_rates) == 1 and gst_rate is not None:
                single_rate = next(iter(line_rates))
                if tx_type == "intra-state":
                    expected_cgst = round(taxable_value * (single_rate / 200.0), 2)
                    expected_sgst = round(taxable_value * (single_rate / 200.0), 2)
                    expected_igst = 0.0
                elif tx_type == "inter-state":
                    expected_cgst = 0.0
                    expected_sgst = 0.0
                    expected_igst = round(taxable_value * (single_rate / 100.0), 2)
        elif gst_rate is not None:
            if tx_type == "intra-state":
                expected_cgst = round(taxable_value * (gst_rate / 200.0), 2)
                expected_sgst = round(taxable_value * (gst_rate / 200.0), 2)
                expected_igst = 0.0
            elif tx_type == "inter-state":
                expected_cgst = 0.0
                expected_sgst = 0.0
                expected_igst = round(taxable_value * (gst_rate / 100.0), 2)
            else:
                expected_cgst = None  # type: ignore[assignment]
                expected_sgst = None  # type: ignore[assignment]
                expected_igst = None  # type: ignore[assignment]
        else:
            expected_cgst = None  # type: ignore[assignment]
            expected_sgst = None  # type: ignore[assignment]
            expected_igst = None  # type: ignore[assignment]

        if tx_type == "intra-state":
            if expected_cgst is not None:
                _check_amount(
                    checks_run=checks_run,
                    checks_passed=checks_passed,
                    errors=errors,
                    warnings=warnings,
                    failed_fields=failed_fields,
                    code="CGST_MISMATCH",
                    field="cgst",
                    expected=expected_cgst,
                    actual=cgst,
                    label=f"Intra-state CGST (supplier={sup_code}, supply={pos_code})",
                    exact_tol=exact_tolerance,
                    rounding_tol=rounding_tolerance,
                )
                _check_amount(
                    checks_run=checks_run,
                    checks_passed=checks_passed,
                    errors=errors,
                    warnings=warnings,
                    failed_fields=failed_fields,
                    code="SGST_MISMATCH",
                    field="sgst",
                    expected=expected_sgst,
                    actual=sgst,
                    label=f"Intra-state SGST (supplier={sup_code}, supply={pos_code})",
                    exact_tol=exact_tolerance,
                    rounding_tol=rounding_tolerance,
                )
            checks_run[0] += 1
            if igst > exact_tolerance:
                failed_fields.add("igst")
                errors.append(
                    ValidationIssue(
                        code="WRONG_TAX_TYPE_INTRA_STATE",
                        severity="error",
                        field="igst",
                        message=f"Intra-state transaction ({sup_code} -> {pos_code}) must use CGST+SGST, not IGST ({igst:.2f}).",
                        expected=0.0,
                        actual=igst,
                        difference=igst,
                    )
                )
            else:
                checks_passed[0] += 1

        elif tx_type == "inter-state":
            if expected_igst is not None:
                _check_amount(
                    checks_run=checks_run,
                    checks_passed=checks_passed,
                    errors=errors,
                    warnings=warnings,
                    failed_fields=failed_fields,
                    code="IGST_MISMATCH",
                    field="igst",
                    expected=expected_igst,
                    actual=igst,
                    label=f"Inter-state IGST (supplier={sup_code}, supply={pos_code})",
                    exact_tol=exact_tolerance,
                    rounding_tol=rounding_tolerance,
                )
            checks_run[0] += 1
            if cgst > exact_tolerance or sgst > exact_tolerance:
                failed_fields.add("cgst")
                failed_fields.add("sgst")
                errors.append(
                    ValidationIssue(
                        code="WRONG_TAX_TYPE_INTER_STATE",
                        severity="error",
                        field="cgst",
                        message=(
                            f"Inter-state transaction ({sup_code} -> {pos_code}) must use IGST, "
                            f"not CGST ({cgst:.2f}) + SGST ({sgst:.2f})."
                        ),
                        expected=0.0,
                        actual=round(cgst + sgst, 2),
                        difference=round(cgst + sgst, 2),
                    )
                )
            else:
                checks_passed[0] += 1
        else:
            warnings.append(
                ValidationIssue(
                    code="UNKNOWN_TRANSACTION_TYPE",
                    severity="warning",
                    field="place_of_supply",
                    message="Could not determine intra-state vs inter-state supply type from GSTIN/place of supply.",
                )
            )

    # 9. Grand Total = Taxable Value + CGST + SGST + IGST (+ round_off)
    if taxable_value is not None and grand_total is not None:
        total_gst = cgst + sgst + igst
        expected_no_roundoff = round(taxable_value + total_gst, 2)
        expected_with_roundoff = round(expected_no_roundoff + round_off, 2)

        if abs(round_off) > rounding_tolerance:
            warnings.append(
                ValidationIssue(
                    code="LARGE_ROUND_OFF",
                    severity="warning",
                    field="round_off",
                    message=f"Declared round-off adjustment of Rs.{round_off:+.2f} exceeds normal Rs.{rounding_tolerance:.2f} range.",
                    actual=round_off,
                )
            )

        _check_amount(
            checks_run=checks_run,
            checks_passed=checks_passed,
            errors=errors,
            warnings=warnings,
            failed_fields=failed_fields,
            code="GRAND_TOTAL_MISMATCH",
            field="grand_total",
            expected=expected_with_roundoff,
            actual=grand_total,
            label="Taxable Value + GST + Round-Off vs Grand Total",
            exact_tol=exact_tolerance,
            rounding_tol=rounding_tolerance,
        )

    is_valid = len(errors) == 0
    return ValidationResult(
        invoice_id=invoice_id,
        is_valid=is_valid,
        transaction_type=tx_type,  # type: ignore[arg-type]
        checks_run=checks_run[0],
        checks_passed=checks_passed[0],
        errors=errors,
        warnings=warnings,
        failed_fields=sorted(failed_fields),
    )


if __name__ == "__main__":
    import json
    from pathlib import Path

    extracted_dir = Path(__file__).resolve().parent / "extracted"
    if not extracted_dir.exists():
        print(f"No extracted directory found at {extracted_dir}. Run extract.py first.")
    else:
        for json_file in sorted(extracted_dir.glob("*.json")):
            data = json.loads(json_file.read_text(encoding="utf-8"))
            res = validate_invoice(data["invoice_id"], data["extracted_fields"])
            status = "PASS" if res.is_valid else "FAIL"
            print(
                f"{res.invoice_id}: {status} ({res.transaction_type}) | "
                f"checks={res.checks_passed}/{res.checks_run} | "
                f"errors={len(res.errors)} warnings={len(res.warnings)}"
            )
