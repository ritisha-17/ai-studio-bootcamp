"""Day 15 – Invoice Pydantic schema, GSTIN validation helpers, and JSON Schema export.

Reuses Pydantic v2 conventions from `day5/schema.py` and `day13/app/schemas.py`.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

# Standard Indian GSTIN format:
#   2 digits (state code) + 5 uppercase letters (PAN alpha) + 4 digits (PAN num)
#   + 1 uppercase letter (PAN check) + 1 alphanumeric [1-9A-Z] (entity code)
#   + 'Z' (default) + 1 alphanumeric (checksum)
GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

VALID_GST_SLABS = (0.0, 0.25, 3.0, 5.0, 12.0, 18.0, 28.0)

INDIAN_STATE_CODES: Dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman and Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
}

REQUIRED_INVOICE_FIELDS: List[str] = [
    "invoice_number",
    "invoice_date",
    "supplier_name",
    "supplier_gstin",
    "customer_name",
    "line_items",
    "taxable_value",
    "gst_rate",
    "grand_total",
]


def compute_gstin_checksum(gstin_first_14: str) -> str:
    """Compute the standard modulo-36 weighted checksum character for a GSTIN."""
    s = gstin_first_14.strip().upper()
    if len(s) != 14:
        raise ValueError("Expected exactly 14 characters to compute GSTIN checksum.")
    total = 0
    for idx, ch in enumerate(s):
        code_point = _GSTIN_CHARS.index(ch)
        factor = 2 if idx % 2 == 1 else 1
        product = code_point * factor
        total += (product // 36) + (product % 36)
    remainder = total % 36
    check_code = (36 - remainder) % 36
    return _GSTIN_CHARS[check_code]


def is_valid_gstin_format(gstin: Optional[str]) -> bool:
    """Return True if string matches the 15-character Indian GSTIN regex and state code."""
    if not gstin:
        return False
    cleaned = gstin.strip().upper()
    if not GSTIN_PATTERN.match(cleaned):
        return False
    return cleaned[:2] in INDIAN_STATE_CODES


def is_valid_gstin_checksum(gstin: Optional[str]) -> bool:
    """Return True if GSTIN matches format and passes the modulo-36 checksum."""
    if not is_valid_gstin_format(gstin):
        return False
    cleaned = gstin.strip().upper()  # type: ignore[union-attr]
    try:
        return compute_gstin_checksum(cleaned[:14]) == cleaned[14]
    except ValueError:
        return False


def get_state_from_gstin(gstin: Optional[str]) -> Optional[str]:
    """Extract the Indian state/UT name from the first two digits of a GSTIN."""
    if not gstin:
        return None
    cleaned = gstin.strip().upper()
    if len(cleaned) >= 2 and cleaned[:2] in INDIAN_STATE_CODES:
        return INDIAN_STATE_CODES[cleaned[:2]]
    return None


def make_synthetic_gstin(state_code: str, pan_10: str, entity_code: str = "1") -> str:
    """Build a syntactically valid synthetic GSTIN with a valid modulo-36 checksum."""
    prefix = f"{state_code.zfill(2)}{pan_10.upper()}{entity_code.upper()}Z"
    return prefix + compute_gstin_checksum(prefix)


class LineItem(BaseModel):
    """Structured line item belonging to a GST invoice."""

    model_config = ConfigDict(str_strip_whitespace=True)

    description: str = Field(..., min_length=1, description="Item or service description.")
    hsn_sac: Optional[str] = Field(default=None, description="HSN or SAC tariff code.")
    quantity: float = Field(..., gt=0, description="Quantity billed (must be > 0).")
    unit_price: float = Field(..., ge=0, description="Price per unit before GST (INR).")
    taxable_value: float = Field(..., ge=0, description="Line taxable amount (Qty × Unit Price).")
    gst_rate: float = Field(..., ge=0, le=100, description="Applicable GST percentage (e.g. 5, 12, 18, 28).")
    cgst: float = Field(default=0.0, ge=0, description="Central GST amount for intra-state supply.")
    sgst: float = Field(default=0.0, ge=0, description="State GST amount for intra-state supply.")
    igst: float = Field(default=0.0, ge=0, description="Integrated GST amount for inter-state supply.")
    line_total: float = Field(..., ge=0, description="Total line value including applicable GST.")


class Invoice(BaseModel):
    """Strict structured schema for an extracted Indian GST tax invoice."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "examples": [
                {
                    "invoice_number": "INV-2026-001",
                    "invoice_date": "2026-10-12",
                    "supplier_name": "Kaveri Office Supplies Pvt. Ltd.",
                    "supplier_gstin": "29AAACK1024A1Z5",
                    "customer_name": "Deccan Tech Park LLP",
                    "place_of_supply": "Karnataka",
                    "place_of_supply_code": "29",
                    "currency": "INR",
                    "line_items": [
                        {
                            "description": "A4 Copier Paper (75 GSM, 5 Reams)",
                            "hsn_sac": "4802",
                            "quantity": 10,
                            "unit_price": 1200.0,
                            "taxable_value": 12000.0,
                            "gst_rate": 12.0,
                            "cgst": 720.0,
                            "sgst": 720.0,
                            "igst": 0.0,
                            "line_total": 13440.0,
                        }
                    ],
                    "taxable_value": 12000.0,
                    "gst_rate": 12.0,
                    "cgst": 720.0,
                    "sgst": 720.0,
                    "igst": 0.0,
                    "round_off": 0.0,
                    "grand_total": 13440.0,
                }
            ]
        },
    )

    invoice_number: str = Field(..., min_length=1, max_length=64, description="Unique invoice identifier.")
    invoice_date: date = Field(..., description="Invoice issue date in ISO YYYY-MM-DD format.")
    supplier_name: str = Field(..., min_length=1, description="Legal name of the supplier/vendor.")
    supplier_gstin: str = Field(..., description="15-character supplier Indian GSTIN.")
    supplier_state: Optional[str] = Field(default=None, description="Supplier state derived from GSTIN.")
    supplier_state_code: Optional[str] = Field(default=None, description="2-digit GST state code of supplier.")
    customer_name: str = Field(..., min_length=1, description="Legal name of the billed customer.")
    customer_gstin: Optional[str] = Field(default=None, description="Optional 15-character customer GSTIN.")
    place_of_supply: Optional[str] = Field(default=None, description="Destination state/UT for GST.")
    place_of_supply_code: Optional[str] = Field(default=None, description="2-digit GST state code of supply.")
    currency: str = Field(default="INR", min_length=3, max_length=3, description="ISO 4217 currency code.")
    line_items: List[LineItem] = Field(..., min_length=1, description="Billed invoice line items.")
    taxable_value: float = Field(..., ge=0, description="Total taxable value before GST.")
    gst_rate: float = Field(..., ge=0, le=100, description="Headline GST rate (%) or dominant rate for multi-slab invoices.")
    cgst: float = Field(default=0.0, ge=0, description="Total CGST charged.")
    sgst: float = Field(default=0.0, ge=0, description="Total SGST charged.")
    igst: float = Field(default=0.0, ge=0, description="Total IGST charged.")
    round_off: float = Field(default=0.0, description="Explicit rounding adjustment on invoice footer.")
    grand_total: float = Field(..., ge=0, description="Final payable amount including GST and round-off.")

    @field_validator("supplier_gstin")
    @classmethod
    def validate_supplier_gstin(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not is_valid_gstin_format(cleaned):
            raise ValueError(
                f"Invalid supplier GSTIN format '{value}'. Expected 15-char GSTIN with valid state code."
            )
        return cleaned

    @field_validator("customer_gstin")
    @classmethod
    def validate_customer_gstin(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        cleaned = value.strip().upper()
        if not is_valid_gstin_format(cleaned):
            raise ValueError(
                f"Invalid customer GSTIN format '{value}'. Expected 15-char GSTIN with valid state code."
            )
        return cleaned

    @field_validator("currency")
    @classmethod
    def uppercase_currency(cls, value: str) -> str:
        return value.strip().upper()

    @model_validator(mode="after")
    def populate_state_metadata(self) -> "Invoice":
        if not self.supplier_state_code and len(self.supplier_gstin) >= 2:
            self.supplier_state_code = self.supplier_gstin[:2]
        if not self.supplier_state and self.supplier_state_code:
            self.supplier_state = INDIAN_STATE_CODES.get(self.supplier_state_code)
        if not self.place_of_supply_code and self.customer_gstin:
            self.place_of_supply_code = self.customer_gstin[:2]
        if not self.place_of_supply and self.place_of_supply_code:
            self.place_of_supply = INDIAN_STATE_CODES.get(self.place_of_supply_code)
        return self

    @computed_field
    @property
    def is_inter_state(self) -> Optional[bool]:
        """True when place of supply differs from supplier state (IGST applies)."""
        if self.supplier_state_code and self.place_of_supply_code:
            return self.supplier_state_code != self.place_of_supply_code
        return None


class ExtractionMetadata(BaseModel):
    """Metadata describing how an invoice was read and processed."""

    source_file: str
    file_type: Literal["pdf", "image"]
    extraction_method: str
    ocr_engine: str
    fallback_used: bool = False
    pages_processed: int = 1
    ocr_line_count: int = 0
    mean_ocr_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    processing_time_ms: float = 0.0
    model_name: Optional[str] = None
    model_self_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional self-reported LLM confidence (never blindly trusted).",
    )


class ExtractedInvoiceRecord(BaseModel):
    """Wrapper stored per invoice in `day15/extracted/<invoice_id>.json`.

    Preserves nullable/raw extracted values even when strict `Invoice` schema
    validation fails so downstream validation, confidence scoring, and human
    approval routing can inspect and flag defective documents cleanly.
    """

    invoice_id: str
    extracted_fields: Dict[str, Any] = Field(default_factory=dict)
    field_raw_confidences: Dict[str, float] = Field(default_factory=dict)
    schema_valid: bool = False
    schema_errors: List[str] = Field(default_factory=list)
    metadata: ExtractionMetadata
    raw_text: str = ""


class ValidationIssue(BaseModel):
    """A single validation error or warning produced by `validate.py`."""

    code: str
    severity: Literal["error", "warning"]
    field: str
    message: str
    expected: Optional[float | str] = None
    actual: Optional[float | str] = None
    difference: Optional[float] = None


class ValidationResult(BaseModel):
    """Outcome of all GST and arithmetic checks for a single invoice."""

    invoice_id: str
    is_valid: bool
    transaction_type: Literal["intra-state", "inter-state", "unknown"] = "unknown"
    checks_run: int = 0
    checks_passed: int = 0
    errors: List[ValidationIssue] = Field(default_factory=list)
    warnings: List[ValidationIssue] = Field(default_factory=list)
    failed_fields: List[str] = Field(default_factory=list)


class FieldConfidence(BaseModel):
    """Field-level reliability assessment combining extraction and validation signals."""

    field_name: str
    value_present: bool
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)
    validation_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    status: Literal["high", "medium", "low"]
    notes: str = ""


class InvoiceConfidence(BaseModel):
    """Invoice-level reliability score and transparent breakdown."""

    invoice_id: str
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    reliability_tier: Literal["high", "medium", "low"]
    field_confidences: List[FieldConfidence] = Field(default_factory=list)
    missing_required_fields: List[str] = Field(default_factory=list)
    validation_error_count: int = 0
    validation_warning_count: int = 0
    model_self_confidence: Optional[float] = None
    model_self_confidence_gap: Optional[float] = None
    cap_reason: Optional[str] = None
    scoring_breakdown: Dict[str, float] = Field(default_factory=dict)


def export_json_schema(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Generate and optionally write the JSON Schema for `Invoice`."""
    schema = Invoice.model_json_schema()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(schema, f, indent=2)
    return schema


if __name__ == "__main__":
    schema_path = Path(__file__).resolve().parent / "invoice_schema.json"
    export_json_schema(schema_path)
    print(f"Exported Invoice JSON Schema to {schema_path}")
