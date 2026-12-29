"""Day 15 – Generate 15 realistic synthetic Indian GST invoices (PDF & Image) + ground truth.

All company names, addresses, GSTINs, and invoice numbers are 100% synthetic.
No real personal or business data is used.

Scenarios covered:
  - INV-001..005: Clean intra-state PDFs (CGST + SGST; slabs 5%, 12%, 18%, 28%, multi-slab)
  - INV-006..007: Clean inter-state PDFs (IGST; 12% and 18%)
  - INV-008:      Clean inter-state PNG image (exercises image OCR directly)
  - INV-009:      Intra-state PDF with minor Rs.0.36 rounding difference (warning, not failure)
  - INV-010:      Intra-state PDF with intentional arithmetic mismatch (Grand Total off by Rs.500)
  - INV-011:      Inter-state PDF with WRONG tax type (charged CGST+SGST instead of IGST)
  - INV-012:      Intra-state PNG with missing required Supplier GSTIN
  - INV-013:      Intra-state scanned/noisy/skewed PNG (realistic OCR degradation test)
  - INV-014:      Inter-state image-only scanned PDF (no embedded text layer — forces OCR!)
  - INV-015:      Intra-state low-quality JPG with malformed GSTIN format
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from schema import INDIAN_STATE_CODES, make_synthetic_gstin

DAY15_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = DAY15_DIR / "sample_invoices"
GROUND_TRUTH_PATH = DAY15_DIR / "ground_truth.json"


def _build_invoice_specs() -> List[Dict[str, Any]]:
    """Define 15 realistic synthetic Indian GST invoices."""
    specs: List[Dict[str, Any]] = [
        # INV-001: Clean intra-state PDF (KA -> KA, 12%)
        {
            "invoice_id": "INV-001",
            "format": "pdf",
            "theme": "#1B365D",
            "scenario": "clean_intra_state_12",
            "invoice_number": "KOS/2026/001",
            "invoice_date": "2026-10-03",
            "supplier_name": "Kaveri Office Supplies Pvt. Ltd.",
            "supplier_address": "14 Residency Road, Bengaluru, Karnataka 560025",
            "supplier_gstin": make_synthetic_gstin("29", "AAACK1024A"),
            "customer_name": "Deccan Tech Park LLP",
            "customer_address": "88 Outer Ring Road, Bengaluru, Karnataka 560103",
            "customer_gstin": make_synthetic_gstin("29", "AABCD4091B"),
            "place_of_supply": "Karnataka",
            "place_of_supply_code": "29",
            "items": [
                {"description": "A4 Copier Paper 75 GSM (5 Reams)", "hsn_sac": "4802", "quantity": 10, "unit_price": 1200.00, "gst_rate": 12.0},
                {"description": "Executive Gel Pens (Box of 20)", "hsn_sac": "9608", "quantity": 15, "unit_price": 320.00, "gst_rate": 12.0},
            ],
            "gst_rate": 12.0,
        },
        # INV-002: Clean intra-state PDF (MH -> MH, 18%)
        {
            "invoice_id": "INV-002",
            "format": "pdf",
            "theme": "#0F5C5C",
            "scenario": "clean_intra_state_18",
            "invoice_number": "WPC/2026/014",
            "invoice_date": "2026-10-05",
            "supplier_name": "Sahyadri Cloud Systems Pvt. Ltd.",
            "supplier_address": "Plot 22 Hinjewadi Phase 2, Pune, Maharashtra 411057",
            "supplier_gstin": make_synthetic_gstin("27", "AABCS2108C"),
            "customer_name": "Konkan Logistics Services Ltd.",
            "customer_address": "5 Andheri Kurla Road, Mumbai, Maharashtra 400059",
            "customer_gstin": make_synthetic_gstin("27", "AAACK5521D"),
            "place_of_supply": "Maharashtra",
            "place_of_supply_code": "27",
            "items": [
                {"description": "Managed Cloud Backup Subscription", "hsn_sac": "998315", "quantity": 2, "unit_price": 18500.00, "gst_rate": 18.0},
                {"description": "SSL Wildcard Certificate (Annual)", "hsn_sac": "998314", "quantity": 1, "unit_price": 9500.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
        },
        # INV-003: Clean intra-state PDF (TN -> TN, 5%, 3 items)
        {
            "invoice_id": "INV-003",
            "format": "pdf",
            "theme": "#3B4A54",
            "scenario": "clean_intra_state_5",
            "invoice_number": "CMT/2026/108",
            "invoice_date": "2026-10-08",
            "supplier_name": "Coromandel Agro Traders LLP",
            "supplier_address": "91 Anna Salai, Chennai, Tamil Nadu 600002",
            "supplier_gstin": make_synthetic_gstin("33", "AAFCC3319E"),
            "customer_name": "Madurai Campus Catering Co.",
            "customer_address": "12 Bypass Road, Madurai, Tamil Nadu 625016",
            "customer_gstin": make_synthetic_gstin("33", "AADCM7741F"),
            "place_of_supply": "Tamil Nadu",
            "place_of_supply_code": "33",
            "items": [
                {"description": "Organic Basmati Rice (25 kg Bag)", "hsn_sac": "1006", "quantity": 12, "unit_price": 2150.00, "gst_rate": 5.0},
                {"description": "Cold Pressed Groundnut Oil (5L Can)", "hsn_sac": "1508", "quantity": 8, "unit_price": 980.00, "gst_rate": 5.0},
                {"description": "Whole Wheat Flour (10 kg Pack)", "hsn_sac": "1101", "quantity": 20, "unit_price": 460.00, "gst_rate": 5.0},
            ],
            "gst_rate": 5.0,
        },
        # INV-004: Clean intra-state PDF (DL -> DL, 28%)
        {
            "invoice_id": "INV-004",
            "format": "pdf",
            "theme": "#5B2333",
            "scenario": "clean_intra_state_28",
            "invoice_number": "YCE/2026/042",
            "invoice_date": "2026-10-10",
            "supplier_name": "Yamuna Climate Engineering Pvt. Ltd.",
            "supplier_address": "B-17 Okhla Industrial Area, New Delhi 110020",
            "supplier_gstin": make_synthetic_gstin("07", "AABCY8842G"),
            "customer_name": "Indraprastha Learning Institute",
            "customer_address": "44 Connaught Place, New Delhi 110001",
            "customer_gstin": make_synthetic_gstin("07", "AAABI9033H"),
            "place_of_supply": "Delhi",
            "place_of_supply_code": "07",
            "items": [
                {"description": "Commercial Inverter Split AC 2 Ton", "hsn_sac": "8415", "quantity": 3, "unit_price": 52000.00, "gst_rate": 28.0},
            ],
            "gst_rate": 28.0,
        },
        # INV-005: Clean intra-state PDF (KA -> KA, multi-slab 12% + 18%)
        {
            "invoice_id": "INV-005",
            "format": "pdf",
            "theme": "#1B365D",
            "scenario": "clean_intra_state_multi_slab",
            "invoice_number": "NLA/2026/205",
            "invoice_date": "2026-10-12",
            "supplier_name": "Nandi Lab Apparatus Pvt. Ltd.",
            "supplier_address": "7 Peenya Industrial Estate, Bengaluru, Karnataka 560058",
            "supplier_gstin": make_synthetic_gstin("29", "AAACN6210J"),
            "customer_name": "Mysuru Science Foundation",
            "customer_address": "31 Jayalakshmipuram, Mysuru, Karnataka 570012",
            "customer_gstin": make_synthetic_gstin("29", "AABTM1194K"),
            "place_of_supply": "Karnataka",
            "place_of_supply_code": "29",
            "items": [
                {"description": "Borosilicate Beaker Set (500 ml)", "hsn_sac": "7017", "quantity": 10, "unit_price": 850.00, "gst_rate": 12.0},
                {"description": "Digital Analytical Balance 0.01g", "hsn_sac": "9016", "quantity": 2, "unit_price": 14500.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
        },
        # INV-006: Clean inter-state PDF (KA -> MH, 18% IGST)
        {
            "invoice_id": "INV-006",
            "format": "pdf",
            "theme": "#234E70",
            "scenario": "clean_inter_state_18",
            "invoice_number": "MDP/2026/311",
            "invoice_date": "2026-10-15",
            "supplier_name": "Malnad Data Platforms Pvt. Ltd.",
            "supplier_address": "220 MG Road, Bengaluru, Karnataka 560001",
            "supplier_gstin": make_synthetic_gstin("29", "AAACM7312L"),
            "customer_name": "Western Harbor FinTech Ltd.",
            "customer_address": "101 Bandra Kurla Complex, Mumbai, Maharashtra 400051",
            "customer_gstin": make_synthetic_gstin("27", "AABCW4410M"),
            "place_of_supply": "Maharashtra",
            "place_of_supply_code": "27",
            "items": [
                {"description": "API Gateway Enterprise License", "hsn_sac": "998314", "quantity": 1, "unit_price": 65000.00, "gst_rate": 18.0},
                {"description": "Onboarding & Security Audit Hours", "hsn_sac": "998313", "quantity": 12, "unit_price": 4500.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
        },
        # INV-007: Clean inter-state PDF (GJ -> DL, 12% IGST)
        {
            "invoice_id": "INV-007",
            "format": "pdf",
            "theme": "#0F5C5C",
            "scenario": "clean_inter_state_12",
            "invoice_number": "SPT/2026/089",
            "invoice_date": "2026-10-18",
            "supplier_name": "Sabarmati Packaging Tech LLP",
            "supplier_address": "19 GIDC Vatva, Ahmedabad, Gujarat 382445",
            "supplier_gstin": make_synthetic_gstin("24", "AAFCS5021N"),
            "customer_name": "Capital Retail Mart Pvt. Ltd.",
            "customer_address": "72 Nehru Place, New Delhi 110019",
            "customer_gstin": make_synthetic_gstin("07", "AAACC9104P"),
            "place_of_supply": "Delhi",
            "place_of_supply_code": "07",
            "items": [
                {"description": "Corrugated Shipping Boxes (5-Ply)", "hsn_sac": "4819", "quantity": 250, "unit_price": 64.00, "gst_rate": 12.0},
                {"description": "Kraft Tape Rolls (48mm x 65m)", "hsn_sac": "4811", "quantity": 60, "unit_price": 95.00, "gst_rate": 12.0},
            ],
            "gst_rate": 12.0,
        },
        # INV-008: Clean inter-state PNG image (TS -> TN, 18% IGST)
        {
            "invoice_id": "INV-008",
            "format": "png",
            "theme": "#1B365D",
            "scenario": "clean_inter_state_png",
            "invoice_number": "HCT/2026/119",
            "invoice_date": "2026-10-20",
            "supplier_name": "Hyderabad CircuitWorks Pvt. Ltd.",
            "supplier_address": "Plot 9 HITEC City, Hyderabad, Telangana 500081",
            "supplier_gstin": make_synthetic_gstin("36", "AABCH3408Q"),
            "customer_name": "Adyar Robotics Lab LLP",
            "customer_address": "18 Sardar Patel Road, Chennai, Tamil Nadu 600020",
            "customer_gstin": make_synthetic_gstin("33", "AAECA6112R"),
            "place_of_supply": "Tamil Nadu",
            "place_of_supply_code": "33",
            "items": [
                {"description": "Industrial Sensor Module Kit", "hsn_sac": "9031", "quantity": 6, "unit_price": 4200.00, "gst_rate": 18.0},
                {"description": "Shielded Ethernet Patch Cables (5m)", "hsn_sac": "8544", "quantity": 10, "unit_price": 650.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
        },
        # INV-009: Intra-state PDF with small rounding difference (Rs. 0.36) -> warning only, passes!
        {
            "invoice_id": "INV-009",
            "format": "pdf",
            "theme": "#3B4A54",
            "scenario": "minor_rounding_warning",
            "invoice_number": "HBP/2026/057",
            "invoice_date": "2026-10-22",
            "supplier_name": "Hooghly Print & Press Pvt. Ltd.",
            "supplier_address": "33 Park Street, Kolkata, West Bengal 700016",
            "supplier_gstin": make_synthetic_gstin("19", "AAACH8815S"),
            "customer_name": "Salt Lake Publishing House",
            "customer_address": "Block GN Sector V, Kolkata, West Bengal 700091",
            "customer_gstin": make_synthetic_gstin("19", "AABCS1903T"),
            "place_of_supply": "West Bengal",
            "place_of_supply_code": "19",
            "items": [
                {"description": "Course Handbook Printing (120 Pages)", "hsn_sac": "4901", "quantity": 75, "unit_price": 143.33, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
            "override_grand_total_delta": 0.36,
        },
        # INV-010: Intra-state PDF with intentional arithmetic mismatch (Grand Total off by +500.00)
        {
            "invoice_id": "INV-010",
            "format": "pdf",
            "theme": "#5B2333",
            "scenario": "arithmetic_error_grand_total",
            "invoice_number": "AVN/2026/402",
            "invoice_date": "2026-10-24",
            "supplier_name": "Avadh Networking Solutions Pvt. Ltd.",
            "supplier_address": "11 Gomti Nagar, Lucknow, Uttar Pradesh 226010",
            "supplier_gstin": make_synthetic_gstin("09", "AABCA2905U"),
            "customer_name": "Awadh University Admin Office",
            "customer_address": "25 Hazratganj, Lucknow, Uttar Pradesh 226001",
            "customer_gstin": make_synthetic_gstin("09", "AAATA6672V"),
            "place_of_supply": "Uttar Pradesh",
            "place_of_supply_code": "09",
            "items": [
                {"description": "Managed 24-Port PoE Switch", "hsn_sac": "8517", "quantity": 2, "unit_price": 16500.00, "gst_rate": 18.0},
                {"description": "CAT6 Cable Drum (305m)", "hsn_sac": "8544", "quantity": 1, "unit_price": 8200.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
            "override_grand_total_delta": 500.00,
        },
        # INV-011: Inter-state PDF with WRONG tax type (charged CGST+SGST instead of IGST!)
        {
            "invoice_id": "INV-011",
            "format": "pdf",
            "theme": "#234E70",
            "scenario": "wrong_tax_type_inter_state",
            "invoice_number": "DPS/2026/518",
            "invoice_date": "2026-10-26",
            "supplier_name": "Deccan Precision Engineering LLP",
            "supplier_address": "Plot 44 MIDC Bhosari, Pune, Maharashtra 411026",
            "supplier_gstin": make_synthetic_gstin("27", "AAFCD7720W"),
            "customer_name": "Tungabhadra Automation Pvt. Ltd.",
            "customer_address": "16 Electronic City, Bengaluru, Karnataka 560100",
            "customer_gstin": make_synthetic_gstin("29", "AAACT3891X"),
            "place_of_supply": "Karnataka",
            "place_of_supply_code": "29",
            "items": [
                {"description": "CNC Machined Aluminum Brackets", "hsn_sac": "7616", "quantity": 40, "unit_price": 750.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
            "force_intra_state_tax_bug": True,
        },
        # INV-012: Intra-state PNG with MISSING required Supplier GSTIN
        {
            "invoice_id": "INV-012",
            "format": "png",
            "theme": "#0F5C5C",
            "scenario": "missing_supplier_gstin",
            "invoice_number": "MBS/2026/071",
            "invoice_date": "2026-10-28",
            "supplier_name": "Malabar Stationery Mart",
            "supplier_address": "3 MG Road, Kochi, Kerala 682016",
            "supplier_gstin": None,
            "customer_name": "Ernakulam Design Studio LLP",
            "customer_address": "50 Panampilly Nagar, Kochi, Kerala 682036",
            "customer_gstin": make_synthetic_gstin("32", "AABCE5512Y"),
            "place_of_supply": "Kerala",
            "place_of_supply_code": "32",
            "items": [
                {"description": "Architectural Drafting Paper Rolls", "hsn_sac": "4802", "quantity": 8, "unit_price": 1150.00, "gst_rate": 12.0},
                {"description": "Technical Fineliner Set (8 pcs)", "hsn_sac": "9608", "quantity": 5, "unit_price": 740.00, "gst_rate": 12.0},
            ],
            "gst_rate": 12.0,
        },
        # INV-013: Intra-state scanned/noisy/slightly skewed PNG
        {
            "invoice_id": "INV-013",
            "format": "png_noisy",
            "theme": "#3B4A54",
            "scenario": "noisy_skewed_scan_png",
            "invoice_number": "RTH/2026/224",
            "invoice_date": "2026-10-30",
            "supplier_name": "Rajputana Hardware Depot Pvt. Ltd.",
            "supplier_address": "62 MI Road, Jaipur, Rajasthan 302001",
            "supplier_gstin": make_synthetic_gstin("08", "AABCR1840Z"),
            "customer_name": "Pink City Builders LLP",
            "customer_address": "8 Malviya Nagar, Jaipur, Rajasthan 302017",
            "customer_gstin": make_synthetic_gstin("08", "AAFCP9001A"),
            "place_of_supply": "Rajasthan",
            "place_of_supply_code": "08",
            "items": [
                {"description": "LED Flood Light 100W IP66", "hsn_sac": "9405", "quantity": 10, "unit_price": 2400.00, "gst_rate": 18.0},
                {"description": "Heavy Duty Surge Protector Strip", "hsn_sac": "8537", "quantity": 5, "unit_price": 1200.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
        },
        # INV-014: Image-only scanned PDF (zero embedded text layer!)
        {
            "invoice_id": "INV-014",
            "format": "pdf_scanned",
            "theme": "#1B365D",
            "scenario": "scanned_image_only_pdf",
            "invoice_number": "VDS/2026/630",
            "invoice_date": "2026-11-02",
            "supplier_name": "Vindhya Security Services Pvt. Ltd.",
            "supplier_address": "15 Indiranagar, Bengaluru, Karnataka 560038",
            "supplier_gstin": make_synthetic_gstin("29", "AAACV4102B"),
            "customer_name": "Surat Textile Exports Ltd.",
            "customer_address": "29 Ring Road, Surat, Gujarat 395002",
            "customer_gstin": make_synthetic_gstin("24", "AABCS8203C"),
            "place_of_supply": "Gujarat",
            "place_of_supply_code": "24",
            "items": [
                {"description": "IP Dome Camera 4MP PoE", "hsn_sac": "8525", "quantity": 6, "unit_price": 5500.00, "gst_rate": 18.0},
                {"description": "8-Channel NVR Recorder Unit", "hsn_sac": "8521", "quantity": 1, "unit_price": 14000.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
        },
        # INV-015: Compressed JPG with INVALID malformed GSTIN format
        {
            "invoice_id": "INV-015",
            "format": "jpg",
            "theme": "#5B2333",
            "scenario": "invalid_gstin_jpg",
            "invoice_number": "TGD/2026/901",
            "invoice_date": "2026-11-04",
            "supplier_name": "Tapi Green Energy Solutions",
            "supplier_address": "40 FC Road, Pune, Maharashtra 411004",
            "supplier_gstin": "27INVALID1234X",
            "customer_name": "Western Solar Campus Trust",
            "customer_address": "9 Shivajinagar, Pune, Maharashtra 411005",
            "customer_gstin": make_synthetic_gstin("27", "AAATW7714D"),
            "place_of_supply": "Maharashtra",
            "place_of_supply_code": "27",
            "items": [
                {"description": "Solar Inverter Maintenance Kit", "hsn_sac": "8504", "quantity": 2, "unit_price": 8500.00, "gst_rate": 18.0},
            ],
            "gst_rate": 18.0,
        },
    ]
    return specs


def _compute_invoice_data(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact printed line items & totals (including any deliberate scenario defect)."""
    sup_code = spec["supplier_gstin"][:2] if spec.get("supplier_gstin") else spec.get("place_of_supply_code")
    pos_code = spec["place_of_supply_code"]
    is_inter = (sup_code != pos_code) if (sup_code and pos_code) else False
    if spec.get("force_intra_state_tax_bug"):
        charge_inter = False
    else:
        charge_inter = is_inter

    computed_items = []
    total_taxable = 0.0
    total_cgst = 0.0
    total_sgst = 0.0
    total_igst = 0.0

    for item in spec["items"]:
        qty = float(item["quantity"])
        unit_price = float(item["unit_price"])
        taxable = round(qty * unit_price, 2)
        rate = float(item["gst_rate"])
        if charge_inter:
            cgst = 0.0
            sgst = 0.0
            igst = round(taxable * (rate / 100.0), 2)
        else:
            cgst = round(taxable * (rate / 200.0), 2)
            sgst = round(taxable * (rate / 200.0), 2)
            igst = 0.0
        line_total = round(taxable + cgst + sgst + igst, 2)

        total_taxable += taxable
        total_cgst += cgst
        total_sgst += sgst
        total_igst += igst

        computed_items.append(
            {
                "description": item["description"],
                "hsn_sac": item["hsn_sac"],
                "quantity": qty,
                "unit_price": unit_price,
                "taxable_value": taxable,
                "gst_rate": rate,
                "cgst": cgst,
                "sgst": sgst,
                "igst": igst,
                "line_total": line_total,
            }
        )

    total_taxable = round(total_taxable, 2)
    total_cgst = round(total_cgst, 2)
    total_sgst = round(total_sgst, 2)
    total_igst = round(total_igst, 2)
    grand_total = round(total_taxable + total_cgst + total_sgst + total_igst, 2)

    if spec.get("override_grand_total_delta"):
        grand_total = round(grand_total + float(spec["override_grand_total_delta"]), 2)

    return {
        "invoice_id": spec["invoice_id"],
        "scenario": spec["scenario"],
        "invoice_number": spec["invoice_number"],
        "invoice_date": spec["invoice_date"],
        "supplier_name": spec["supplier_name"],
        "supplier_address": spec["supplier_address"],
        "supplier_gstin": spec["supplier_gstin"],
        "supplier_state": INDIAN_STATE_CODES.get(sup_code) if sup_code in INDIAN_STATE_CODES else None,
        "supplier_state_code": sup_code if sup_code in INDIAN_STATE_CODES else None,
        "customer_name": spec["customer_name"],
        "customer_address": spec["customer_address"],
        "customer_gstin": spec["customer_gstin"],
        "place_of_supply": spec["place_of_supply"],
        "place_of_supply_code": pos_code,
        "currency": "INR",
        "line_items": computed_items,
        "taxable_value": total_taxable,
        "gst_rate": float(spec["gst_rate"]),
        "cgst": total_cgst,
        "sgst": total_sgst,
        "igst": total_igst,
        "round_off": 0.0,
        "grand_total": grand_total,
        "is_inter_state_actual": is_inter,
    }


def _render_invoice_pdf(inv: Dict[str, Any], out_path: Path, theme_hex: str) -> None:
    """Render a crisp, structured Indian GST Tax Invoice PDF using ReportLab."""
    w, h = A4
    c = canvas.Canvas(str(out_path), pagesize=A4)
    theme = colors.HexColor(theme_hex)
    light_bg = colors.HexColor("#F4F6F9")
    border_clr = colors.HexColor("#CBD5E1")

    margin = 16 * mm
    content_w = w - 2 * margin

    # Top banner
    c.setFillColor(theme)
    c.rect(0, h - 30 * mm, w, 30 * mm, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(margin, h - 18 * mm, "TAX INVOICE")
    c.setFont("Helvetica", 9.5)
    c.drawString(margin, h - 24 * mm, "Synthetic B2B GST Invoice (For Educational Demo Only)")
    c.setFont("Helvetica-Bold", 11)
    c.drawRightString(w - margin, h - 16 * mm, f"Invoice No: {inv['invoice_number']}")
    c.setFont("Helvetica", 10)
    c.drawRightString(w - margin, h - 22.5 * mm, f"Invoice Date: {inv['invoice_date']}")

    y = h - 42 * mm

    # Supplier and Customer boxes
    box_w = (content_w - 6 * mm) / 2
    box_h = 34 * mm

    # Supplier box
    c.setFillColor(light_bg)
    c.setStrokeColor(border_clr)
    c.roundRect(margin, y - box_h, box_w, box_h, 2 * mm, stroke=1, fill=1)
    c.setFillColor(theme)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(margin + 3.5 * mm, y - 6 * mm, "SUPPLIER DETAILS")
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(margin + 3.5 * mm, y - 12 * mm, inv["supplier_name"])
    c.setFont("Helvetica", 8.5)
    c.drawString(margin + 3.5 * mm, y - 17.5 * mm, inv["supplier_address"])
    c.setFont("Helvetica-Bold", 9)
    sup_gstin_display = inv["supplier_gstin"] if inv["supplier_gstin"] else ""
    c.drawString(margin + 3.5 * mm, y - 24 * mm, f"Supplier GSTIN: {sup_gstin_display}")
    sup_state = inv["supplier_state"] or "N/A"
    c.setFont("Helvetica", 8.5)
    c.drawString(margin + 3.5 * mm, y - 29.5 * mm, f"State: {sup_state} ({inv['supplier_state_code'] or 'N/A'})")

    # Customer box
    cx = margin + box_w + 6 * mm
    c.setFillColor(light_bg)
    c.setStrokeColor(border_clr)
    c.roundRect(cx, y - box_h, box_w, box_h, 2 * mm, stroke=1, fill=1)
    c.setFillColor(theme)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(cx + 3.5 * mm, y - 6 * mm, "BILL TO (CUSTOMER)")
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(cx + 3.5 * mm, y - 12 * mm, inv["customer_name"])
    c.setFont("Helvetica", 8.5)
    c.drawString(cx + 3.5 * mm, y - 17.5 * mm, inv["customer_address"])
    c.setFont("Helvetica-Bold", 9)
    c.drawString(cx + 3.5 * mm, y - 24 * mm, f"Customer GSTIN: {inv['customer_gstin'] or ''}")
    c.setFont("Helvetica", 8.5)
    c.drawString(
        cx + 3.5 * mm,
        y - 29.5 * mm,
        f"Place of Supply: {inv['place_of_supply']} ({inv['place_of_supply_code']})",
    )

    y -= box_h + 10 * mm

    # Line items table
    # Column widths sum to content_w (178 mm)
    col_defs = [
        ("Description", 52 * mm, "left"),
        ("HSN", 12 * mm, "center"),
        ("Qty", 9 * mm, "right"),
        ("Unit Price", 17 * mm, "right"),
        ("Taxable", 18 * mm, "right"),
        ("GST%", 11 * mm, "right"),
        ("CGST", 13 * mm, "right"),
        ("SGST", 13 * mm, "right"),
        ("IGST", 14 * mm, "right"),
        ("Line Total", 19 * mm, "right"),
    ]
    # Scale to exact content_w
    raw_sum = sum(cw for _, cw, _ in col_defs)
    scale = content_w / raw_sum
    cols = [(label, cw * scale, align) for label, cw, align in col_defs]

    header_h = 8.5 * mm
    c.setFillColor(theme)
    c.rect(margin, y - header_h, content_w, header_h, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 7.5)
    x = margin
    for label, cw, align in cols:
        if align == "left":
            c.drawString(x + 1.5 * mm, y - 5.5 * mm, label)
        elif align == "center":
            c.drawCentredString(x + cw / 2, y - 5.5 * mm, label)
        else:
            c.drawRightString(x + cw - 1.5 * mm, y - 5.5 * mm, label)
        x += cw

    y -= header_h
    row_h = 9.5 * mm
    for idx, item in enumerate(inv["line_items"]):
        if idx % 2 == 1:
            c.setFillColor(light_bg)
            c.rect(margin, y - row_h, content_w, row_h, stroke=0, fill=1)
        c.setStrokeColor(border_clr)
        c.line(margin, y - row_h, margin + content_w, y - row_h)

        values = [
            item["description"],
            item["hsn_sac"],
            f"{item['quantity']:g}",
            f"{item['unit_price']:.2f}",
            f"{item['taxable_value']:.2f}",
            f"{item['gst_rate']:g}%",
            f"{item['cgst']:.2f}",
            f"{item['sgst']:.2f}",
            f"{item['igst']:.2f}",
            f"{item['line_total']:.2f}",
        ]
        c.setFillColor(colors.black)
        c.setFont("Helvetica", 7.2)
        x = margin
        for (_, cw, align), val in zip(cols, values):
            if align == "left":
                c.drawString(x + 1.5 * mm, y - 6 * mm, val)
            elif align == "center":
                c.drawCentredString(x + cw / 2, y - 6 * mm, val)
            else:
                c.drawRightString(x + cw - 1.5 * mm, y - 6 * mm, val)
            x += cw
        y -= row_h

    # Outer table border
    table_top = y + header_h + len(inv["line_items"]) * row_h
    c.setStrokeColor(theme)
    c.rect(margin, y, content_w, table_top - y, stroke=1, fill=0)

    y -= 10 * mm

    # Summary box on right
    sum_w = 78 * mm
    sum_x = w - margin - sum_w
    rows = [
        ("Taxable Value:", f"Rs. {inv['taxable_value']:.2f}", False),
        ("GST Rate:", f"{inv['gst_rate']:g}%", False),
        ("CGST:", f"Rs. {inv['cgst']:.2f}", False),
        ("SGST:", f"Rs. {inv['sgst']:.2f}", False),
        ("IGST:", f"Rs. {inv['igst']:.2f}", False),
        ("Round Off:", f"Rs. {inv['round_off']:.2f}", False),
        ("Grand Total:", f"Rs. {inv['grand_total']:.2f}", True),
    ]
    row_sh = 7.2 * mm
    box_sh = len(rows) * row_sh + 3 * mm
    c.setFillColor(light_bg)
    c.setStrokeColor(border_clr)
    c.roundRect(sum_x, y - box_sh, sum_w, box_sh, 2 * mm, stroke=1, fill=1)

    ry = y - 6 * mm
    for label, val, is_total in rows:
        if is_total:
            c.setFillColor(theme)
            c.rect(sum_x, ry - 2.4 * mm, sum_w, row_sh + 0.8 * mm, stroke=0, fill=1)
            c.setFillColor(colors.white)
            c.setFont("Helvetica-Bold", 10)
        else:
            c.setFillColor(colors.black)
            c.setFont("Helvetica", 9)
        c.drawString(sum_x + 3.5 * mm, ry, label)
        c.drawRightString(sum_x + sum_w - 3.5 * mm, ry, val)
        ry -= row_sh

    # Left side notes
    c.setFillColor(colors.HexColor("#334155"))
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(margin, y - 5 * mm, "Terms & Payment Details")
    c.setFont("Helvetica", 8)
    c.drawString(margin, y - 11 * mm, f"Currency: {inv['currency']}")
    c.drawString(margin, y - 16 * mm, "Payment Terms: Net 30 Days from Invoice Date")
    c.drawString(margin, y - 21 * mm, "Tax Payable on Reverse Charge: No")
    c.drawString(margin, y - 26 * mm, "Bank: Sample National Bank (Synthetic Demo Account)")

    # Footer
    c.setStrokeColor(border_clr)
    c.line(margin, 20 * mm, w - margin, 20 * mm)
    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont("Helvetica", 7.5)
    c.drawString(margin, 14 * mm, "This is a computer-generated synthetic invoice for Day 15 Document AI testing.")
    c.drawRightString(w - margin, 14 * mm, f"Doc ID: {inv['invoice_id']}")

    c.showPage()
    c.save()


def _pdf_to_image(pdf_path: Path, dpi: int = 220) -> Image.Image:
    """Rasterize first page of a PDF to a PIL Image using PyMuPDF."""
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()
    return img


def _apply_scan_noise(img: Image.Image, seed: int = 13) -> Image.Image:
    """Simulate a mildly rotated, noisy, slightly blurred office scan."""
    rng = random.Random(seed)
    # Slight tilt
    rotated = img.rotate(1.4, resample=Image.BICUBIC, expand=False, fillcolor=(248, 248, 244))
    # Slight blur
    blurred = rotated.filter(ImageFilter.GaussianBlur(radius=0.55))
    # Subtle grain noise
    pixels = blurred.load()
    w, h = blurred.size
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            delta = rng.randint(-10, 10)
            r, g, b = pixels[x, y]
            pixels[x, y] = (
                max(0, min(255, r + delta)),
                max(0, min(255, g + delta)),
                max(0, min(255, b + delta)),
            )
    return blurred


def generate_all_samples() -> Dict[str, Any]:
    """Create all 15 sample invoices and save `ground_truth.json`."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any stale generated files in sample_invoices
    for existing in SAMPLE_DIR.iterdir():
        if existing.is_file():
            existing.unlink()

    specs = _build_invoice_specs()
    ground_truth: Dict[str, Any] = {}
    tmp_pdf = DAY15_DIR / "_tmp_render.pdf"

    try:
        for spec in specs:
            inv = _compute_invoice_data(spec)
            inv_id = spec["invoice_id"]
            fmt = spec["format"]
            theme = spec["theme"]

            if fmt == "pdf":
                out_path = SAMPLE_DIR / f"{inv_id}.pdf"
                _render_invoice_pdf(inv, out_path, theme)
            elif fmt == "png":
                _render_invoice_pdf(inv, tmp_pdf, theme)
                img = _pdf_to_image(tmp_pdf, dpi=220)
                out_path = SAMPLE_DIR / f"{inv_id}.png"
                img.save(out_path, format="PNG")
            elif fmt == "png_noisy":
                _render_invoice_pdf(inv, tmp_pdf, theme)
                img = _apply_scan_noise(_pdf_to_image(tmp_pdf, dpi=190), seed=13)
                out_path = SAMPLE_DIR / f"{inv_id}.png"
                img.save(out_path, format="PNG")
            elif fmt == "pdf_scanned":
                _render_invoice_pdf(inv, tmp_pdf, theme)
                img = _pdf_to_image(tmp_pdf, dpi=200)
                img_path = DAY15_DIR / "_tmp_scan.png"
                img.save(img_path, format="PNG")
                out_path = SAMPLE_DIR / f"{inv_id}.pdf"
                scan_doc = pymupdf.open()
                page = scan_doc.new_page(width=A4[0], height=A4[1])
                page.insert_image(page.rect, filename=str(img_path))
                scan_doc.save(str(out_path))
                scan_doc.close()
                img_path.unlink(missing_ok=True)
            elif fmt == "jpg":
                _render_invoice_pdf(inv, tmp_pdf, theme)
                img = _pdf_to_image(tmp_pdf, dpi=150).filter(ImageFilter.GaussianBlur(radius=0.35))
                out_path = SAMPLE_DIR / f"{inv_id}.jpg"
                img.save(out_path, format="JPEG", quality=68)
            else:
                raise ValueError(f"Unsupported format: {fmt}")

            inv["source_file"] = out_path.name
            ground_truth[inv_id] = inv
            print(f"Generated {out_path.name} ({spec['scenario']})")
    finally:
        tmp_pdf.unlink(missing_ok=True)

    with open(GROUND_TRUTH_PATH, "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2)
    print(f"\nSaved ground truth for {len(ground_truth)} invoices to {GROUND_TRUTH_PATH}")
    return ground_truth


if __name__ == "__main__":
    generate_all_samples()
