"""Day 15 – Modular Invoice Extraction Pipeline (Local OCR, PyMuPDF, optional Vision LLM).

Supports both PDF (digital and scanned image-only) and image (PNG/JPG/TIFF/WEBP) inputs.
Backends:
  - `auto` (default): uses PyMuPDF native word/bbox extraction on digital PDFs and
                      local OCR (Tesseract if installed, else RapidOCR ONNX Runtime)
                      on images and scanned image-only PDFs.
  - `ocr`:            forces rasterization + local OCR (Tesseract if installed, else RapidOCR)
                      on every invoice including digital PDFs.
  - `rapidocr`:       forces local RapidOCR neural OCR on every invoice.
  - `tesseract`:      forces local Tesseract OCR (requires `tesseract.exe` installed).
  - `pymupdf`:        uses PyMuPDF text/word extraction on PDFs, local OCR on images.
  - `vision_llm`:     optional OpenAI-compatible Vision LLM extraction using
                      `OPENAI_API_KEY` (or `VISION_API_KEY` + `VISION_API_BASE_URL`).

Zero hardcoded predictions: every field is genuinely parsed from OCR/PDF bounding-box
text tokens or returned by the configured Vision LLM.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from dotenv import load_dotenv
from PIL import Image
from pydantic import ValidationError

from approval_queue import DEFAULT_CONFIDENCE_THRESHOLD, route_invoices
from confidence import score_invoice
from schema import (
    ExtractedInvoiceRecord,
    ExtractionMetadata,
    INDIAN_STATE_CODES,
    Invoice,
    export_json_schema,
)
from validate import validate_invoice

DAY15_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY15_DIR.parent
SAMPLE_DIR = DAY15_DIR / "sample_invoices"
EXTRACTED_DIR = DAY15_DIR / "extracted"
QUEUE_PATH = DAY15_DIR / "approval_queue.json"
APPROVED_PATH = DAY15_DIR / "approved_invoices.json"

load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(DAY15_DIR / ".env", override=False)

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
MIN_DIGITAL_PDF_CHARS = 40


@dataclass
class TextBox:
    """Single recognized text span with bounding box and confidence in [0, 1]."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float
    page: int = 1

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def x_center(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


# ---------------------------------------------------------------------------
# OCR & PDF Text Readers
# ---------------------------------------------------------------------------

_RAPIDOCR_ENGINE = None


def find_tesseract_binary() -> Optional[str]:
    """Locate Tesseract executable on Windows/Linux/macOS if installed."""
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).exists():
        return env_cmd
    which_path = shutil.which("tesseract")
    if which_path:
        return which_path
    for candidate in [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
    ]:
        if Path(candidate).exists():
            return candidate
    return None


def _get_rapidocr():
    global _RAPIDOCR_ENGINE
    if _RAPIDOCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPIDOCR_ENGINE = RapidOCR()
    return _RAPIDOCR_ENGINE


def _render_pdf_pages(pdf_path: Path, dpi: int = 220) -> List[Image.Image]:
    """Rasterize every page of a PDF to RGB PIL Images using PyMuPDF."""
    doc = pymupdf.open(str(pdf_path))
    images: List[Image.Image] = []
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    finally:
        doc.close()
    return images


def _extract_boxes_pymupdf(pdf_path: Path) -> Tuple[List[TextBox], int]:
    """Extract positioned text boxes from a digital PDF using PyMuPDF.

    Reuses the PyMuPDF foundation introduced in `day8/ingest/parser.py`,
    preserving coordinates so table columns align accurately.
    """
    doc = pymupdf.open(str(pdf_path))
    boxes: List[TextBox] = []
    try:
        page_count = len(doc)
        for page_num, page in enumerate(doc, start=1):
            page_dict = page.get_text("dict")
            page_offset_y = (page_num - 1) * page.rect.height
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = "".join(s.get("text", "") for s in spans).strip()
                    if not text:
                        continue
                    bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    boxes.append(
                        TextBox(
                            text=text,
                            x0=float(bbox[0]),
                            y0=float(bbox[1]) + page_offset_y,
                            x1=float(bbox[2]),
                            y1=float(bbox[3]) + page_offset_y,
                            # Digital PDF text layer is reliable, not 1.00 because layout parsing can still err
                            confidence=0.97,
                            page=page_num,
                        )
                    )
    finally:
        doc.close()
    return boxes, page_count


def _extract_boxes_rapidocr(images: List[Image.Image]) -> List[TextBox]:
    """Run local RapidOCR (ONNX Runtime) across page images."""
    engine = _get_rapidocr()
    boxes: List[TextBox] = []
    y_offset = 0.0
    for page_num, img in enumerate(images, start=1):
        arr = np.array(img.convert("RGB"))
        result, _ = engine(arr)
        if result:
            for item in result:
                pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
                if not text:
                    continue
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                boxes.append(
                    TextBox(
                        text=text,
                        x0=min(xs),
                        y0=min(ys) + y_offset,
                        x1=max(xs),
                        y1=max(ys) + y_offset,
                        confidence=max(0.0, min(1.0, conf)),
                        page=page_num,
                    )
                )
        y_offset += float(img.height)
    return boxes


def _extract_boxes_tesseract(images: List[Image.Image], tesseract_cmd: str) -> List[TextBox]:
    """Run local Tesseract OCR across page images, grouping words into line-level boxes."""
    import pytesseract
    from pytesseract import Output

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    boxes: List[TextBox] = []
    y_offset = 0.0

    for page_num, img in enumerate(images, start=1):
        data = pytesseract.image_to_data(img, output_type=Output.DICT, config="--oem 3 --psm 6")
        n = len(data["text"])
        for i in range(n):
            text = str(data["text"][i]).strip()
            raw_conf = float(data["conf"][i])
            if not text or raw_conf < 0:
                continue
            x0 = float(data["left"][i])
            y0 = float(data["top"][i]) + y_offset
            x1 = x0 + float(data["width"][i])
            y1 = y0 + float(data["height"][i])
            boxes.append(
                TextBox(
                    text=text,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    confidence=max(0.0, min(1.0, raw_conf / 100.0)),
                    page=page_num,
                )
            )
        y_offset += float(img.height)
    return boxes


# ---------------------------------------------------------------------------
# Generic Layout-Aware Invoice Field Parser
# ---------------------------------------------------------------------------

_MONEY_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d{1,2})?")


def _parse_money(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    cleaned = (
        value.replace("Rs.", "")
        .replace("Rs", "")
        .replace("INR", "")
        .replace("₹", "")
        .replace(",", "")
        .replace("O", "0") if re.fullmatch(r"[\d,.\sO]+", value.strip()) else
        value.replace("Rs.", "").replace("Rs", "").replace("INR", "").replace("₹", "").replace(",", "")
    )
    match = _MONEY_RE.search(cleaned)
    if not match:
        return None
    try:
        return round(float(match.group(0)), 2)
    except ValueError:
        return None


def _normalize_date(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    text = raw.strip()
    m_iso = re.search(r"(\d{4})[-/](\d{2})[-/](\d{2})", text)
    if m_iso:
        return f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
    m_dmy = re.search(r"(\d{2})[-/](\d{2})[-/](\d{4})", text)
    if m_dmy:
        return f"{m_dmy.group(3)}-{m_dmy.group(2)}-{m_dmy.group(1)}"
    return text


def _group_into_rows(boxes: List[TextBox]) -> List[List[TextBox]]:
    """Cluster text boxes into horizontal visual rows sorted left-to-right."""
    if not boxes:
        return []
    heights = sorted(b.height for b in boxes)
    median_h = heights[len(heights) // 2]
    row_tol = max(4.0, median_h * 0.65)

    sorted_boxes = sorted(boxes, key=lambda b: (b.page, b.y_center, b.x0))
    rows: List[List[TextBox]] = []
    current_row: List[TextBox] = [sorted_boxes[0]]
    current_y = sorted_boxes[0].y_center
    current_page = sorted_boxes[0].page

    for box in sorted_boxes[1:]:
        if box.page == current_page and abs(box.y_center - current_y) <= row_tol:
            current_row.append(box)
            current_y = sum(b.y_center for b in current_row) / len(current_row)
        else:
            rows.append(sorted(current_row, key=lambda b: b.x0))
            current_row = [box]
            current_y = box.y_center
            current_page = box.page

    rows.append(sorted(current_row, key=lambda b: b.x0))
    return rows


def _mean_conf(boxes: List[TextBox], default: float = 0.0) -> float:
    if not boxes:
        return default
    return round(sum(b.confidence for b in boxes) / len(boxes), 4)


def _merge_adjacent_header_tokens(row: List[TextBox]) -> List[TextBox]:
    """Merge multi-word column headers like 'Unit' + 'Price' or 'Line' + 'Total'."""
    if len(row) <= 1:
        return row
    merged: List[TextBox] = []
    i = 0
    pairs = {("unit", "price"), ("line", "total"), ("gst", "%"), ("place", "of")}
    while i < len(row):
        if i + 1 < len(row):
            a, b = row[i].text.strip().lower(), row[i + 1].text.strip().lower()
            gap = row[i + 1].x0 - row[i].x1
            if (a, b) in pairs and gap < row[i].height * 2.5:
                merged.append(
                    TextBox(
                        text=f"{row[i].text} {row[i + 1].text}",
                        x0=row[i].x0,
                        y0=min(row[i].y0, row[i + 1].y0),
                        x1=row[i + 1].x1,
                        y1=max(row[i].y1, row[i + 1].y1),
                        confidence=(row[i].confidence + row[i + 1].confidence) / 2,
                        page=row[i].page,
                    )
                )
                i += 2
                continue
        merged.append(row[i])
        i += 1
    return merged


def _canonical_col_name(header_text: str) -> Optional[str]:
    t = re.sub(r"[^a-z0-9%]+", " ", header_text.lower()).strip()
    if "description" in t or t in {"item", "particulars"}:
        return "description"
    if "hsn" in t or "sac" in t:
        return "hsn_sac"
    if t in {"qty", "quantity"}:
        return "quantity"
    if "unit" in t and "price" in t or t == "rate":
        return "unit_price"
    if "taxable" in t:
        return "taxable_value"
    if "cgst" in t:
        return "cgst"
    if "sgst" in t:
        return "sgst"
    if "igst" in t:
        return "igst"
    if "gst" in t or t == "tax%" or t == "%":
        return "gst_rate"
    if "total" in t or "amount" in t:
        return "line_total"
    return None


def _parse_line_items(rows: List[List[TextBox]]) -> Tuple[List[Dict[str, Any]], float]:
    """Locate the line-item table header and parse rows using column x-coordinates."""
    header_idx: Optional[int] = None
    col_anchors: List[Tuple[str, float]] = []

    for idx, row in enumerate(rows):
        joined = " ".join(b.text for b in row).lower()
        if "description" in joined and ("qty" in joined or "quantity" in joined) and (
            "price" in joined or "taxable" in joined or "total" in joined
        ):
            header_idx = idx
            merged = _merge_adjacent_header_tokens(row)
            seen: set[str] = set()
            for box in merged:
                cname = _canonical_col_name(box.text)
                if cname and cname not in seen:
                    seen.add(cname)
                    # Left-aligned description anchors near x0; right-aligned numerics near x1
                    anchor = box.x0 if cname == "description" else box.x_center
                    col_anchors.append((cname, anchor))
            break

    if header_idx is None or not col_anchors:
        return [], 0.0

    # Stop markers signaling end of line-items table (space-insensitive for OCR)
    stop_patterns = (
        re.compile(r"terms\s*(&|and)?\s*payment", re.IGNORECASE),
        re.compile(r"payment\s*terms", re.IGNORECASE),
        re.compile(r"taxable\s*value\s*:", re.IGNORECASE),
        re.compile(r"grand\s*total\s*:", re.IGNORECASE),
        re.compile(r"sub\s*total\s*:", re.IGNORECASE),
        re.compile(r"^currency\s*:", re.IGNORECASE),
        re.compile(r"^bank\s*:", re.IGNORECASE),
        re.compile(r"^cgst\s*:", re.IGNORECASE),
        re.compile(r"^sgst\s*:", re.IGNORECASE),
        re.compile(r"^igst\s*:", re.IGNORECASE),
        re.compile(r"^round\s*off\s*:", re.IGNORECASE),
        re.compile(r"computer[- ]?generated", re.IGNORECASE),
    )

    non_desc_cols = [cname for cname, _ in col_anchors if cname != "description"]

    items: List[Dict[str, Any]] = []
    used_boxes: List[TextBox] = []

    for row in rows[header_idx + 1 :]:
        row_text = " ".join(b.text for b in row).strip()
        if not row_text:
            continue
        if any(pat.search(row_text) for pat in stop_patterns):
            break

        # Strategy 1 (preferred, tilt-invariant): exact ordered mapping when the row
        # contains the expected rightmost numeric/code tokens matching header columns.
        assigned: Dict[str, List[str]] = {cname: [] for cname, _ in col_anchors}
        mapped_ordered = False
        if len(row) >= len(non_desc_cols) + 1:
            tail = row[-len(non_desc_cols) :]
            head = row[: -len(non_desc_cols)]
            # Verify rightmost token looks numeric (line_total / amount) and head has text
            if _parse_money(tail[-1].text) is not None and any(re.search(r"[A-Za-z]", b.text) for b in head):
                assigned["description"] = [b.text for b in head]
                for cname, box in zip(non_desc_cols, tail):
                    assigned[cname] = [box.text]
                used_boxes.extend(row)
                mapped_ordered = True

        # Strategy 2 (fallback): nearest column x-anchor with 1-to-1 numeric slots
        if not mapped_ordered:
            hsn_anchor = next((x for name, x in col_anchors if name == "hsn_sac"), None)
            qty_anchor = next((x for name, x in col_anchors if name == "quantity"), None)
            desc_cutoff = min([v for v in (hsn_anchor, qty_anchor) if v is not None], default=None)
            used_cols: set[str] = set()

            for box in row:
                if desc_cutoff is not None and box.x_center < desc_cutoff - 12:
                    assigned.setdefault("description", []).append(box.text)
                else:
                    candidates = [ca for ca in col_anchors if ca[0] == "description" or ca[0] not in used_cols]
                    if not candidates:
                        candidates = col_anchors
                    nearest_col = min(candidates, key=lambda ca: abs(box.x_center - ca[1]))[0]
                    assigned.setdefault(nearest_col, []).append(box.text)
                    if nearest_col != "description":
                        used_cols.add(nearest_col)
                used_boxes.append(box)

        desc = " ".join(assigned.get("description", [])).strip()
        hsn_raw = " ".join(assigned.get("hsn_sac", [])).strip() or None
        qty = _parse_money(" ".join(assigned.get("quantity", [])))
        unit_price = _parse_money(" ".join(assigned.get("unit_price", [])))
        taxable_value = _parse_money(" ".join(assigned.get("taxable_value", [])))
        gst_rate_raw = " ".join(assigned.get("gst_rate", [])).replace("%", "").strip()
        gst_rate = _parse_money(gst_rate_raw)
        cgst = _parse_money(" ".join(assigned.get("cgst", [])))
        sgst = _parse_money(" ".join(assigned.get("sgst", [])))
        igst = _parse_money(" ".join(assigned.get("igst", [])))
        line_total = _parse_money(" ".join(assigned.get("line_total", [])))

        # Handle OCR merging row cells into a single string (e.g., "Item 4802 10 1200.00 ...")
        if not desc or qty is None or line_total is None:
            m = re.match(
                r"^(.+?)\s+(\d{4,8})\s+(\d+(?:\.\d+)?)\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+"
                r"(\d+(?:\.\d+)?)%?\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})$",
                row_text,
            )
            if m:
                desc = m.group(1).strip()
                hsn_raw = m.group(2).strip()
                qty = float(m.group(3))
                unit_price = _parse_money(m.group(4))
                taxable_value = _parse_money(m.group(5))
                gst_rate = float(m.group(6))
                cgst = _parse_money(m.group(7))
                sgst = _parse_money(m.group(8))
                igst = _parse_money(m.group(9))
                line_total = _parse_money(m.group(10))

        # Ignore spurious non-item rows (e.g., stray border artifacts)
        if not desc and taxable_value is None and line_total is None:
            continue
        if qty is None and unit_price is None and line_total is None:
            # Probably a wrapped description line belonging to the previous item
            if items and desc and not re.search(r"\d+\.\d{2}", desc):
                items[-1]["description"] = (items[-1]["description"] + " " + desc).strip()
            continue

        items.append(
            {
                "description": desc,
                "hsn_sac": hsn_raw,
                "quantity": qty,
                "unit_price": unit_price,
                "taxable_value": taxable_value,
                "gst_rate": gst_rate,
                "cgst": cgst if cgst is not None else 0.0,
                "sgst": sgst if sgst is not None else 0.0,
                "igst": igst if igst is not None else 0.0,
                "line_total": line_total,
            }
        )

    return items, _mean_conf(used_boxes, default=0.0)


def _find_after_label(
    rows: List[List[TextBox]],
    label_pattern: re.Pattern[str],
    *,
    allow_same_box_split: bool = True,
) -> Tuple[Optional[str], float]:
    """Find text value following a label anywhere in the reconstructed rows."""
    for row in rows:
        for i, box in enumerate(row):
            m = label_pattern.search(box.text)
            if not m:
                continue
            trailing = box.text[m.end() :].strip(" :\t-")
            if allow_same_box_split and trailing:
                return trailing, round(box.confidence, 4)
            # Otherwise take the immediately adjacent box(es) to the right in the same row
            if i + 1 < len(row):
                # Only pair boxes reasonably close horizontally on summary/form rows
                next_boxes: List[TextBox] = []
                for nxt in row[i + 1 :]:
                    # Stop if hitting another distinct key:value label
                    if ":" in nxt.text and re.match(
                        r"^(invoice|supplier|customer|bill|place|currency|taxable|gst|cgst|sgst|igst|round|grand|state|payment|bank)\b",
                        nxt.text.strip(),
                        re.IGNORECASE,
                    ):
                        break
                    next_boxes.append(nxt)
                if next_boxes:
                    val = " ".join(nb.text for nb in next_boxes).strip(" :\t")
                    if val:
                        return val, _mean_conf(next_boxes)
            # Label existed on the document with a blank value!
            return None, round(box.confidence, 4)
    return None, 0.0


def _find_summary_amount(rows: List[List[TextBox]], label_pattern: re.Pattern[str]) -> Tuple[Optional[float], float]:
    """Extract a numeric value from right-hand summary rows."""
    for row in rows:
        # Check boxes right-to-left or matching label
        for i, box in enumerate(row):
            m = label_pattern.search(box.text)
            if not m:
                continue
            trailing = box.text[m.end() :].strip(" :\t")
            parsed = _parse_money(trailing)
            if parsed is not None:
                return parsed, round(box.confidence, 4)
            # Look to the right on the same visual row (pick closest numeric box)
            candidates = [b for b in row[i + 1 :] if _parse_money(b.text) is not None]
            if candidates:
                best = candidates[0]
                return _parse_money(best.text), round(best.confidence, 4)
    return None, 0.0


def parse_invoice_from_boxes(boxes: List[TextBox]) -> Tuple[Dict[str, Any], Dict[str, float], str]:
    """Parse structured invoice fields and real OCR confidences from positioned TextBoxes."""
    rows = _group_into_rows(boxes)
    raw_text = "\n".join(" | ".join(b.text for b in row) for row in rows)
    field_confs: Dict[str, float] = {}

    # 1. Invoice Number & Invoice Date
    inv_no, conf = _find_after_label(rows, re.compile(r"Invoice\s*No\.?\s*[:\-]?", re.IGNORECASE))
    if inv_no:
        # Clean stray suffix if date got concatenated
        inv_no = re.split(r"\s+Invoice\s*Date", inv_no, flags=re.IGNORECASE)[0].strip()
        field_confs["invoice_number"] = conf

    inv_date_raw, conf = _find_after_label(rows, re.compile(r"Invoice\s*Date\s*[:\-]?", re.IGNORECASE))
    inv_date = _normalize_date(inv_date_raw)
    if inv_date:
        field_confs["invoice_date"] = conf

    # 2. Supplier Name & Customer Name from column-split party boxes
    supplier_name: Optional[str] = None
    customer_name: Optional[str] = None
    sup_header_box: Optional[TextBox] = None
    cust_header_box: Optional[TextBox] = None
    party_row_idx: Optional[int] = None

    sup_hdr_re = re.compile(r"supplier\s*details|^supplier$", re.IGNORECASE)
    cust_hdr_re = re.compile(r"bill\s*to|customer\s*details", re.IGNORECASE)
    sup_row_idx: Optional[int] = None
    cust_row_idx: Optional[int] = None

    for idx, row in enumerate(rows):
        for b in row:
            bt = b.text.strip()
            if sup_header_box is None and sup_hdr_re.search(bt):
                sup_header_box = b
                sup_row_idx = idx
            elif cust_header_box is None and cust_hdr_re.search(bt):
                cust_header_box = b
                cust_row_idx = idx
        if sup_header_box and cust_header_box:
            break

    # Find each name immediately below its own header box (tolerant to slight scan tilt)
    if sup_header_box is not None and sup_row_idx is not None:
        split_x = (
            (sup_header_box.x0 + cust_header_box.x0) / 2.0
            + (cust_header_box.x0 - sup_header_box.x0) * 0.15
            if cust_header_box is not None
            else float("inf")
        )
        for cand_row in rows[sup_row_idx + 1 : sup_row_idx + 3]:
            left_boxes = [b for b in cand_row if b.x_center < split_x and b.y0 > sup_header_box.y0]
            if left_boxes:
                supplier_name = " ".join(b.text for b in left_boxes).strip()
                field_confs["supplier_name"] = _mean_conf(left_boxes)
                break

    if cust_header_box is not None and cust_row_idx is not None:
        split_x = (
            (sup_header_box.x0 + cust_header_box.x0) / 2.0
            + (cust_header_box.x0 - sup_header_box.x0) * 0.15
            if sup_header_box is not None
            else cust_header_box.x0 - 20.0
        )
        for cand_row in rows[cust_row_idx + 1 : cust_row_idx + 3]:
            right_boxes = [b for b in cand_row if b.x_center >= split_x and b.y0 > cust_header_box.y0]
            if right_boxes:
                customer_name = " ".join(b.text for b in right_boxes).strip()
                field_confs["customer_name"] = _mean_conf(right_boxes)
                break

    # 3. GSTINs (keep malformed strings intact so validation flags them; blank stays None!)
    sup_gstin_raw, conf = _find_after_label(rows, re.compile(r"Supplier\s*GSTIN\s*[:\-]?", re.IGNORECASE))
    sup_gstin: Optional[str] = None
    if sup_gstin_raw:
        # Stop if next label like "Customer GSTIN" got merged
        sup_gstin_candidate = re.split(r"\s+Customer\b|\s+Place\b|\s+State\b", sup_gstin_raw, flags=re.IGNORECASE)[0].strip()
        sup_gstin_candidate = sup_gstin_candidate.replace(" ", "").upper()
        # Reject bogus accidental capture of a header word or address
        if sup_gstin_candidate and re.match(r"^[0-9A-Z]{8,18}$", sup_gstin_candidate):
            sup_gstin = sup_gstin_candidate
            field_confs["supplier_gstin"] = conf

    cust_gstin_raw, conf = _find_after_label(rows, re.compile(r"Customer\s*GSTIN\s*[:\-]?", re.IGNORECASE))
    cust_gstin: Optional[str] = None
    if cust_gstin_raw:
        cust_candidate = re.split(r"\s+Place\b|\s+State\b", cust_gstin_raw, flags=re.IGNORECASE)[0].strip()
        cust_candidate = cust_candidate.replace(" ", "").upper()
        if cust_candidate and re.match(r"^[0-9A-Z]{8,18}$", cust_candidate):
            cust_gstin = cust_candidate
            field_confs["customer_gstin"] = conf

    # 4. Place of supply & supplier state
    pos_raw, conf = _find_after_label(rows, re.compile(r"Place\s*of\s*Supply\s*[:\-]?", re.IGNORECASE))
    pos_name: Optional[str] = None
    pos_code: Optional[str] = None
    if pos_raw:
        m_pos = re.match(r"^([A-Za-z\s]+?)\s*(?:\((\d{2})\))?$", pos_raw.strip())
        if m_pos:
            pos_name = m_pos.group(1).strip()
            pos_code = m_pos.group(2)
        else:
            pos_name = pos_raw.strip()
        if not pos_code and pos_name:
            for code, st in INDIAN_STATE_CODES.items():
                if st.lower() in pos_name.lower():
                    pos_code = code
                    break
        field_confs["place_of_supply"] = conf

    sup_state_code: Optional[str] = None
    sup_state_name: Optional[str] = None
    if sup_gstin and len(sup_gstin) >= 2 and sup_gstin[:2] in INDIAN_STATE_CODES:
        sup_state_code = sup_gstin[:2]
        sup_state_name = INDIAN_STATE_CODES[sup_state_code]
    else:
        st_raw, _ = _find_after_label(rows, re.compile(r"^State\s*[:\-]?", re.IGNORECASE))
        if st_raw:
            m_st = re.match(r"^([A-Za-z\s]+?)\s*(?:\((\d{2})\))?$", st_raw.strip())
            if m_st and m_st.group(2) in INDIAN_STATE_CODES:
                sup_state_name = m_st.group(1).strip()
                sup_state_code = m_st.group(2)

    # 5. Currency
    currency_raw, _ = _find_after_label(rows, re.compile(r"Currency\s*[:\-]?", re.IGNORECASE))
    currency = "INR"
    if currency_raw:
        m_cur = re.search(r"\b([A-Z]{3})\b", currency_raw.upper())
        if m_cur:
            currency = m_cur.group(1)

    # 6. Line items
    line_items, items_conf = _parse_line_items(rows)
    if line_items:
        field_confs["line_items"] = items_conf

    # 7. Summary amounts (restrict search to rows below the table header when possible)
    taxable_value, c = _find_summary_amount(rows, re.compile(r"^Taxable\s*Value\s*[:\-]?", re.IGNORECASE))
    if taxable_value is not None:
        field_confs["taxable_value"] = c

    gst_rate, c = _find_summary_amount(rows, re.compile(r"^GST\s*Rate\s*[:\-]?", re.IGNORECASE))
    if gst_rate is not None:
        field_confs["gst_rate"] = c

    cgst, c = _find_summary_amount(rows, re.compile(r"^CGST\s*[:\-]?", re.IGNORECASE))
    if cgst is not None:
        field_confs["cgst"] = c

    sgst, c = _find_summary_amount(rows, re.compile(r"^SGST\s*[:\-]?", re.IGNORECASE))
    if sgst is not None:
        field_confs["sgst"] = c

    igst, c = _find_summary_amount(rows, re.compile(r"^IGST\s*[:\-]?", re.IGNORECASE))
    if igst is not None:
        field_confs["igst"] = c

    round_off, _ = _find_summary_amount(rows, re.compile(r"^Round\s*Off\s*[:\-]?", re.IGNORECASE))
    grand_total, c = _find_summary_amount(rows, re.compile(r"^Grand\s*Total\s*[:\-]?", re.IGNORECASE))
    if grand_total is not None:
        field_confs["grand_total"] = c

    fields: Dict[str, Any] = {
        "invoice_number": inv_no,
        "invoice_date": inv_date,
        "supplier_name": supplier_name,
        "supplier_gstin": sup_gstin,
        "supplier_state": sup_state_name,
        "supplier_state_code": sup_state_code,
        "customer_name": customer_name,
        "customer_gstin": cust_gstin,
        "place_of_supply": pos_name,
        "place_of_supply_code": pos_code,
        "currency": currency,
        "line_items": line_items,
        "taxable_value": taxable_value,
        "gst_rate": gst_rate,
        "cgst": cgst if cgst is not None else 0.0,
        "sgst": sgst if sgst is not None else 0.0,
        "igst": igst if igst is not None else 0.0,
        "round_off": round_off if round_off is not None else 0.0,
        "grand_total": grand_total,
    }
    return fields, field_confs, raw_text


# ---------------------------------------------------------------------------
# Optional Vision LLM Extraction Backend
# ---------------------------------------------------------------------------

def _extract_with_vision_llm(file_path: Path, file_type: str) -> Tuple[Dict[str, Any], Dict[str, float], str, str, Optional[float]]:
    """Extract invoice JSON using an OpenAI-compatible Vision LLM API.

    Reads `OPENAI_API_KEY` (default) or `VISION_API_KEY` + `VISION_API_BASE_URL`.
    Raises RuntimeError if no API key or `openai` package is available.
    """
    api_key = os.getenv("VISION_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Vision LLM backend requires OPENAI_API_KEY or VISION_API_KEY in environment/.env."
        )
    base_url = os.getenv("VISION_API_BASE_URL") or None
    model = os.getenv("VISION_MODEL") or os.getenv("OPENAI_VISION_MODEL") or "gpt-4o-mini"

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install `openai>=1.50.0` to use `--backend vision_llm`.") from exc

    if file_type == "pdf":
        images = _render_pdf_pages(file_path, dpi=180)
    else:
        images = [Image.open(file_path).convert("RGB")]

    content_parts: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Extract all invoice fields into strict JSON matching this schema:\n"
                f"{json.dumps(export_json_schema())}\n"
                "Rules: return ONLY valid JSON with an extra optional key `_self_confidence` (0..1). "
                "Never invent missing fields; use null when absent or unreadable. "
                "Report numbers exactly as printed on the invoice even if arithmetic is wrong."
            ),
        }
    ]
    for img in images[:3]:
        from io import BytesIO

        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        content_parts.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )

    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content_parts}],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    raw = response.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    self_conf = parsed.pop("_self_confidence", None)
    if self_conf is not None:
        self_conf = max(0.0, min(1.0, float(self_conf)))

    # Conservative default field confidence until validated by `validate.py` and `confidence.py`
    base_conf = 0.88 if self_conf is None else min(0.92, self_conf)
    field_confs = {k: base_conf for k, v in parsed.items() if v not in (None, "", [])}
    return parsed, field_confs, raw, model, self_conf


# ---------------------------------------------------------------------------
# Unified Extraction Entrypoint
# ---------------------------------------------------------------------------

def _run_local_ocr(images: List[Image.Image], prefer: str = "auto") -> Tuple[List[TextBox], str, bool]:
    """Run Tesseract if available/requested, otherwise RapidOCR local ONNX OCR."""
    tess_cmd = find_tesseract_binary()
    if prefer == "tesseract":
        if not tess_cmd:
            raise RuntimeError(
                "Tesseract OCR executable not found. Install Tesseract on Windows or set TESSERACT_CMD, "
                "or use `--backend rapidocr` / `--backend auto`."
            )
        return _extract_boxes_tesseract(images, tess_cmd), "tesseract", False

    if prefer == "rapidocr":
        return _extract_boxes_rapidocr(images), "rapidocr-onnxruntime", False

    # `auto` / `ocr`: prefer Tesseract if installed, else local RapidOCR fallback
    if tess_cmd:
        return _extract_boxes_tesseract(images, tess_cmd), "tesseract", False
    return _extract_boxes_rapidocr(images), "rapidocr-onnxruntime", True


def extract_invoice(file_path: Path, *, backend: str = "auto", dpi: int = 220) -> ExtractedInvoiceRecord:
    """Extract a single PDF or image invoice into an `ExtractedInvoiceRecord`."""
    start = time.perf_counter()
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext} ({file_path.name})")

    file_type = "pdf" if ext == ".pdf" else "image"
    invoice_id = file_path.stem
    fallback_used = False
    ocr_engine = ""
    extraction_method = backend
    pages_processed = 1
    model_name: Optional[str] = None
    model_self_conf: Optional[float] = None
    ocr_line_count = 0
    mean_ocr_conf: Optional[float] = None

    if backend == "vision_llm":
        fields, field_confs, raw_text, model_name, model_self_conf = _extract_with_vision_llm(
            file_path, file_type
        )
        ocr_engine = "vision_llm"
        extraction_method = f"vision_llm ({model_name})"
        ocr_line_count = len(raw_text.splitlines())
        mean_ocr_conf = model_self_conf
    else:
        boxes: List[TextBox] = []
        if file_type == "pdf" and backend in {"auto", "pymupdf"}:
            boxes, pages_processed = _extract_boxes_pymupdf(file_path)
            total_chars = sum(len(b.text) for b in boxes)
            if total_chars >= MIN_DIGITAL_PDF_CHARS:
                ocr_engine = "pymupdf-text"
                extraction_method = "pymupdf_text"
            else:
                # Scanned / image-only PDF: rasterize and run real local OCR!
                images = _render_pdf_pages(file_path, dpi=dpi)
                pages_processed = len(images)
                boxes, ocr_engine, _ = _run_local_ocr(images, prefer="auto")
                extraction_method = f"ocr_scanned_pdf ({ocr_engine})"
                fallback_used = True
        elif file_type == "pdf":
            # Force OCR (`ocr`, `rapidocr`, `tesseract`) on PDF
            images = _render_pdf_pages(file_path, dpi=dpi)
            pages_processed = len(images)
            boxes, ocr_engine, fallback_used = _run_local_ocr(images, prefer=backend)
            extraction_method = f"ocr_pdf ({ocr_engine})"
        else:
            # Image input
            images = [Image.open(file_path).convert("RGB")]
            pages_processed = 1
            prefer = backend if backend in {"tesseract", "rapidocr"} else "auto"
            boxes, ocr_engine, fallback_used = _run_local_ocr(images, prefer=prefer)
            extraction_method = f"ocr_image ({ocr_engine})"

        ocr_line_count = len(boxes)
        mean_ocr_conf = _mean_conf(boxes, default=0.0)
        fields, field_confs, raw_text = parse_invoice_from_boxes(boxes)

    # Validate against strict Pydantic Invoice schema
    schema_errors: List[str] = []
    schema_valid = False
    try:
        Invoice.model_validate(fields)
        schema_valid = True
    except ValidationError as exc:
        schema_errors = [
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        ]

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
    metadata = ExtractionMetadata(
        source_file=file_path.name,
        file_type=file_type,  # type: ignore[arg-type]
        extraction_method=extraction_method,
        ocr_engine=ocr_engine,
        fallback_used=fallback_used,
        pages_processed=pages_processed,
        ocr_line_count=ocr_line_count,
        mean_ocr_confidence=mean_ocr_conf,
        processing_time_ms=elapsed_ms,
        model_name=model_name,
        model_self_confidence=model_self_conf,
    )
    return ExtractedInvoiceRecord(
        invoice_id=invoice_id,
        extracted_fields=fields,
        field_raw_confidences=field_confs,
        schema_valid=schema_valid,
        schema_errors=schema_errors,
        metadata=metadata,
        raw_text=raw_text,
    )


def run_pipeline(
    input_dir: Path = SAMPLE_DIR,
    output_dir: Path = EXTRACTED_DIR,
    *,
    backend: str = "auto",
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    dpi: int = 220,
) -> Dict[str, Any]:
    """Extract, validate, score confidence, and route all invoices in `input_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("*.json"):
        stale.unlink()

    files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No PDF or image invoices found in {input_dir}")

    processed: List[Tuple[ExtractedInvoiceRecord, Any, Any]] = []

    print(f"Running Day 15 pipeline on {len(files)} invoices (backend={backend})...\n")
    for path in files:
        record = extract_invoice(path, backend=backend, dpi=dpi)
        validation = validate_invoice(record.invoice_id, record.extracted_fields)
        confidence = score_invoice(
            record.invoice_id,
            record.extracted_fields,
            record.field_raw_confidences,
            validation,
            mean_ocr_confidence=record.metadata.mean_ocr_confidence,
            model_self_confidence=record.metadata.model_self_confidence,
        )

        # Save structured JSON per invoice
        out_payload = {
            **record.model_dump(),
            "validation": validation.model_dump(),
            "confidence": confidence.model_dump(),
        }
        out_file = output_dir / f"{record.invoice_id}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2)

        processed.append((record, validation, confidence))
        v_str = "PASS" if validation.is_valid else f"FAIL({len(validation.errors)}e)"
        print(
            f"  {record.invoice_id} [{record.metadata.source_file:11s}] | "
            f"{record.metadata.ocr_engine:20s} | "
            f"val={v_str:10s} | warn={len(validation.warnings)} | "
            f"conf={confidence.overall_confidence:.3f} ({confidence.reliability_tier:6s}) | "
            f"schema={'OK' if record.schema_valid else 'ERR'} | "
            f"{record.metadata.processing_time_ms:6.1f} ms"
        )

    queue_payload, approved_payload = route_invoices(
        processed,
        confidence_threshold=confidence_threshold,
        queue_output_path=QUEUE_PATH,
        approved_output_path=APPROVED_PATH,
    )

    print(
        f"\nSaved {len(processed)} JSON results to {output_dir}\n"
        f"Approval Queue: {queue_payload['summary']['flagged_for_human_review']} flagged -> {QUEUE_PATH}\n"
        f"Auto-Approved:  {approved_payload['summary']['auto_approved_count']} passed -> {APPROVED_PATH}"
    )
    return {
        "processed_count": len(processed),
        "queue_summary": queue_payload["summary"],
        "approved_summary": approved_payload["summary"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 15 Invoice Extraction & Validation Pipeline")
    parser.add_argument(
        "--backend",
        choices=["auto", "ocr", "rapidocr", "tesseract", "pymupdf", "vision_llm"],
        default="auto",
        help="Extraction backend (default: auto).",
    )
    parser.add_argument("--input-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=EXTRACTED_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    run_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        backend=args.backend,
        confidence_threshold=args.threshold,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
