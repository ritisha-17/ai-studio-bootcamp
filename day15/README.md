# Day 15 – Document AI for Invoices and Tenders

Build an end-to-end **Invoice Extraction, GST Validation, Confidence Scoring, Accuracy Evaluation, and Human-in-the-Loop Approval Pipeline** for 15 realistic synthetic Indian GST invoices (PDF, scanned image-only PDF, PNG, and JPG).

No previous day folders (`day2`–`day14`) were modified or deleted. All invoice companies, addresses, GSTINs, and figures are **100% synthetic**.

---

## Project Objective & Architecture

The pipeline extracts structured invoice JSON from mixed-format documents, verifies Indian GST arithmetic rules automatically, calculates field-level and invoice-level reliability scores without blindly trusting model self-confidence, evaluates real extraction accuracy against a ground-truth dataset, and separates cleanly validated invoices from flagged items needing human review.

```mermaid
flowchart LR
    I["sample_invoices/ (15 PDFs & Images)"] --> E["extract.py"]
    E --> B{"Backend Selection"}
    B -->|Digital PDF| P["PyMuPDF Text/BBox"]
    B -->|Image / Scanned PDF| O["Local OCR (Tesseract / RapidOCR)"]
    B -->|Optional API Key| V["Vision LLM (OpenAI-compatible)"]
    P --> R["extracted/*.json"]
    O --> R
    V --> R
    R --> VAL["validate.py (GST & Math Checks)"]
    VAL --> C["confidence.py (Field & Invoice Score)"]
    C --> Q{"approval_queue.py"}
    Q -->|Flagged| AQ["approval_queue.json (5)"]
    Q -->|Clean + High Conf| AP["approved_invoices.json (10)"]
    R --> EV["evaluate.py vs ground_truth.json"]
    EV --> ACC["accuracy.csv & evaluation_report.md"]
```

### Reused Repository Knowledge & Patterns

- **Pydantic v2 Schema Conventions:** follows `day5/schema.py` and `day13/app/schemas.py` (strict typing, field validators, JSON Schema export).
- **PyMuPDF Document Parsing:** builds on `day8/ingest/parser.py`, extending `pymupdf` extraction with positioned line bounding boxes for table-column alignment and rasterizing image-only PDFs for OCR.
- **CSV Evaluation Pattern:** follows `day5/evaluate.py` by comparing actual model/OCR predictions against ground truth and exporting `accuracy.csv` without fabricating results.
- **Configuration Hygiene:** matches `day13/.env.example` and `day14/.env.example` (optional API keys loaded via `python-dotenv`, never committed).

---

## Files Created (`day15/`)

| File / Folder | Purpose |
|---|---|
| `schema.py` | Strict Pydantic v2 `Invoice` & `LineItem` models, Indian state codes, GSTIN format & modulo-36 checksum helpers, wrapper models, and JSON Schema export. |
| `invoice_schema.json` | Exported JSON Schema generated directly from `schema.py`. |
| `generate_samples.py` | Generates 15 diverse synthetic GST invoices (digital PDFs, scanned image-only PDF, clean PNG, noisy/tilted PNG, compressed JPG) and `ground_truth.json`. |
| `sample_invoices/` | 15 synthetic invoice inputs (`INV-001.pdf` through `INV-015.jpg`). |
| `ground_truth.json` | Literal printed values and scenario labels for all 15 synthetic invoices. |
| `extract.py` | Modular extraction pipeline supporting `auto`, `ocr`, `rapidocr`, `tesseract`, `pymupdf`, and optional `vision_llm` backends. |
| `validate.py` | Automatic Indian GST, GSTIN, line-item math, intra/inter-state tax-type, and rounding validation engine. |
| `confidence.py` | Transparent field-level and invoice-level confidence calculator with hard safety caps. |
| `approval_queue.py` | Human-in-the-loop router separating flagged invoices (`approval_queue.json`) from cleanly approved invoices (`approved_invoices.json`). |
| `evaluate.py` | Computes real field-wise accuracy against `ground_truth.json` and writes `accuracy.csv` and `evaluation_report.md`. |
| `extracted/` | Structured JSON output (fields, OCR confidences, metadata, validation, confidence) for all 15 invoices. |
| `approval_queue.json` | Flagged invoices with priority, reasons, validation errors, schema errors, and specific fields needing review. |
| `approved_invoices.json` | Auto-approved invoices that passed all checks above the confidence threshold (kept strictly separate from the approval queue). |
| `accuracy.csv` | Real field-wise correct counts, totals, accuracy percentages, and mismatch samples. |
| `evaluation_report.md` | Auto-generated evaluation report with headline metrics, error breakdown, and per-invoice summary. |
| `test_day15.py` | Automated `pytest` suite covering schema validation, GST checks, confidence caps, approval routing, and end-to-end extraction. |
| `requirements.txt` | Python dependencies for Windows execution. |
| `.env.example` | Safe environment variable template for optional Tesseract path and Vision LLM API keys. |

---

## Invoice Schema (`schema.py`)

Core fields defined on `Invoice` and `LineItem`:

- **Document Identifiers:** `invoice_number` (`str`), `invoice_date` (`date`, ISO `YYYY-MM-DD`), `currency` (`str`, default `"INR"`)
- **Party Details:** `supplier_name`, `supplier_gstin` (validated 15-character format + Indian state code), `supplier_state`, `supplier_state_code`, `customer_name`, `customer_gstin` (optional), `place_of_supply`, `place_of_supply_code`
- **Computed Field:** `is_inter_state` (`True` when supplier state code ≠ place of supply code)
- **Line Items (`List[LineItem]`, min 1):** `description`, `hsn_sac`, `quantity` (`> 0`), `unit_price` (`≥ 0`), `taxable_value` (`≥ 0`), `gst_rate` (`0–100`), `cgst`, `sgst`, `igst`, `line_total`
- **Totals:** `taxable_value`, `gst_rate`, `cgst`, `sgst`, `igst`, `round_off`, `grand_total`

All `extracted/*.json` outputs wrap extracted fields in `ExtractedInvoiceRecord` (allowing nullable/malformed raw values without crashing the pipeline), then validate against strict `Invoice.model_validate(...)` to record `schema_valid` and `schema_errors`.

---

## OCR vs Vision LLM Comparison

| Dimension | Local PyMuPDF (Digital PDF) | Local OCR (Tesseract / RapidOCR) | Vision LLM (`--backend vision_llm`) |
|---|---|---|---|
| **Best For** | Clean, born-digital PDFs | Scanned PDFs, PNG/JPG invoices, offline/private runs | Complex/varying layouts, handwritten or heavily skewed scans |
| **Speed (CPU)** | ~4–15 ms / invoice | ~8–12 s / invoice (RapidOCR ONNX CPU) | ~1–4 s / invoice (network latency) |
| **Cost & Privacy** | Free, 100% local | Free, 100% local | Paid API per image token; sends image to external API |
| **Confidence Signal** | Fixed 0.97 text-layer reliability | Real per-box neural/OCR confidence scores | Optional `_self_confidence` (never blindly trusted) |
| **Observed Weakness** | Cannot read rasterized scans | May drop spaces inside words or shift columns on tilted scans (`INV-013`) | Can hallucinate or "auto-correct" vendor math errors unless prompted carefully |

> **Backend availability note:** If Tesseract (`tesseract.exe`) is installed on Windows (or `TESSERACT_CMD` is set), `--backend ocr` and `--backend auto` use Tesseract automatically. Because Tesseract was not pre-installed on this machine, the local pipeline ran **RapidOCR (`rapidocr-onnxruntime`)**, a genuine CPU-local neural OCR engine returning real bounding boxes and confidence scores. Optional Vision LLM extraction works whenever `OPENAI_API_KEY` (or `VISION_API_KEY` + `VISION_API_BASE_URL`) is configured in `.env`.

---

## Extraction Workflow

1. **Input Detection:** accepts `.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`.
2. **Reading:**
   - Digital PDFs (`>= 40` embedded text chars) use PyMuPDF positioned text spans.
   - Image-only PDFs (e.g., `INV-014.pdf`) are detected automatically, rasterized at 220 DPI via PyMuPDF, and passed to local OCR.
   - Image files (`INV-008.png`, `INV-012.png`, `INV-013.png`, `INV-015.jpg`) go straight to local OCR.
3. **Layout-Aware Parsing:** groups recognized boxes into horizontal rows, handles space-insensitive label matching (e.g., `SUPPLIERDETAILS`), aligns party boxes below their respective headers, and maps line-item columns using ordered right-to-left token matching with an x-coordinate fallback.
4. **No Hardcoding:** zero lookup tables or ground-truth peeking; every number and string comes straight from OCR/PDF text or the Vision LLM response.

---

## GST Validation Rules (`validate.py`)

- **Required Fields:** verifies presence of `invoice_number`, `invoice_date`, `supplier_name`, `supplier_gstin`, `customer_name`, `line_items`, `taxable_value`, `gst_rate`, `grand_total`.
- **GSTIN Validation:** checks 15-character Indian GSTIN regex, valid 2-digit state code, and modulo-36 weighted checksum (`GSTIN_CHECKSUM_MISMATCH` warning on checksum failure; `INVALID_GSTIN_FORMAT` error on malformed format).
- **Line Item Math:** `Quantity × Unit Price = Line Taxable Value` and `Line Taxable Value + CGST + SGST + IGST = Line Total`.
- **Multi-Slab Support:** validates GST rates per line item (handles mixed-rate invoices like `INV-005` with 12% + 18%).
- **Intra-State Supply** (same state code): expects `CGST = Taxable × rate/2`, `SGST = Taxable × rate/2`, and `IGST = 0`.
- **Inter-State Supply** (different state code): expects `IGST = Taxable × rate`, and `CGST = SGST = 0`.
- **Invoice Totals:** `Sum(line_items.taxable_value) = taxable_value` and `taxable_value + CGST + SGST + IGST + round_off = grand_total`.
- **Rounding Tolerance:**
  - `|diff| <= ₹0.01`: exact pass
  - `₹0.01 < |diff| <= ₹1.00`: pass with **rounding warning** (demonstrated on `INV-009.pdf`, ₹0.36 diff)
  - `|diff| > ₹1.00`: **validation error** (demonstrated on `INV-010.pdf`, ₹500.00 diff)

---

## Confidence Score Calculation (`confidence.py`)

The scorer intentionally **does not trust a model's self-reported confidence**. Each invoice receives both field-level scores and an overall score in `[0.0, 1.0]`:

- **Field-Level Confidence:**
  - Starts from actual OCR box/span confidence for that field.
  - Required missing field → `0.00` (`low`).
  - Field with validation error(s) → penalized by `50%` (+`15%` per additional error, capped at `85%`).
  - Field with warning(s) → penalized by `8%` per warning (capped at `25%`).
- **Invoice-Level Formula:**
  ```
  raw_overall = 0.65 * weighted_field_score
              + 0.15 * required_completeness_score
              + 0.20 * validation_score
  ```
  where critical fields (`supplier_gstin`, `grand_total`, `taxable_value`, `invoice_number`, `line_items`) carry higher weights (`1.5–1.6` vs `0.9–1.2`), and `validation_score = max(0, checks_passed/checks_run - 0.08*errors - 0.02*warnings)`.
- **Hard Safety Caps:**
  - Any missing required field caps overall confidence at **`0.69`** (`low`).
  - Any validation error caps overall confidence at **`0.72`** (`medium`).
- **Model Self-Confidence Gap:** if a Vision LLM provides `_self_confidence`, the pipeline records `model_self_confidence_gap = model_self_confidence - overall_confidence` so overconfident hallucinations are exposed clearly.
- **Tiers:** `>= 0.85` = `high`, `0.70–0.84` = `medium`, `< 0.70` = `low`.

---

## Human-in-the-Loop Approval Process (`approval_queue.py`)

An invoice is routed to `approval_queue.json` if **any** of the following apply:
1. Missing required field(s)
2. One or more GST / arithmetic / GSTIN validation errors
3. `overall_confidence < 0.80` (configurable via `--threshold` or `CONFIDENCE_THRESHOLD`)
4. Strict Pydantic `Invoice` schema validation failure

- **Priority:** `high` for missing required fields, critical GST/GSTIN/total errors, `>= 2` validation errors, or confidence `< 0.65`; `medium` otherwise.
- **Strict Separation:** cleanly validated invoices (`10`) are written to `approved_invoices.json`, never mixed into `approval_queue.json` (`5`).

---

## Setup & Execution (Windows / PowerShell)

```powershell
# 1. Navigate to day15 inside the repository
cd C:\Users\HP\OneDrive\Desktop\ai-studio-bootcamp\day15

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. (Optional) Export Invoice JSON Schema
python schema.py

# 4. (Optional) Regenerate the 15 synthetic invoices & ground truth
python generate_samples.py

# 5. Run extraction, GST validation, confidence scoring, and approval routing
python extract.py --backend auto

# Optional alternative backends:
#   python extract.py --backend rapidocr     # force RapidOCR on all PDFs & images
#   python extract.py --backend tesseract    # requires Tesseract binary on Windows
#   python extract.py --backend vision_llm   # requires OPENAI_API_KEY / VISION_API_KEY

# 6. Evaluate extraction accuracy against ground_truth.json
python evaluate.py

# 7. Run automated tests
python -m pytest test_day15.py -v
```

### Optional Tesseract Installation on Windows
To enable `--backend tesseract`, install Tesseract OCR (e.g., UB Mannheim installer) to `C:\Program Files\Tesseract-OCR\tesseract.exe` or set `TESSERACT_CMD` in `.env`. Without it, `extract.py` automatically runs local `rapidocr-onnxruntime`.

---

## Actual Results (Measured on `day15/extracted/`)

From `python extract.py --backend auto` and `python evaluate.py`:

### Headline Summary
- **Invoices Processed:** 15 / 15 (10 digital PDFs, 1 scanned image-only PDF, 3 PNGs, 1 JPG)
- **Overall Field Accuracy:** **202 / 210 (96.19%)**
- **GST / Total Validation:** **10 passed** (1 with minor rounding warning), **5 failed**, **1 warning**
- **Auto-Approved (`approved_invoices.json`):** **10**
- **Human Approval Queue (`approval_queue.json`):** **5** (all 5 high priority)

### Field-Wise Accuracy (`accuracy.csv`)

| Field | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `invoice_number` | 15 | 15 | 100.00% |
| `invoice_date` | 15 | 15 | 100.00% |
| `supplier_name` | 13 | 15 | 86.67% |
| `supplier_gstin` | 15 | 15 | 100.00% |
| `customer_name` | 14 | 15 | 93.33% |
| `customer_gstin` | 15 | 15 | 100.00% |
| `place_of_supply` | 15 | 15 | 100.00% |
| `taxable_value` | 15 | 15 | 100.00% |
| `gst_rate` | 15 | 15 | 100.00% |
| `cgst` | 15 | 15 | 100.00% |
| `sgst` | 15 | 15 | 100.00% |
| `igst` | 15 | 15 | 100.00% |
| `grand_total` | 15 | 15 | 100.00% |
| `line_items_exact` | 10 | 15 | 66.67% |
| `line_item_description` | 19 | 27 | 70.37% |
| `quantity` | 25 | 27 | 92.59% |
| `unit_price` | 25 | 27 | 92.59% |
| `line_total` | 27 | 27 | 100.00% |
| **`OVERALL_INVOICE_FIELDS`** | **202** | **210** | **96.19%** |

### Invoices Routed to `approval_queue.json` (5)

| Invoice | File | Confidence | Errors | Reason |
|---|---|---:|---:|---|
| `INV-012` | `INV-012.png` | 0.690 (`low`) | 1 | Missing required `supplier_gstin` + schema error |
| `INV-013` | `INV-013.png` | 0.705 (`medium`) | 9 | Real OCR column shift on tilted/noisy scan caught by line-item & taxable-sum checks |
| `INV-010` | `INV-010.pdf` | 0.720 (`medium`) | 1 | `GRAND_TOTAL_MISMATCH` (+Rs. 500.00 arithmetic error) |
| `INV-011` | `INV-011.pdf` | 0.720 (`medium`) | 4 | `WRONG_TAX_TYPE_INTER_STATE` (CGST+SGST billed instead of IGST) |
| `INV-015` | `INV-015.jpg` | 0.720 (`medium`) | 1 | `INVALID_GSTIN_FORMAT` (`27INVALID1234X`) + schema error |

Meanwhile, `INV-009.pdf` (minor Rs. 0.36 rounding difference) passed validation with a warning (`GRAND_TOTAL_MISMATCH_ROUNDING`, confidence `0.971`) and was cleanly auto-approved into `approved_invoices.json`, along with `INV-001`–`INV-008` and the scanned image-only PDF `INV-014.pdf` (OCR'd via RapidOCR, confidence `0.991`).

---

## Limitations & Future Work

1. **OCR Spacing & Skew Sensitivity:** RapidOCR occasionally omits inter-word spaces (e.g., `Tapi GreenEnergySolutions` in `INV-015`, `IndustrialSensorModuleKit` in `INV-008`) and shifted line-item columns on the 1.4° tilted/noisy `INV-013.png`. Adding OpenCV deskewing/binarization preprocessing before OCR would improve tilted scan accuracy.
2. **Layout Generality:** The rule-based bounding-box parser works reliably on standard GST invoice layouts, but drastically different vendor templates (multi-page continuation tables, vertical sidebars, handwritten bills) would benefit from a Vision LLM or fine-tuned layout transformer (`--backend vision_llm` is already wired for this).
3. **Single-Currency & Synthetic Scope:** Currently validates INR GST invoices; extending to multi-currency FX conversion, TDS/TCS deductions, HSN master lookup, and **tender BOQ documents** is natural follow-on work.
4. **No Interactive Review UI:** `approval_queue.json` is ready to feed into a FastAPI/Streamlit reviewer dashboard (reusing Day 13 FastAPI patterns) to approve, correct, and re-submit invoices.
