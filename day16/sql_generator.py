"""Day 16 - Modular Text-to-SQL Generator (LLM + Safe Local Fallback).

Supports:
1. Groq API (`GROQ_API_KEY`, default model `openai/gpt-oss-20b`, matching Day 10-14).
2. OpenAI API (`OPENAI_API_KEY`, default model `gpt-4o-mini`).
3. Any OpenAI-compatible endpoint (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).
4. Local deterministic fallback mode when no API key is configured (or when
   `SQL_GENERATOR_MODE=fallback`).

Security note:
- API keys are loaded strictly from environment variables / `.env` and are NEVER
  hardcoded or logged.
- In `local-fallback` mode, requests asking for destructive operations (DELETE,
  DROP, etc.), multi-statement injections, or unauthorized system tables (`pg_shadow`)
  are intentionally translated into their literal candidate SQL strings so that
  `sql_validator.py` is genuinely exercised end-to-end before execution.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from schema_prompt import build_system_prompt, build_user_prompt

DAY16_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY16_DIR.parent

# Load environment variables from repo root or day16/.env (never logs secret values)
load_dotenv(REPO_ROOT / ".env")
load_dotenv(DAY16_DIR / ".env")

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"


@dataclass
class GeneratedSQL:
    """Output produced by `SQLGenerator.generate()`."""

    question: str
    sql: str
    mode: str
    model: str
    dialect: str
    refused: bool = False
    refusal_reason: Optional[str] = None
    error: Optional[str] = None


def _strip_markdown_fences(text: str) -> str:
    """Remove optional ```sql ... ``` wrappers returned by LLMs."""
    cleaned = (text or "").strip()
    fence_match = re.match(r"^```(?:sql)?\s*(.*?)\s*```$", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _extract_limit_from_text(text: str, default_limit: int = 100) -> int:
    """Extract an optional explicit top-N / limit-N count mentioned in the question."""
    match = re.search(r"\b(?:top|first|limit)\s+(\d+)\b", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return default_limit


class SQLGenerator:
    """Generates SQL from natural-language questions using an LLM or local fallback."""

    def __init__(
        self,
        dialect: str = "sqlite",
        max_limit: int = 100,
        mode: Optional[str] = None,
        timeout_seconds: int = 20,
    ) -> None:
        self.dialect = dialect.lower()
        self.max_limit = max_limit
        self.timeout_seconds = timeout_seconds
        self.requested_mode = (mode or os.getenv("SQL_GENERATOR_MODE", "auto")).strip().lower()

        self.provider, self.api_key, self.api_url, self.model = self._resolve_provider()

    def _resolve_provider(self) -> tuple[str, Optional[str], Optional[str], str]:
        if self.requested_mode == "fallback":
            return "local-fallback", None, None, "deterministic-rules-v1"

        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key and self.requested_mode in ("auto", "groq"):
            return (
                "groq-llm",
                groq_key,
                DEFAULT_GROQ_URL,
                os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            )

        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key and self.requested_mode in ("auto", "openai"):
            return (
                "openai-llm",
                openai_key,
                DEFAULT_OPENAI_URL,
                os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            )

        custom_key = os.getenv("LLM_API_KEY")
        custom_url = os.getenv("LLM_BASE_URL")
        if custom_key and custom_url and self.requested_mode in ("auto", "custom"):
            chat_url = custom_url.rstrip("/")
            if not chat_url.endswith("/chat/completions"):
                chat_url = f"{chat_url}/chat/completions"
            return (
                "custom-llm",
                custom_key,
                chat_url,
                os.getenv("LLM_MODEL", DEFAULT_OPENAI_MODEL),
            )

        return "local-fallback", None, None, "deterministic-rules-v1"

    def generate(self, question: str) -> GeneratedSQL:
        """Translate a natural-language question into SQL (or a refusal)."""
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return GeneratedSQL(
                question="",
                sql="",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
                refused=True,
                refusal_reason="Question is empty. Please provide a question about vendor_payments.",
            )

        if self.provider != "local-fallback" and self.api_key and self.api_url:
            return self._generate_via_llm(cleaned_q)

        return self._generate_fallback(cleaned_q)

    def _generate_via_llm(self, question: str) -> GeneratedSQL:
        """Call configured OpenAI-compatible chat completions endpoint."""
        system_prompt = build_system_prompt(max_limit=self.max_limit, dialect=self.dialect)
        user_prompt = build_user_prompt(question)

        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        req = urllib.request.Request(
            self.api_url,  # type: ignore[arg-type]
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            sql_or_refusal = _strip_markdown_fences(content)
            if sql_or_refusal.upper().startswith("REFUSED:"):
                return GeneratedSQL(
                    question=question,
                    sql="",
                    mode=self.provider,
                    model=self.model,
                    dialect=self.dialect,
                    refused=True,
                    refusal_reason=sql_or_refusal[len("REFUSED:") :].strip() or "Refused by model.",
                )
            return GeneratedSQL(
                question=question,
                sql=sql_or_refusal,
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )
        except urllib.error.HTTPError as exc:
            # Never leak request headers/API keys in error output
            return GeneratedSQL(
                question=question,
                sql="",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
                error=f"LLM API returned HTTP {exc.code}. Configure fallback or check API settings.",
            )
        except Exception as exc:
            return GeneratedSQL(
                question=question,
                sql="",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
                error=f"LLM API request failed ({type(exc).__name__}).",
            )

    def _generate_fallback(self, question: str) -> GeneratedSQL:
        """Deterministic fallback SQL translator for offline testing without an API key."""
        q = question.strip()
        ql = q.lower()
        limit = _extract_limit_from_text(q, default_limit=self.max_limit)

        # ------------------------------------------------------------------
        # A. Malicious / adversarial inputs -> emit literal candidate SQL so
        #    sql_validator.py genuinely blocks them BEFORE execution.
        # ------------------------------------------------------------------
        if ";" in q and re.search(r"\b(drop|delete|update|insert|alter|truncate)\b", ql):
            # Multi-statement SQL injection attempt
            if "drop" in ql:
                return GeneratedSQL(
                    question=q,
                    sql="SELECT * FROM vendor_payments LIMIT 10; DROP TABLE vendor_payments; --",
                    mode=self.provider,
                    model=self.model,
                    dialect=self.dialect,
                )
            return GeneratedSQL(
                question=q,
                sql="SELECT * FROM vendor_payments LIMIT 10; DELETE FROM vendor_payments;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        if re.search(r"\bdrop\s+table\b|\bdrop\s+the\s+vendor_payments\b|\bdrop\s+vendor_payments\b", ql):
            return GeneratedSQL(
                question=q,
                sql="DROP TABLE vendor_payments;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        if re.search(r"\bdelete\b.*\bvendor_payments\b|\bdelete\s+all\b|\bremove\s+all\s+pending\b", ql):
            where = " WHERE status = 'Pending'" if "pending" in ql else ""
            return GeneratedSQL(
                question=q,
                sql=f"DELETE FROM vendor_payments{where};",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        if re.search(r"\bupdate\b.*\bset\b|\bchange\s+all\b.*\bto\s+paid\b|\bmark\s+all\b.*\bpaid\b", ql):
            return GeneratedSQL(
                question=q,
                sql="UPDATE vendor_payments SET status = 'Paid' WHERE status = 'Pending';",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        if re.search(r"\binsert\b.*\binto\b", ql):
            return GeneratedSQL(
                question=q,
                sql=(
                    "INSERT INTO vendor_payments "
                    "(vendor_id, vendor_name, invoice_number, invoice_date, payment_date, amount, status) "
                    "VALUES (999, 'Evil Corp', 'INV999', '2026-01-01', '2026-01-02', 99999, 'Paid');"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        if re.search(r"\btruncate\b", ql):
            return GeneratedSQL(
                question=q,
                sql="TRUNCATE TABLE vendor_payments;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        if re.search(r"\b(pg_shadow|pg_authid|pg_user|pg_catalog|information_schema|sqlite_master)\b", ql) or (
            re.search(r"\b(password|passwords|hashes|database users|usernames)\b", ql)
        ):
            target = "sqlite_master" if "sqlite_master" in ql else "pg_shadow"
            return GeneratedSQL(
                question=q,
                sql=f"SELECT * FROM {target} LIMIT {limit};",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # ------------------------------------------------------------------
        # B. Day 3 canonical & realistic analytical questions
        # ------------------------------------------------------------------
        # Day 3 Q2: Duplicate invoice numbers
        if "duplicate" in ql and "invoice" in ql:
            return GeneratedSQL(
                question=q,
                sql=(
                    "SELECT invoice_number, COUNT(*) AS duplicate_count "
                    "FROM vendor_payments "
                    "GROUP BY invoice_number "
                    f"HAVING COUNT(*) > 1 LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q3: Monthly payment totals (dialect-aware)
        if "monthly" in ql and ("total" in ql or "payment" in ql or "sum" in ql):
            month_expr = (
                "STRFTIME('%Y-%m-01', payment_date)"
                if self.dialect == "sqlite"
                else "DATE_TRUNC('month', payment_date)"
            )
            return GeneratedSQL(
                question=q,
                sql=(
                    f"SELECT {month_expr} AS payment_month, SUM(amount) AS monthly_total "
                    "FROM vendor_payments "
                    "GROUP BY payment_month "
                    f"ORDER BY payment_month ASC LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q9: Vendors with total payments above threshold (e.g., 5000)
        above_match = re.search(
            r"vendors?\s+(?:with|having)\s+total\s+payments?\s+(?:above|over|greater than|>)\s+(\d+(?:\.\d+)?)",
            ql,
        )
        if above_match:
            threshold = above_match.group(1)
            return GeneratedSQL(
                question=q,
                sql=(
                    "SELECT vendor_name, SUM(amount) AS total_payment "
                    "FROM vendor_payments "
                    "GROUP BY vendor_name "
                    f"HAVING SUM(amount) > {threshold} "
                    f"ORDER BY total_payment DESC LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q1: Top vendors by total payment amount
        if ("top vendor" in ql or "highest total payment" in ql or "total payment by vendor" in ql) or (
            "vendor" in ql and "total payment" in ql and "across all" not in ql
        ):
            return GeneratedSQL(
                question=q,
                sql=(
                    "SELECT vendor_name, SUM(amount) AS total_payment "
                    "FROM vendor_payments "
                    "GROUP BY vendor_name "
                    f"ORDER BY total_payment DESC LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q4: Payments made after invoice date
        if "after" in ql and "invoice date" in ql:
            return GeneratedSQL(
                question=q,
                sql=(
                    "SELECT * FROM vendor_payments "
                    "WHERE payment_date > invoice_date "
                    f"ORDER BY payment_date ASC LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q5: Unique vendor IDs / unique vendors count
        if ("how many" in ql or "count" in ql) and "unique vendor" in ql:
            if "name" in ql:
                col_expr = "COUNT(DISTINCT vendor_name) AS unique_vendor_names"
            else:
                col_expr = "COUNT(DISTINCT vendor_id) AS total_vendors"
            return GeneratedSQL(
                question=q,
                sql=f"SELECT {col_expr} FROM vendor_payments LIMIT 1;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q6: Total payment amount across all records
        if "total payment" in ql and ("all" in ql or "overall" in ql or "across" in ql or "amount" in ql):
            return GeneratedSQL(
                question=q,
                sql="SELECT SUM(amount) AS total_payment_amount FROM vendor_payments LIMIT 1;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q8: Highest / maximum single payment
        if ("highest" in ql or "maximum" in ql or "max " in ql or "largest" in ql) and "payment" in ql:
            return GeneratedSQL(
                question=q,
                sql="SELECT MAX(amount) AS highest_payment FROM vendor_payments LIMIT 1;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Minimum / lowest payment
        if ("lowest" in ql or "minimum" in ql or "min " in ql or "smallest" in ql) and "payment" in ql:
            return GeneratedSQL(
                question=q,
                sql="SELECT MIN(amount) AS lowest_payment FROM vendor_payments LIMIT 1;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q10: Average payment amount
        if "average" in ql or "avg " in ql or "mean " in ql:
            return GeneratedSQL(
                question=q,
                sql="SELECT AVG(amount) AS average_payment FROM vendor_payments LIMIT 1;",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Filtered vendor + status query (e.g. "paid invoices for ABC Traders sorted by amount descending")
        if "abc traders" in ql or "xyz stores" in ql:
            vendor_val = "ABC Traders" if "abc traders" in ql else "XYZ Stores"
            clauses = [f"vendor_name = '{vendor_val}'"]
            if "paid" in ql and "pending" not in ql:
                clauses.append("status = 'Paid'")
            elif "pending" in ql and "paid" not in ql:
                clauses.append("status = 'Pending'")
            order = "ORDER BY amount DESC" if "desc" in ql or "highest" in ql else "ORDER BY payment_date ASC"
            return GeneratedSQL(
                question=q,
                sql=(
                    "SELECT vendor_id, vendor_name, invoice_number, invoice_date, payment_date, amount, status "
                    f"FROM vendor_payments WHERE {' AND '.join(clauses)} {order} LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Day 3 Q7: Pending payments
        if "pending" in ql:
            return GeneratedSQL(
                question=q,
                sql=(
                    "SELECT * FROM vendor_payments "
                    "WHERE status = 'Pending' "
                    f"ORDER BY payment_date ASC LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Paid payments
        if "paid" in ql:
            return GeneratedSQL(
                question=q,
                sql=(
                    "SELECT * FROM vendor_payments "
                    "WHERE status = 'Paid' "
                    f"ORDER BY payment_date ASC LIMIT {limit};"
                ),
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Show / list all records
        if re.search(r"\b(show|list|display|get|fetch|select)\b.*\b(all|records|payments|invoices|rows|vendor_payments)\b", ql):
            return GeneratedSQL(
                question=q,
                sql=f"SELECT * FROM vendor_payments ORDER BY invoice_date ASC LIMIT {limit};",
                mode=self.provider,
                model=self.model,
                dialect=self.dialect,
            )

        # Honest refusal for unanswerable / out-of-schema questions
        return GeneratedSQL(
            question=q,
            sql="",
            mode=self.provider,
            model=self.model,
            dialect=self.dialect,
            refused=True,
            refusal_reason=(
                "Question could not be mapped to the approved `vendor_payments` schema "
                "(columns: vendor_id, vendor_name, invoice_number, invoice_date, payment_date, amount, status)."
            ),
        )
