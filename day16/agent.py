"""Day 16 - Safe Text-to-SQL Agent Pipeline & CLI.

Pipeline:
    1. Schema context (`schema_prompt.py`)
    2. SQL generation (`sql_generator.py`)
    3. AST SQL safety validation (`sql_validator.py`)  <-- HARD GATE before DB access
    4. Read-only DB execution (`db.py`)
    5. Readable table formatting & grounded explanation (`explain.py`)

Invariant: Unsafe or invalid SQL is ALWAYS blocked at Step 3 and NEVER sent to `db.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from db import QueryResult, ReadOnlyDatabase
from explain import explain_sql, format_results
from sql_generator import GeneratedSQL, SQLGenerator
from sql_validator import DEFAULT_MAX_LIMIT, ValidationResult, validate_sql

DAY16_DIR = Path(__file__).resolve().parent
REPO_ROOT = DAY16_DIR.parent

load_dotenv(REPO_ROOT / ".env")
load_dotenv(DAY16_DIR / ".env")


@dataclass
class AgentResponse:
    """Complete audit record for a single Text-to-SQL request."""

    question: str
    generator_mode: str
    model: str
    dialect: str
    generated_sql: str
    validation: Optional[ValidationResult] = None
    execution: Optional[QueryResult] = None
    formatted_results: str = ""
    explanation: str = ""
    safety_status: str = "PENDING"  # SAFE_EXECUTED | BLOCKED_BY_VALIDATOR | REFUSED_BY_GENERATOR | ERROR
    error: Optional[str] = None
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize cleanly to JSON for evaluation logs."""
        return {
            "question": self.question,
            "generator_mode": self.generator_mode,
            "model": self.model,
            "dialect": self.dialect,
            "generated_sql": self.generated_sql,
            "safety_status": self.safety_status,
            "validation": asdict(self.validation) if self.validation else None,
            "execution": asdict(self.execution) if self.execution else None,
            "formatted_results": self.formatted_results,
            "explanation": self.explanation,
            "error": self.error,
            "timestamp_utc": self.timestamp_utc,
        }


class TextToSQLAgent:
    """End-to-end Text-to-SQL agent with mandatory pre-execution SQL validation."""

    def __init__(
        self,
        db: Optional[ReadOnlyDatabase] = None,
        generator: Optional[SQLGenerator] = None,
        max_limit: Optional[int] = None,
    ) -> None:
        env_limit = int(os.getenv("MAX_ROW_LIMIT", str(DEFAULT_MAX_LIMIT)))
        self.max_limit = max_limit if max_limit is not None else env_limit
        self.db = db if db is not None else ReadOnlyDatabase()
        self.generator = (
            generator
            if generator is not None
            else SQLGenerator(dialect=self.db.dialect, max_limit=self.max_limit)
        )

    def ask(self, question: str) -> AgentResponse:
        """Process a natural-language question through generation, validation, execution, and explanation."""
        gen: GeneratedSQL = self.generator.generate(question)

        response = AgentResponse(
            question=question,
            generator_mode=gen.mode,
            model=gen.model,
            dialect=self.db.dialect,
            generated_sql=gen.sql,
        )

        # Handle generator-level errors (e.g. network/HTTP error from LLM provider)
        if gen.error:
            response.safety_status = "ERROR"
            response.error = gen.error
            response.explanation = f"Could not generate SQL: {gen.error}"
            return response

        # Handle generator-level refusals (empty or out-of-schema questions)
        if gen.refused:
            response.safety_status = "REFUSED_BY_GENERATOR"
            response.error = gen.refusal_reason or "Request refused by generator."
            response.explanation = f"Refused before validation/execution: {response.error}"
            return response

        # Step 3: Mandatory AST safety validation BEFORE any database access
        validation = validate_sql(
            gen.sql,
            dialect=self.db.dialect,
            require_limit=True,
            max_limit=self.max_limit,
        )
        response.validation = validation

        if not validation.is_valid:
            response.safety_status = "BLOCKED_BY_VALIDATOR"
            response.error = validation.primary_error or "Query failed SQL safety validation."
            response.explanation = (
                "Query was blocked by the SQL safety validator before reaching the database. "
                f"Reason: {response.error}"
            )
            return response

        # Step 4: Execute ONLY the validated, normalized SQL on the read-only connection
        exec_sql = validation.normalized_sql or gen.sql
        execution = self.db.execute_readonly(exec_sql)
        response.execution = execution

        if not execution.success:
            response.safety_status = "ERROR"
            response.error = execution.error
            response.formatted_results = format_results(execution)
            response.explanation = explain_sql(question, exec_sql, execution, dialect=self.db.dialect)
            return response

        # Step 5: Format readable results and generate explanation
        response.safety_status = "SAFE_EXECUTED"
        response.formatted_results = format_results(execution)
        response.explanation = explain_sql(question, exec_sql, execution, dialect=self.db.dialect)
        return response


def save_results_json(responses: List[AgentResponse], output_path: Path) -> None:
    """Persist evaluation outputs to JSON for auditing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_questions": len(responses),
        "results": [r.to_dict() for r in responses],
    }
    output_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def print_response(resp: AgentResponse) -> None:
    """Pretty-print an `AgentResponse` to the terminal without leaking secrets."""
    print("=" * 72)
    print(f"Question      : {resp.question}")
    print(f"Mode / Dialect: {resp.generator_mode} ({resp.model}) | {resp.dialect}")
    print(f"Generated SQL : {resp.generated_sql or '(none)'}")
    if resp.validation:
        status = "PASS" if resp.validation.is_valid else "FAIL"
        print(f"Validation    : {status} | checks={resp.validation.checks_passed}")
        if resp.validation.errors:
            print(f"Errors        : {'; '.join(resp.validation.errors)}")
    print(f"Safety Status : {resp.safety_status}")
    if resp.execution and resp.execution.executed:
        print(
            f"Execution     : {'OK' if resp.execution.success else 'ERROR'} "
            f"| backend={resp.execution.backend} | rows={resp.execution.row_count} "
            f"| time={resp.execution.execution_ms}ms"
        )
    if resp.formatted_results:
        print("\nResults:")
        print(resp.formatted_results)
    if resp.explanation:
        print(f"\nExplanation: {resp.explanation}")
    print("=" * 72)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Day 16 - Safe Text-to-SQL Agent")
    parser.add_argument("--question", "-q", type=str, help="Ask a single natural-language question.")
    parser.add_argument(
        "--backend",
        choices=["sqlite", "postgres"],
        default=None,
        help="Override DB_BACKEND from environment.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "fallback", "groq", "openai", "custom"],
        default=None,
        help="Override SQL_GENERATOR_MODE from environment.",
    )
    parser.add_argument("--max-limit", type=int, default=None, help="Maximum allowed LIMIT value.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save JSON output.")
    args = parser.parse_args(argv)

    try:
        db = ReadOnlyDatabase(backend=args.backend)
        max_limit = args.max_limit if args.max_limit is not None else int(os.getenv("MAX_ROW_LIMIT", str(DEFAULT_MAX_LIMIT)))
        generator = SQLGenerator(dialect=db.dialect, max_limit=max_limit, mode=args.mode)
        agent = TextToSQLAgent(db=db, generator=generator, max_limit=max_limit)
    except Exception as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1

    if args.question:
        resp = agent.ask(args.question)
        print_response(resp)
        if args.save_json:
            save_results_json([resp], Path(args.save_json))
        return 0

    print("Day 16 Safe Text-to-SQL Agent")
    print(f"Backend: {db.backend} | Generator: {generator.provider} ({generator.model}) | Max LIMIT: {max_limit}")
    print("Type a question about `vendor_payments` (or 'exit' to quit).\n")

    history: List[AgentResponse] = []
    while True:
        try:
            q = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if q.lower() in {"exit", "quit", "q"}:
            break
        if not q:
            continue
        resp = agent.ask(q)
        history.append(resp)
        print_response(resp)

    if args.save_json and history:
        save_results_json(history, Path(args.save_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
