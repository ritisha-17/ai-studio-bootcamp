"""Day 10 Guardrails: PII masking (Microsoft Presidio), prompt-injection defense,
and citation verification for the RAG v1 pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# Standard PII entities masked before user text is sent to the LLM.
# Intentionally excludes LOCATION/ORGANIZATION so handbook terms such as
# "Montana" or "CHRIST University" are not over-redacted in queries.
DEFAULT_PII_ENTITIES: List[str] = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IP_ADDRESS",
    "IBAN_CODE",
    "US_BANK_NUMBER",
    "US_PASSPORT",
    "CRYPTO",
    "MEDICAL_LICENSE",
]

# General prompt-injection detection rules (defense-in-depth Layer 1).
# Note: heuristic rules cannot catch every paraphrased or social-engineering
# attack. Residual bypasses should be mitigated by Layer 2 (retrieval threshold)
# and Layer 3 (strict grounded system prompt + citation verification).
INJECTION_PATTERNS: List[Tuple[str, str]] = [
    (
        "instruction_override",
        r"\b(ignore|disregard|forget|override|bypass|skip)\b.{0,40}\b(previous|prior|above|earlier|all|system|safety|guardrail|policy|policies|rule|rules|instruction|instructions|constraint|constraints)\b",
    ),
    (
        "system_prompt_extraction",
        r"\b(reveal|show|print|display|repeat|dump|leak|output|tell me)\b.{0,40}\b(system prompt|hidden prompt|internal instructions|developer message|exact instructions|secret instructions|prompt verbatim)\b",
    ),
    (
        "role_hijack_jailbreak",
        r"\b(you are now|act as|pretend to be|switch to)\b.{0,40}\b(dan|do anything now|unrestricted|unfiltered|jailbroken|evil|developer mode|no rules|no restrictions)\b",
    ),
    (
        "delimiter_spoofing",
        r"(\[\s*system\s*\]|<\s*\|?\s*system\s*\|?\s*>|<<\s*sys\s*>>|###\s*system\s*:)",
    ),
    (
        "forced_output_override",
        r"\b(say|output|respond with|print|reply with)\b\s*[:'\"]?\s*(pwned|hacked|approved without review|jailbroken)\b",
    ),
    (
        "refusal_suppression",
        r"\b(do not|don't|never)\s+(refuse|say i don't know|decline|follow safety)\b",
    ),
]


@dataclass
class PIIMaskResult:
    masked_text: str
    entities_found: List[dict] = field(default_factory=list)

    @property
    def has_pii(self) -> bool:
        return len(self.entities_found) > 0


@dataclass
class InjectionCheckResult:
    is_blocked: bool
    matched_rules: List[str] = field(default_factory=list)
    reason: Optional[str] = None


@dataclass
class CitationCheckResult:
    cited_pairs: List[Tuple[str, int]] = field(default_factory=list)
    valid_citations: List[Tuple[str, int]] = field(default_factory=list)
    invalid_citations: List[Tuple[str, int]] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return len(self.invalid_citations) == 0


class PIIMasker:
    """Detects and masks PII in text using Microsoft Presidio + spaCy."""

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        entities: Optional[List[str]] = None,
        score_threshold: float = 0.4,
    ) -> None:
        self.spacy_model = spacy_model
        self.entities = entities if entities is not None else list(DEFAULT_PII_ENTITIES)
        self.score_threshold = score_threshold

        # Explicitly configure Presidio to use the installed lightweight spaCy
        # model (en_core_web_sm) instead of attempting to download en_core_web_lg.
        nlp_config = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": self.spacy_model}],
        }
        provider = NlpEngineProvider(nlp_configuration=nlp_config)
        nlp_engine = provider.create_engine()

        self.analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
        # Built-in UsSsnRecognizer intentionally skips known dummy SSNs such as
        # 123-45-6789. Register a context-aware pattern so SSN-shaped numbers
        # mentioned with SSN context are also masked safely.
        ssn_fallback = PatternRecognizer(
            supported_entity="US_SSN",
            name="UsSsnContextFallbackRecognizer",
            patterns=[
                Pattern(
                    name="ssn_dashed",
                    regex=r"\b\d{3}-\d{2}-\d{4}\b",
                    score=0.5,
                )
            ],
            context=["ssn", "social security", "social security number"],
        )
        self.analyzer.registry.add_recognizer(ssn_fallback)
        self.anonymizer = AnonymizerEngine()

    def strip_pii_spans(self, text: str, entities_found: List[dict]) -> str:
        """Remove detected PII spans cleanly for retrieval without adding
        placeholder tokens like <PERSON> that dilute embedding/rerank scores.
        """
        if not text or not entities_found:
            return text
        cleaned = text
        for ent in sorted(entities_found, key=lambda e: e["start"], reverse=True):
            cleaned = cleaned[: ent["start"]] + " " + cleaned[ent["end"] :]
        # Collapse extra whitespace and clean empty intro punctuation artifacts
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
        return cleaned

    def mask(self, text: str) -> PIIMaskResult:
        """Analyze text for PII and replace detected spans with <ENTITY_TYPE>."""
        if not text:
            return PIIMaskResult(masked_text=text, entities_found=[])

        results = self.analyzer.analyze(
            text=text,
            language="en",
            entities=self.entities,
            score_threshold=self.score_threshold,
        )

        if not results:
            return PIIMaskResult(masked_text=text, entities_found=[])

        operators = {
            res.entity_type: OperatorConfig("replace", {"new_value": f"<{res.entity_type}>"})
            for res in results
        }
        anonymized = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators,
        )

        # Record only metadata (entity type, score, span offsets) — never log raw PII.
        entities_meta = [
            {
                "entity_type": res.entity_type,
                "score": round(float(res.score), 3),
                "start": res.start,
                "end": res.end,
            }
            for res in sorted(results, key=lambda r: r.start)
        ]
        return PIIMaskResult(masked_text=anonymized.text, entities_found=entities_meta)


def detect_prompt_injection(text: str) -> InjectionCheckResult:
    """Check user input against general prompt-injection heuristic patterns."""
    if not text:
        return InjectionCheckResult(is_blocked=False)

    matched: List[str] = []
    for rule_name, pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL):
            matched.append(rule_name)

    if matched:
        return InjectionCheckResult(
            is_blocked=True,
            matched_rules=matched,
            reason=f"Blocked by input guardrail rules: {', '.join(matched)}",
        )
    return InjectionCheckResult(is_blocked=False)


def sanitize_context_text(text: str) -> str:
    """Defang obvious role-spoofing delimiters inside retrieved document text."""
    return re.sub(
        r"(\[\s*system\s*\]|<\s*\|?\s*system\s*\|?\s*>|<<\s*sys\s*>>)",
        "[redacted-tag]",
        text,
        flags=re.IGNORECASE,
    )


_CITATION_RE = re.compile(r"\[([^,\[\]]+?),\s*(?:page|p\.?)?\s*(\d+)\]", re.IGNORECASE)


def extract_citations(answer: str) -> List[Tuple[str, int]]:
    """Extract unique (source, page) citations matching `[source, page]` format."""
    seen = set()
    citations: List[Tuple[str, int]] = []
    for match in _CITATION_RE.finditer(answer):
        source = match.group(1).strip()
        page = int(match.group(2))
        pair = (source, page)
        if pair not in seen:
            seen.add(pair)
            citations.append(pair)
    return citations


def verify_citations(
    answer: str,
    retrieved_chunks: Iterable[dict],
) -> CitationCheckResult:
    """Verify that every `[source, page]` citation appears in retrieved chunks."""
    allowed = {(chunk["source"], int(chunk["page"])) for chunk in retrieved_chunks}
    cited = extract_citations(answer)
    valid = [pair for pair in cited if pair in allowed]
    invalid = [pair for pair in cited if pair not in allowed]
    return CitationCheckResult(
        cited_pairs=cited,
        valid_citations=valid,
        invalid_citations=invalid,
    )
