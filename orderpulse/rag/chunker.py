"""Clause-aware Markdown policy parser."""

import re
from dataclasses import dataclass, field
from pathlib import Path

CLAUSE_HEADING_RE = re.compile(r"^##\s+([A-Z]+(?:-[A-Z]+)?-\d+(?:\.\d+)?)\s+(.+)$")
MAX_CREDIT_RE = re.compile(r"max_credit_inr:\s*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class PolicyClause:
    """Structured policy clause extracted from Markdown SOPs."""

    clause_id: str
    section: str
    policy_source: str
    heading: str
    text: str
    max_credit_inr: float | None = None
    is_mock: bool = False
    metadata: dict[str, str] = field(default_factory=dict)


def _infer_section(clause_id: str) -> str:
    prefix = clause_id.split("-")[0].upper()
    mapping = {
        "CX": "refund",
        "GOLD": "gold",
        "FRAUD": "fraud",
        "COLD": "cold_food",
        "ITEM": "missing_item",
        "WRONG": "wrong_order",
        "ESC": "escalation",
    }
    return mapping.get(prefix, "general")


def parse_policy_markdown(path: Path) -> list[PolicyClause]:
    """Parse a single Markdown policy file into clause-level chunks."""
    content = path.read_text(encoding="utf-8")
    is_mock = "MOCK POLICY" in content.upper() or "mock_policies" in str(path)
    lines = content.splitlines()

    clauses: list[PolicyClause] = []
    current_id: str | None = None
    current_heading = ""
    current_lines: list[str] = []

    def _flush() -> None:
        if current_id is None:
            return
        body = "\n".join(current_lines).strip()
        credit_match = MAX_CREDIT_RE.search(body)
        max_credit = float(credit_match.group(1)) if credit_match else None
        section = _infer_section(current_id)
        clauses.append(
            PolicyClause(
                clause_id=current_id,
                section=section,
                policy_source=path.name,
                heading=current_heading,
                text=body,
                max_credit_inr=max_credit,
                is_mock=is_mock,
                metadata={"section": section, "policy_source": path.name, "is_mock": str(is_mock)},
            )
        )

    for line in lines:
        m = CLAUSE_HEADING_RE.match(line.strip())
        if m:
            _flush()
            current_id = m.group(1).strip()
            current_heading = m.group(2).strip()
            current_lines = []
        elif current_id is not None:
            current_lines.append(line)

    _flush()
    return clauses


def load_policy_corpus(policies_dir: Path) -> list[PolicyClause]:
    """Load all Markdown policy files from ``policies_dir``."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policy directory not found: '{policies_dir}'")
    md_files = sorted(policies_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown policy files found in '{policies_dir}'")

    all_clauses: list[PolicyClause] = []
    for md_file in md_files:
        all_clauses.extend(parse_policy_markdown(md_file))
    return all_clauses
