"""Step 9c: verify the agent's filing quotes before the note reaches an analyst.

Each quote is checked word for word against the chunk it cites (from the silver
filing_chunks table). Quotes that do not match are marked "[unverified quote]" in the
note, and a caveat line says how many failed. The evaluator reuses the same check.

Quick check from the project root:
    python -m src.agent.guardrails
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.config import Layer, get_settings
from src.db import run_sql_dicts

UNVERIFIED_TAG = " [unverified quote]"

# chunk_id looks like PFE|0000078003-26-000127|mdna|0039
CHUNK_ID = re.compile(r"[A-Z]{1,5}\|\d{10}-\d{2}-\d{6}\|[a-z_]+\|\d{4}")
# a quote followed closely by its [citation], allowing ** bold and a dash between
QUOTE_CITE = re.compile(
    r"[\"“]([^\"”]{15,}?)[\"”][\s\W]{0,8}?\[\**(" + CHUNK_ID.pattern + r")\**\]"
)
MIN_FRAGMENT_CHARS = 10


@dataclass(frozen=True)
class QuoteCheck:
    quote: str
    chunk_id: str
    grounded: bool


def normalize(text: str) -> str:
    """Make model text and filing text comparable: dashes, quotes, spaces, bold, case."""
    text = re.sub(r"[‐-―−]", "-", text)
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("**", "")
    text = re.sub(r"[\s  ]+", " ", text)
    return text.strip().lower()


def compact(text: str) -> str:
    """Drop all whitespace, so '9.9 %' and '9.9%' compare equal (words must still match)."""
    return re.sub(r"\s+", "", text)


def chunk_texts(chunk_ids: list[str]) -> dict[str, str]:
    """Full text of the cited chunks, straight from the silver table."""
    if not chunk_ids:
        return {}
    silver = get_settings().schema_name(Layer.SILVER)
    rows = run_sql_dicts(
        f"SELECT chunk_id, chunk_text FROM {silver}.filing_chunks "
        f"WHERE array_contains(from_json(:ids, 'array<string>'), chunk_id)",
        {"ids": json.dumps(sorted(set(chunk_ids)))},
    )
    return {r["chunk_id"]: r["chunk_text"] or "" for r in rows if r["chunk_id"]}


def is_grounded(quote: str, source: str) -> bool:
    """True if every fragment of the quote ("..." splits fragments) is in the source.

    source must already be passed through compact(normalize(...)).
    """
    fragments = [f.strip(" .,;:-") for f in re.split(r"…|\.\.\.", normalize(quote))]
    fragments = [compact(f) for f in fragments if len(f) >= MIN_FRAGMENT_CHARS]
    return bool(fragments) and all(f in source for f in fragments)


def check_quotes(answer: str) -> list[QuoteCheck]:
    """Check every quote-and-citation pair in the note."""
    pairs = QUOTE_CITE.findall(answer)
    if not pairs:
        return []
    texts = {k: compact(normalize(v)) for k, v in chunk_texts([c for _, c in pairs]).items()}
    return [QuoteCheck(q, c, is_grounded(q, texts.get(c, ""))) for q, c in pairs]


def flag_unverified(answer: str) -> tuple[str, list[QuoteCheck]]:
    """Mark quotes that fail the check, and add a caveat line if any did."""
    checks = check_quotes(answer)
    failed = {(c.quote, c.chunk_id) for c in checks if not c.grounded}
    if not failed:
        return answer, checks

    # insert tags from the end backwards so earlier positions stay valid
    flagged = answer
    for match in reversed(list(QUOTE_CITE.finditer(answer))):
        if (match.group(1), match.group(2)) in failed:
            flagged = flagged[: match.end()] + UNVERIFIED_TAG + flagged[match.end():]

    n = len([c for c in checks if not c.grounded])
    note = (
        f"Quote check: {n} of {len(checks)} quote(s) could not be verified word for "
        f"word against the cited filing text and are marked{UNVERIFIED_TAG}.\n\n"
    )
    # keep "Analyst review required..." as the last line if it is there
    closing = re.search(r"[*_]*analyst review required", flagged, re.IGNORECASE)
    if closing:
        flagged = flagged[: closing.start()] + note + flagged[closing.start():]
    else:
        flagged += "\n\n" + note.strip()
    return flagged, checks


if __name__ == "__main__":
    # A real PFE chunk with one exact quote and one altered quote.
    cid = "PFE|0000078003-26-000127|mdna|0039"
    source = chunk_texts([cid]).get(cid, "")
    print(f"Chunk found: {bool(source)}  ({len(source)} chars)")
    exact = source[200:320].strip()
    sample = (
        f'- "{exact}" [{cid}]\n'
        f'- "{exact.replace("the", "a", 1)} and more invented words" [{cid}]'
    )
    flagged, checks = flag_unverified(sample)
    for c in checks:
        print(f"  grounded={c.grounded}  {c.quote[:60]}...")
    print("\n" + flagged)
