"""The quote guardrail: every quote must match its cited filing chunk word for word."""

from src.agent import guardrails
from src.agent.guardrails import UNVERIFIED_TAG, compact, flag_unverified, is_grounded, normalize

CID = "PFE|0000078003-26-000127|mdna|0039"
SOURCE = (
    "As of the date of the filing of this Form 10-Q, we had access to a $7.0 billion "
    "committed revolving credit facility. Interest expense decreased 9.9%."
)


def test_normalize_unifies_dashes_quotes_spaces_and_case():
    assert normalize("Form 10‑Q “Rated” **High**") == 'form 10-q "rated" high'


def test_is_grounded_exact_and_with_ellipsis():
    source = compact(normalize(SOURCE))
    assert is_grounded("we had access to a $7.0 billion committed revolving credit facility", source)
    assert is_grounded("As of the date of the filing … committed revolving credit facility", source)
    assert is_grounded("Interest expense decreased 9.9 %", source)  # spacing differs only


def test_is_grounded_rejects_changed_words_and_empty_quotes():
    source = compact(normalize(SOURCE))
    assert not is_grounded("we had access to a $9.0 billion committed revolving credit facility", source)
    assert not is_grounded("short … bits … only", source)  # nothing long enough to check


def test_flag_unverified_tags_bad_quotes_and_keeps_closing_line_last(monkeypatch):
    monkeypatch.setattr(guardrails, "chunk_texts", lambda ids: {CID: SOURCE})
    note = (
        f'- "we had access to a $7.0 billion committed revolving credit facility" [{CID}]\n'
        f'- "Interest expense decreased sharply this year" [**{CID}**]\n\n'
        "Analyst review required before any action."
    )
    flagged, checks = flag_unverified(note)
    assert [c.grounded for c in checks] == [True, False]
    assert flagged.count("]" + UNVERIFIED_TAG) == 1
    assert "Quote check: 1 of 2" in flagged
    assert flagged.rstrip().endswith("Analyst review required before any action.")


def test_flag_unverified_leaves_clean_notes_unchanged(monkeypatch):
    monkeypatch.setattr(guardrails, "chunk_texts", lambda ids: {CID: SOURCE})
    note = f'"we had access to a $7.0 billion committed revolving credit facility" [{CID}]'
    assert flag_unverified(note)[0] == note
