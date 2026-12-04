"""Filing text: HTML cleanup, section extraction, and chunking."""

from src.ingest.edgar_text import SECTION_RULES, extract_section, html_to_text
from src.transform.silver_chunks import chunk_text


def test_html_to_text_keeps_block_lines_and_joins_inline_tags():
    html = (
        "<div>ITEM 1A.\nRISK <span>FACTORS</span></div>"
        "<p>Our  business&nbsp;faces risks.</p><script>x=1</script>"
    )
    assert html_to_text(html) == "ITEM 1A. RISK FACTORS\nOur business faces risks."


def test_extract_section_ignores_cross_references():
    body = "Demand for our products may fall. " * 40
    text = (
        "See Item 1A. Risk Factors in our annual report.\n"  # reference inside a sentence
        "Item 1A. Risk Factors\n"
        f"{body}\n"
        "Item 1B. Unresolved Staff Comments\n"
        "None."
    )
    start, end, min_len = SECTION_RULES["10-K"]["risk_factors"]
    section = extract_section(text, start, end, min_len)
    assert section is not None
    assert section.startswith("Item 1A. Risk Factors Demand")
    assert "Unresolved" not in section


def test_extract_section_returns_none_when_too_short():
    text = "Item 1A. Risk Factors\nNone.\nItem 1B. Unresolved Staff Comments\n"
    start, end, min_len = SECTION_RULES["10-K"]["risk_factors"]
    assert extract_section(text, start, end, min_len) is None


def test_chunk_text_respects_size_and_overlaps():
    sentences = [f"Sentence number {i} talks about credit risk." for i in range(200)]
    chunks = chunk_text(" ".join(sentences), target=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 600 for c in chunks)  # target plus the carried-over tail
    # each chunk starts with words from the end of the previous one
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.split(" ")[0] in prev[-100:]
