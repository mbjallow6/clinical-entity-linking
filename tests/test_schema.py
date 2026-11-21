import pytest

from clinlink import Document, Span

TEXT = "Patient has melanoma."


def test_valid_document():
    span = Span(12, 20, "Disease", ("D008545",), "melanoma")
    doc = Document("d1", TEXT, (span,))
    assert doc.text[span.start : span.end] == "melanoma"


def test_offset_mismatch_is_rejected():
    with pytest.raises(ValueError, match="offset mismatch"):
        Document("d1", TEXT, (Span(0, 7, "Disease", (), "melanoma"),))


def test_span_beyond_text_is_rejected():
    with pytest.raises(ValueError, match="exceeds"):
        Document("d1", "short", (Span(0, 10, "Disease"),))


@pytest.mark.parametrize(("start", "end"), [(-1, 3), (5, 5), (6, 2)])
def test_invalid_offsets_are_rejected(start, end):
    with pytest.raises(ValueError):
        Span(start, end, "Disease")
