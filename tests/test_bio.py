import re

from clinlink import Span
from clinlink.ner.bio import decode, encode, tag_names

TEXT = "Cisplatin induced acute kidney injury."


def offsets(text: str) -> list[tuple[int, int]]:
    """Stand-in tokenizer: words and punctuation, plus [CLS]/[SEP]-style empty offsets."""
    return [(0, 0)] + [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)] + [(0, 0)]


SPANS = [Span(0, 9, "Chemical"), Span(18, 37, "Disease")]


def test_tag_names():
    assert tag_names({"Disease", "Chemical"}) == [
        "O",
        "B-Chemical",
        "I-Chemical",
        "B-Disease",
        "I-Disease",
    ]


def test_encode_tags_tokens_and_skips_special_tokens():
    tags, dropped = encode(SPANS, offsets(TEXT))
    assert tags == [None, "B-Chemical", "O", "B-Disease", "I-Disease", "I-Disease", "O", None]
    assert dropped == 0


def test_round_trip_recovers_spans():
    tags, _ = encode(SPANS, offsets(TEXT))
    assert [(s.start, s.end, s.label) for s in decode(tags, offsets(TEXT), TEXT)] == [
        (0, 9, "Chemical"),
        (18, 37, "Disease"),
    ]


def test_adjacent_spans_stay_separate():
    text = "aspirin ibuprofen"
    spans = [Span(0, 7, "Chemical"), Span(8, 17, "Chemical")]
    tags, _ = encode(spans, offsets(text))
    assert tags[1:3] == ["B-Chemical", "B-Chemical"]
    assert len(decode(tags, offsets(text), text)) == 2


def test_overlapping_spans_keep_the_longer_one():
    text = "breast cancer"
    tags, dropped = encode([Span(7, 13, "Disease"), Span(0, 13, "Disease")], offsets(text))
    assert dropped == 1
    assert tags[1:3] == ["B-Disease", "I-Disease"]


def test_span_inside_a_token_widens_to_token_boundaries():
    text = "antihypertensive drugs"
    tags, _ = encode([Span(4, 16, "Disease")], offsets(text))
    assert [s.text for s in decode(tags, offsets(text), text)] == ["antihypertensive"]


def test_decode_starts_span_on_stray_inside_tag():
    text = "acute kidney injury"
    tags = [None, "O", "I-Disease", "I-Disease", None]
    assert [s.text for s in decode(tags, offsets(text), text)] == ["kidney injury"]
