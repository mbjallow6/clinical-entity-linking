import re

import pytest

from clinlink import Document, Span
from clinlink.ner.bio import tag_names
from clinlink.ner.windows import (
    IGNORE_INDEX,
    decode_documents,
    make_windows,
    merge_predictions,
    tokenize,
)

TAGS = {tag: i for i, tag in enumerate(tag_names({"Disease"}))}


class WordTokenizer:
    cls_token_id = 101
    sep_token_id = 102

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(1000, 1000 + len(spans))), "offset_mapping": spans}


TEXT = "w0 w1 w2 fever w4 w5 w6 w7 w8 w9"
DOC = tokenize(Document("d", TEXT, (Span(9, 14, "Disease", (), "fever"),)), WordTokenizer())


def test_short_document_gives_one_window_with_special_tokens():
    (window,) = make_windows([DOC], WordTokenizer(), TAGS, max_length=12, stride=2)
    assert window.input_ids[0] == 101 and window.input_ids[-1] == 102
    assert window.labels[0] == window.labels[-1] == IGNORE_INDEX
    assert window.labels[4] == TAGS["B-Disease"]


def test_long_document_windows_overlap_and_cover_all_tokens():
    windows = make_windows([DOC], WordTokenizer(), TAGS, max_length=6, stride=1)
    assert [(w.start, w.length) for w in windows] == [(0, 4), (3, 4), (6, 4)]


def test_merge_uses_most_central_window():
    windows = make_windows([DOC], WordTokenizer(), TAGS, max_length=6, stride=2)
    assert [w.start for w in windows] == [0, 2, 4, 6]
    predictions = [[0, *[value] * 4, 0] for value in (1, 2, 1, 2)]
    assert merge_predictions(10, windows, predictions) == [1, 1, 1, 2, 2, 1, 1, 2, 2, 2]


def test_invalid_stride_is_refused():
    with pytest.raises(ValueError, match="stride"):
        make_windows([DOC], WordTokenizer(), TAGS, max_length=6, stride=4)


def test_gold_labels_decode_back_to_gold_spans():
    windows = make_windows([DOC], WordTokenizer(), TAGS, max_length=6, stride=2)
    id_to_tag = {i: tag for tag, i in TAGS.items()}
    gold_as_predictions = [
        [0 if label == IGNORE_INDEX else label for label in w.labels] for w in windows
    ]
    (decoded,) = decode_documents([DOC], windows, gold_as_predictions, id_to_tag)
    assert [(s.start, s.end, s.label) for s in decoded.spans] == [(9, 14, "Disease")]
