import pytest

from clinlink import Document, Span
from clinlink.evaluation import char_iou, linking_prf, ner_prf

TEXT = "x" * 30


def doc(*spans: Span, doc_id: str = "d1") -> list[Document]:
    return [Document(doc_id, TEXT, spans)]


def test_perfect_prediction_scores_one():
    gold = doc(Span(0, 5, "Disease", ("D1",)), Span(10, 15, "Chemical", ("C1",)))
    assert ner_prf(gold, gold).f1 == 1.0
    assert linking_prf(gold, gold).f1 == 1.0
    assert char_iou(gold, gold) == 1.0


def test_ner_counts_are_strict():
    gold = doc(Span(0, 5, "Disease"), Span(10, 15, "Chemical"))
    pred = doc(Span(0, 5, "Disease"), Span(10, 14, "Chemical"), Span(20, 25, "Disease"))
    result = ner_prf(gold, pred)
    assert (result.tp, result.fp, result.fn) == (1, 2, 1)
    assert result.precision == pytest.approx(1 / 3)
    assert result.recall == pytest.approx(1 / 2)
    assert result.f1 == pytest.approx(0.4)


def test_linking_needs_correct_concept_and_ignores_unlinked_spans():
    gold = doc(Span(0, 5, "Disease", ("D1",)), Span(10, 15, "Disease"))
    pred = doc(Span(0, 5, "Disease", ("D2",)))
    result = linking_prf(gold, pred)
    assert (result.tp, result.fp, result.fn) == (0, 1, 1)


def test_char_iou_is_macro_averaged_over_concepts():
    gold = doc(Span(0, 10, "Disease", ("D1",)), Span(20, 24, "Disease", ("D2",)))
    pred = doc(Span(5, 15, "Disease", ("D1",)), Span(25, 30, "Chemical", ("C9",)))
    # D1: 5 shared chars / 15 in union = 1/3; D2 missed = 0; C9 spurious = 0.
    assert char_iou(gold, pred) == pytest.approx((1 / 3 + 0 + 0) / 3)


def test_mismatched_documents_are_refused():
    with pytest.raises(ValueError, match="Document mismatch"):
        ner_prf(doc(doc_id="d1"), doc(doc_id="d2"))
    with pytest.raises(ValueError, match="text differs"):
        ner_prf(doc(), [Document("d1", "y" * 30)])
