"""Evaluation metrics for span detection and entity linking."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, replace

from clinlink.schema import Document, Span


@dataclass(frozen=True, slots=True)
class PRF:
    """Counts of true positives, false positives and false negatives."""

    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def __str__(self) -> str:
        return (
            f"P={self.precision:.4f} R={self.recall:.4f} F1={self.f1:.4f} "
            f"(tp={self.tp} fp={self.fp} fn={self.fn})"
        )


def ner_prf(gold: Iterable[Document], pred: Iterable[Document]) -> PRF:
    """Strict span detection: offsets and label must match exactly."""
    return _prf(gold, pred, key=lambda s: (s.start, s.end, s.label))


def linking_prf(gold: Iterable[Document], pred: Iterable[Document]) -> PRF:
    """End-to-end linking: offsets, label and concept set must match.

    Spans without concepts (unlinkable mentions) are ignored on both sides.
    """
    return _prf(
        gold,
        pred,
        key=lambda s: (s.start, s.end, s.label, frozenset(s.concept_ids)),
        keep=lambda s: bool(s.concept_ids),
    )


def char_iou(gold: Iterable[Document], pred: Iterable[Document]) -> float:
    """Macro-averaged character IoU per concept, as in the SNOMED CT challenge.

    For each concept seen in gold or predictions, IoU is computed over the set of
    (document, character) positions labelled with it; the score is the mean over concepts.
    """
    pairs = _paired(gold, pred)
    gold_chars = _chars_by_concept(g for g, _ in pairs)
    pred_chars = _chars_by_concept(p for _, p in pairs)
    concepts = gold_chars.keys() | pred_chars.keys()
    if not concepts:
        return 0.0
    ious = [
        len(gold_chars[c] & pred_chars[c]) / len(gold_chars[c] | pred_chars[c]) for c in concepts
    ]
    return sum(ious) / len(ious)


def restrict_to_label(docs: Iterable[Document], label: str | None) -> list[Document]:
    """Keep only spans with ``label``; ``None`` keeps all spans."""
    if label is None:
        return list(docs)
    return [replace(d, spans=tuple(s for s in d.spans if s.label == label)) for d in docs]


def _prf(
    gold: Iterable[Document],
    pred: Iterable[Document],
    key: Callable[[Span], Hashable],
    keep: Callable[[Span], bool] = lambda s: True,
) -> PRF:
    tp = fp = fn = 0
    for g, p in _paired(gold, pred):
        gold_keys = {key(s) for s in g.spans if keep(s)}
        pred_keys = {key(s) for s in p.spans if keep(s)}
        tp += len(gold_keys & pred_keys)
        fp += len(pred_keys - gold_keys)
        fn += len(gold_keys - pred_keys)
    return PRF(tp, fp, fn)


def _paired(gold: Iterable[Document], pred: Iterable[Document]) -> list[tuple[Document, Document]]:
    # Refuse to score unless predictions cover exactly the gold documents with identical text.
    gold_by_id, pred_by_id = _by_id(gold), _by_id(pred)
    if gold_by_id.keys() != pred_by_id.keys():
        missing = sorted(gold_by_id.keys() - pred_by_id.keys())[:5]
        extra = sorted(pred_by_id.keys() - gold_by_id.keys())[:5]
        raise ValueError(f"Document mismatch: missing={missing} unexpected={extra}")
    for doc_id, g in gold_by_id.items():
        if pred_by_id[doc_id].text != g.text:
            raise ValueError(f"{doc_id}: prediction text differs from gold text")
    return [(g, pred_by_id[doc_id]) for doc_id, g in gold_by_id.items()]


def _by_id(docs: Iterable[Document]) -> dict[str, Document]:
    by_id: dict[str, Document] = {}
    for doc in docs:
        if doc.doc_id in by_id:
            raise ValueError(f"Duplicate document id: {doc.doc_id}")
        by_id[doc.doc_id] = doc
    return by_id


def _chars_by_concept(docs: Iterable[Document]) -> defaultdict[str, set[tuple[str, int]]]:
    chars: defaultdict[str, set[tuple[str, int]]] = defaultdict(set)
    for doc in docs:
        for span in doc.spans:
            for concept in span.concept_ids:
                chars[concept].update((doc.doc_id, i) for i in range(span.start, span.end))
    return chars
