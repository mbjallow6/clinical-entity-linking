"""Split long documents into overlapping token windows and merge predictions back."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from clinlink.ner.bio import decode, encode
from clinlink.schema import Document

IGNORE_INDEX = -100


class Tokenizer(Protocol):
    cls_token_id: int
    sep_token_id: int

    def __call__(self, text: str, **kwargs) -> Mapping[str, list]: ...


@dataclass(frozen=True, slots=True)
class TokenizedDocument:
    """A document's content tokens (no special tokens) and their character offsets."""

    doc: Document
    input_ids: list[int]
    offsets: list[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class Window:
    """Model input for one slice ``[start, start + length)`` of a document's tokens."""

    doc_index: int
    start: int
    input_ids: list[int]
    labels: list[int]

    @property
    def length(self) -> int:
        return len(self.input_ids) - 2


def tokenize(doc: Document, tokenizer: Tokenizer) -> TokenizedDocument:
    encoded = tokenizer(doc.text, add_special_tokens=False, return_offsets_mapping=True)
    return TokenizedDocument(doc, list(encoded["input_ids"]), list(encoded["offset_mapping"]))


def make_windows(
    docs: Sequence[TokenizedDocument],
    tokenizer: Tokenizer,
    tag_to_id: Mapping[str, int],
    max_length: int = 512,
    stride: int = 128,
) -> list[Window]:
    """Cut every document into windows of at most ``max_length`` tokens incl. [CLS]/[SEP].

    Consecutive windows share ``stride`` tokens so that every token also appears away from
    a window edge. Labels come from the document's gold spans.
    """
    size = max_length - 2
    if not 0 <= stride < size:
        raise ValueError(f"stride must be in [0, {size}), got {stride}")
    windows = []
    for index, tokenized in enumerate(docs):
        tags, _ = encode(tokenized.doc.spans, tokenized.offsets)
        labels = [tag_to_id[t] for t in tags]
        for start in _window_starts(len(tokenized.input_ids), size, stride):
            end = start + size
            windows.append(
                Window(
                    doc_index=index,
                    start=start,
                    input_ids=[tokenizer.cls_token_id]
                    + tokenized.input_ids[start:end]
                    + [tokenizer.sep_token_id],
                    labels=[IGNORE_INDEX] + labels[start:end] + [IGNORE_INDEX],
                )
            )
    return windows


def merge_predictions(
    n_tokens: int, windows: Sequence[Window], predictions: Sequence[Sequence[int]]
) -> list[int]:
    """Pick, for every document token, the prediction of the window where it is most central.

    ``predictions[k]`` holds one label id per position of ``windows[k]``, including the
    [CLS] and [SEP] positions, which are ignored. Ties go to the earlier window.
    """
    best = [-1] * n_tokens
    merged = [IGNORE_INDEX] * n_tokens
    for window, predicted in zip(windows, predictions, strict=True):
        for offset in range(window.length):
            token = window.start + offset
            margin = min(offset, window.length - 1 - offset)
            if margin > best[token]:
                best[token] = margin
                merged[token] = int(predicted[offset + 1])
    if IGNORE_INDEX in merged:
        raise ValueError("some tokens are not covered by any window")
    return merged


def decode_documents(
    docs: Sequence[TokenizedDocument],
    windows: Sequence[Window],
    predictions: Sequence[Sequence[int]],
    id_to_tag: Mapping[int, str],
) -> list[Document]:
    """Turn per-window label ids back into one document of predicted spans per input."""
    by_doc: defaultdict[int, list[tuple[Window, Sequence[int]]]] = defaultdict(list)
    for window, predicted in zip(windows, predictions, strict=True):
        by_doc[window.doc_index].append((window, predicted))
    decoded = []
    for index, tokenized in enumerate(docs):
        own = by_doc[index]
        ids = merge_predictions(len(tokenized.input_ids), [w for w, _ in own], [p for _, p in own])
        spans = decode([id_to_tag[i] for i in ids], tokenized.offsets, tokenized.doc.text)
        decoded.append(Document(tokenized.doc.doc_id, tokenized.doc.text, tuple(spans)))
    return decoded


def _window_starts(n_tokens: int, size: int, stride: int) -> list[int]:
    starts = [0]
    while starts[-1] + size < n_tokens:
        starts.append(starts[-1] + size - stride)
    return starts
