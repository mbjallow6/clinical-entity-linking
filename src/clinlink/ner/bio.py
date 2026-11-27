"""Convert between character spans and token-level BIO tags.

Works with any tokenizer that reports character offsets per token, so the same code
serves every transformer model. Tokens with empty offsets (special tokens) get no tag.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from clinlink.schema import Span

OUTSIDE = "O"
Offsets = Sequence[tuple[int, int]]


def tag_names(labels: Iterable[str]) -> list[str]:
    """Tag inventory for a label set, e.g. ["O", "B-Chemical", "I-Chemical", ...]."""
    return [OUTSIDE] + [f"{prefix}-{label}" for label in sorted(labels) for prefix in "BI"]


def encode(spans: Iterable[Span], offsets: Offsets) -> tuple[list[str | None], int]:
    """Tag each token B-, I- or O by the span it overlaps.

    Overlapping spans cannot both be expressed in BIO; the earlier (then longer) one is
    kept. Returns the tags (None for special tokens) and the number of spans dropped.
    """
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    kept: list[Span] = []
    for span in ordered:
        if not kept or span.start >= kept[-1].end:
            kept.append(span)
    dropped = len(ordered) - len(kept)
    tags: list[str | None] = []
    current = 0
    previous: Span | None = None
    for start, end in offsets:
        if start == end:
            tags.append(None)
            continue
        while current < len(kept) and kept[current].end <= start:
            current += 1
        span = kept[current] if current < len(kept) else None
        if span is not None and span.start < end:
            tags.append(f"{'I' if span is previous else 'B'}-{span.label}")
            previous = span
        else:
            tags.append(OUTSIDE)
            previous = None
    return tags, dropped


def decode(tags: Sequence[str | None], offsets: Offsets, text: str) -> list[Span]:
    """Turn BIO tags back into spans; an I- tag without a matching open span starts one."""
    spans: list[Span] = []
    open_label: str | None = None
    start = end = 0
    for tag, (token_start, token_end) in zip(tags, offsets, strict=True):
        if tag is None:
            continue
        prefix, _, label = tag.partition("-")
        if open_label is not None and (prefix != "I" or label != open_label):
            spans.append(Span(start, end, open_label, (), text[start:end]))
            open_label = None
        if prefix == "B" or (prefix == "I" and open_label is None):
            open_label, start = label, token_start
        if open_label is not None:
            end = token_end
    if open_label is not None:
        spans.append(Span(start, end, open_label, (), text[start:end]))
    return spans
