"""Document-level abbreviation handling (Schwartz & Hearst, 2003).

Finds definitions of the form "long form (SF)" and makes every use of SF in the same
document carry the meaning of its long form.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from clinlink.schema import Document

_PAREN = re.compile(r"\(([^()]{1,10})\)")
_CLAUSE_END = re.compile(r"[.;:]\s")


@dataclass(frozen=True, slots=True)
class Abbreviation:
    """A short form and the character range of its long form."""

    short: str
    long_start: int
    long_end: int


def find_abbreviations(text: str) -> list[Abbreviation]:
    """Return "long form (SF)" definitions found in ``text``."""
    found = []
    for match in _PAREN.finditer(text):
        short = match.group(1).strip()
        if not _is_short_form(short):
            continue
        before = text[: match.start()].rstrip()
        clause_starts = [m.end() for m in _CLAUSE_END.finditer(before)]
        window_start = clause_starts[-1] if clause_starts else 0
        max_words = min(len(short) + 5, 2 * len(short))
        words = list(re.finditer(r"\S+", before[window_start:]))[-max_words:]
        if not words:
            continue
        candidate_start = window_start + words[0].start()
        long_form = _best_long_form(short, before[candidate_start:])
        if long_form is None:
            continue
        found.append(Abbreviation(short, len(before) - len(long_form), len(before)))
    return found


def propagate_abbreviations(doc: Document) -> Document:
    """Relabel every use of a locally defined short form with its long form's meaning.

    If the long form is a predicted span, all uses of the short form receive its label
    and concepts. If not, predictions on the short form are removed, because the
    document defines it as something else.
    """
    spans = list(doc.spans)
    for abbreviation in find_abbreviations(doc.text):
        source = next(
            (
                s
                for s in spans
                if s.end == abbreviation.long_end and s.start >= abbreviation.long_start
            ),
            None,
        )
        uses = [
            (m.start(), m.end())
            for m in re.finditer(rf"(?<!\w){re.escape(abbreviation.short)}(?!\w)", doc.text)
        ]
        spans = [s for s in spans if not any(s.start < e and b < s.end for b, e in uses)]
        if source is not None:
            spans += [replace(source, start=b, end=e, text=doc.text[b:e]) for b, e in uses]
    return Document(doc.doc_id, doc.text, tuple(sorted(spans, key=lambda s: (s.start, s.end))))


def _is_short_form(candidate: str) -> bool:
    return (
        2 <= len(candidate) <= 10
        and len(candidate.split()) <= 2
        and candidate[0].isalnum()
        and any(c.isalpha() for c in candidate)
    )


def _best_long_form(short: str, long: str) -> str | None:
    # Match short-form characters right to left inside the long form; the first one
    # must start a word (Schwartz & Hearst, 2003).
    s, i = len(short) - 1, len(long) - 1
    while s >= 0:
        char = short[s].lower()
        if not char.isalnum():
            s -= 1
            continue
        while i >= 0 and (long[i].lower() != char or (s == 0 and i > 0 and long[i - 1].isalnum())):
            i -= 1
        if i < 0:
            return None
        i -= 1
        s -= 1
    start = long.rfind(" ", 0, i + 1) + 1
    long_form = long[start:]
    if len(long_form) <= len(short) or short.lower() in long_form.lower().split():
        return None
    return long_form
