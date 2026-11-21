"""Dictionary linker: longest-match lookup of known names in tokenized text."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from clinlink.schema import Concept, Document, Span

_TOKEN = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True, slots=True)
class Entry:
    """What a dictionary name resolves to."""

    label: str
    concept_ids: tuple[str, ...]


def tokenize(text: str, keep_abbreviation_case: bool = True) -> list[tuple[str, int, int]]:
    """Split into normalised word and punctuation tokens with character offsets."""
    norm = normalize if keep_abbreviation_case else str.lower
    return [(norm(m.group()), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def normalize(token: str) -> str:
    """Lowercase a token unless it looks like an abbreviation or chemical symbol.

    "NO", "ALL", "mRNA" (uppercase after the first letter) and "Mg", "H" (short and
    capitalised) keep their case, so they no longer match "no", "all", "mg" or "h".
    """
    if any(c.isupper() for c in token[1:]) or (len(token) <= 2 and token[0].isupper()):
        return token
    return token.lower()


class DictionaryLinker:
    """Greedy left-to-right, longest-match-first lookup of names in text."""

    def __init__(self, max_tokens: int = 10, keep_abbreviation_case: bool = True) -> None:
        self.max_tokens = max_tokens
        self.keep_abbreviation_case = keep_abbreviation_case
        self._entries: dict[tuple[str, ...], Entry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, name: str, entry: Entry, overwrite: bool = False) -> None:
        key = self._key(name)
        if key and len(key) <= self.max_tokens and (overwrite or key not in self._entries):
            self._entries[key] = entry

    def add_all(self, entries: Iterable[tuple[str, Entry]], overwrite: bool = False) -> None:
        for name, entry in entries:
            self.add(name, entry, overwrite)

    def prune(
        self, docs: Iterable[Document], min_precision: float = 0.5, min_count: int = 3
    ) -> list[tuple[str, int, int]]:
        """Remove names whose matches in ``docs`` are rarely gold mentions.

        A match is correct when a gold span has the same offsets and label. Names matched
        at least ``min_count`` times with precision below ``min_precision`` are removed.
        Use training documents only. Returns (name, correct, matched) for removed names.
        """
        matched: Counter[tuple[str, ...]] = Counter()
        correct: Counter[tuple[str, ...]] = Counter()
        for doc in docs:
            gold = {(s.start, s.end, s.label) for s in doc.spans}
            for span in self.predict(doc).spans:
                key = self._key(span.text)
                matched[key] += 1
                correct[key] += (span.start, span.end, span.label) in gold
        noisy = [k for k, n in matched.items() if n >= min_count and correct[k] / n < min_precision]
        for key in noisy:
            del self._entries[key]
        return sorted(((" ".join(k), correct[k], matched[k]) for k in noisy), key=lambda r: -r[2])

    def predict(self, doc: Document) -> Document:
        tokens = tokenize(doc.text, self.keep_abbreviation_case)
        spans, i = [], 0
        while i < len(tokens):
            match = self._longest_match(tokens, i)
            if match is None:
                i += 1
                continue
            length, entry = match
            start, end = tokens[i][1], tokens[i + length - 1][2]
            spans.append(Span(start, end, entry.label, entry.concept_ids, doc.text[start:end]))
            i += length
        return Document(doc.doc_id, doc.text, tuple(spans))

    def _key(self, name: str) -> tuple[str, ...]:
        return tuple(t for t, _, _ in tokenize(name, self.keep_abbreviation_case))

    def _longest_match(
        self, tokens: list[tuple[str, int, int]], i: int
    ) -> tuple[int, Entry] | None:
        for length in range(min(self.max_tokens, len(tokens) - i), 0, -1):
            entry = self._entries.get(tuple(t for t, _, _ in tokens[i : i + length]))
            if entry is not None:
                return length, entry
        return None


def entries_from_annotations(
    docs: Iterable[Document], keep_abbreviation_case: bool = True
) -> Iterator[tuple[str, Entry]]:
    """One entry per distinct normalised mention: its most frequent (label, concepts) pair."""
    seen: defaultdict[str, Counter[Entry]] = defaultdict(Counter)
    for doc in docs:
        for span in doc.spans:
            if span.concept_ids:
                key = " ".join(t for t, _, _ in tokenize(span.text, keep_abbreviation_case))
                seen[key][Entry(span.label, span.concept_ids)] += 1
    for name, counts in seen.items():
        yield name, counts.most_common(1)[0][0]


def entries_from_terminology(
    concepts: Iterable[Concept],
    label_of: Callable[[Concept], str | None],
    min_chars: int = 1,
) -> Iterator[tuple[str, Entry]]:
    """One entry per concept name; concepts whose label is None are skipped.

    Preferred names are yielded before synonyms, so with first-wins insertion a name
    that is one concept's preferred name beats the same string as another's synonym.
    """
    labelled = [(c, label) for c in concepts if (label := label_of(c)) is not None]
    for concept, label in labelled:
        if len(concept.name) >= min_chars:
            yield concept.name, Entry(label, (concept.concept_id,))
    for concept, label in labelled:
        for synonym in concept.synonyms:
            if len(synonym) >= min_chars:
                yield synonym, Entry(label, (concept.concept_id,))
