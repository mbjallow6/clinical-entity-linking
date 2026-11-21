"""Core data model shared by all datasets, linkers and metrics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Span:
    """A labelled character span ``text[start:end]`` linked to zero or more concepts."""

    start: int
    end: int
    label: str
    concept_ids: tuple[str, ...] = ()
    text: str = ""

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError(f"Invalid span offsets: start={self.start}, end={self.end}")


@dataclass(frozen=True, slots=True)
class Document:
    """A text with its gold or predicted spans."""

    doc_id: str
    text: str
    spans: tuple[Span, ...] = ()

    def __post_init__(self) -> None:
        for span in self.spans:
            if span.end > len(self.text):
                raise ValueError(
                    f"{self.doc_id}: span {span.start}:{span.end} exceeds text length "
                    f"{len(self.text)}"
                )
            found = self.text[span.start : span.end]
            if span.text and found != span.text:
                raise ValueError(
                    f"{self.doc_id}: offset mismatch at {span.start}:{span.end}: "
                    f"expected {span.text!r}, found {found!r}"
                )


@dataclass(frozen=True, slots=True)
class Concept:
    """An entry of a terminology: identifier, preferred name, synonyms and categories."""

    concept_id: str
    name: str
    synonyms: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        """Preferred name followed by all distinct synonyms."""
        return (self.name, *(s for s in self.synonyms if s != self.name))
