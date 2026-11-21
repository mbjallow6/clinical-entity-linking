"""Loader for MeSH XML: descriptors (D...) and supplementary concept records (C...)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

from clinlink.schema import Concept


def load_mesh(
    descriptor_xml: str | Path, supplementary_xml: str | Path | None = None
) -> dict[str, Concept]:
    """Return all MeSH concepts as a dict keyed by MeSH unique identifier."""
    concepts = {c.concept_id: c for c in iter_descriptors(descriptor_xml)}
    if supplementary_xml is not None:
        concepts.update((c.concept_id, c) for c in iter_supplementary(supplementary_xml))
    return concepts


def iter_descriptors(path: str | Path) -> Iterator[Concept]:
    """Yield descriptors; categories are their tree numbers (e.g. C04.557.580)."""
    for record in _iter_records(path, "DescriptorRecord"):
        yield Concept(
            concept_id=record.findtext("DescriptorUI"),
            name=record.findtext("DescriptorName/String"),
            synonyms=_term_strings(record),
            categories=tuple(t.text for t in record.iterfind("TreeNumberList/TreeNumber")),
        )


def iter_supplementary(path: str | Path) -> Iterator[Concept]:
    """Yield supplementary concept records; category is their SCR class, e.g. "SCR1"."""
    for record in _iter_records(path, "SupplementalRecord"):
        yield Concept(
            concept_id=record.findtext("SupplementalRecordUI"),
            name=record.findtext("SupplementalRecordName/String"),
            synonyms=_term_strings(record),
            categories=(f"SCR{record.get('SCRClass', '')}",),
        )


def _term_strings(record: ET.Element) -> tuple[str, ...]:
    # Only entry terms under ConceptList; qualifier and mapped-heading names are excluded.
    terms = (t.text for t in record.iterfind("ConceptList/Concept/TermList/Term/String"))
    return tuple(dict.fromkeys(t for t in terms if t))


def _iter_records(path: str | Path, tag: str) -> Iterator[ET.Element]:
    # Stream the file record by record so memory stays flat on the large SCR file.
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag == tag:
            yield element
            element.clear()
