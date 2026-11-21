"""Loader for the BioCreative V CDR corpus (PubTator format, MeSH-linked)."""

from __future__ import annotations

from pathlib import Path

from clinlink.schema import Concept, Document, Span

SPLIT_FILES = {
    "train": "CDR_TrainingSet.PubTator.txt",
    "dev": "CDR_DevelopmentSet.PubTator.txt",
    "test": "CDR_TestSet.PubTator.txt",
}
UNLINKED_ID = "-1"


def load_bc5cdr(corpus_dir: str | Path, split: str) -> list[Document]:
    """Load one split ("train", "dev" or "test") from ``CDR.Corpus.v010516``."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_FILES)}")
    path = Path(corpus_dir) / SPLIT_FILES[split]
    blocks = path.read_text(encoding="utf-8").strip().split("\n\n")
    return [parse_pubtator_block(block) for block in blocks]


def parse_pubtator_block(block: str) -> Document:
    """Parse one PubTator document: title line, abstract line, annotation lines."""
    lines = block.strip().split("\n")
    doc_id, _, title = lines[0].split("|", 2)
    abstract_id, _, abstract = lines[1].split("|", 2)
    if abstract_id != doc_id:
        raise ValueError(f"Title/abstract id mismatch: {doc_id} vs {abstract_id}")
    text = f"{title} {abstract}"

    spans = []
    for line in lines[2:]:
        fields = line.split("\t")
        if fields[0] != doc_id:
            raise ValueError(f"{doc_id}: annotation belongs to {fields[0]}")
        if fields[1] == "CID":  # document-level relation, not a mention
            continue
        start, end, mention, label, ids = fields[1:6]
        concept_ids = tuple(i for i in ids.split("|") if i != UNLINKED_ID)
        spans.append(Span(int(start), int(end), label, concept_ids, mention))
    return Document(doc_id, text, tuple(spans))


def mesh_label(concept: Concept) -> str | None:
    """Map a MeSH concept to a BC5CDR label using its tree numbers or SCR class."""
    if any(t.startswith(("C", "F03")) for t in concept.categories) or "SCR3" in concept.categories:
        return "Disease"
    if any(t.startswith("D") for t in concept.categories) or "SCR1" in concept.categories:
        return "Chemical"
    return None
