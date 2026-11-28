"""Ablation of dictionary baselines on BC5CDR, with the most frequent errors of the last."""

from __future__ import annotations

import argparse
from collections import Counter

# from dataclasses import replace
from functools import partial
from pathlib import Path

from clinlink.datasets.bc5cdr import load_bc5cdr, mesh_label

# from clinlink.evaluation import char_iou, linking_prf, ner_prf
from clinlink.evaluation import char_iou, linking_prf, ner_prf, restrict_to_label
from clinlink.linking.abbreviations import propagate_abbreviations
from clinlink.linking.dictionary import (
    DictionaryLinker,
    entries_from_annotations,
    entries_from_terminology,
)
from clinlink.ontology.mesh import load_mesh
from clinlink.schema import Document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--min-chars", type=int, default=4, help="shortest MeSH name used")
    parser.add_argument("--min-precision", type=float, default=0.5, help="pruning threshold")
    parser.add_argument("--min-count", type=int, default=3, help="matches needed to prune")
    parser.add_argument("--show-errors", type=int, default=15)
    args = parser.parse_args()

    corpus_dir = args.raw_dir / "bc5cdr/CDR_Data/CDR.Corpus.v010516"
    train, gold = load_bc5cdr(corpus_dir, "train"), load_bc5cdr(corpus_dir, args.split)
    mesh = load_mesh(args.raw_dir / "mesh/desc2026.xml", args.raw_dir / "mesh/supp2026.xml")

    def build(
        use_mesh: bool = True,
        keep_case: bool = True,
        prune: bool = True,
        excluded: tuple[str, ...] = (),
    ) -> DictionaryLinker:
        linker = DictionaryLinker(keep_abbreviation_case=keep_case)
        linker.add_all(entries_from_annotations(train, keep_case))
        if use_mesh:
            label_of = partial(mesh_label, excluded_chemicals=excluded)
            linker.add_all(entries_from_terminology(mesh.values(), label_of, args.min_chars))
        if prune:
            linker.prune(train, args.min_precision, args.min_count)
        return linker

    def with_abbreviations(linker: DictionaryLinker):
        return lambda doc: propagate_abbreviations(linker.predict(doc))

    pruned = build()
    variants = {
        "A: train": build(use_mesh=False, keep_case=False, prune=False).predict,
        "B: + MeSH": build(keep_case=False, prune=False).predict,
        "C: + abbreviation case": build(prune=False).predict,
        "D: + precision pruning": pruned.predict,
        "E: + local abbreviations": with_abbreviations(pruned),
        "F: + no proteins/enzymes": with_abbreviations(build(excluded=("D08.811", "D12.776"))),
        "G: + no peptides": with_abbreviations(build(excluded=("D08.811", "D12.776", "D12.644"))),
    }

    print(f"Evaluated on: {args.split}")
    pred = []
    for name, predict in variants.items():
        pred = [predict(doc) for doc in gold]
        print(f"\n{name}")
        for label in (None, "Chemical", "Disease"):
            # g, p = only(gold, label), only(pred, label)
            g, p = restrict_to_label(gold, label), restrict_to_label(pred, label)
            print(
                f"  {label or 'All':8s} NER {ner_prf(g, p).f1:.3f}  "
                f"linking {linking_prf(g, p)}  charIoU {char_iou(g, p):.3f}"
            )

    show_errors(gold, pred, args.show_errors)


# def only(docs: list[Document], label: str | None) -> list[Document]:
#     if label is None:
#         return docs
#     return [replace(d, spans=tuple(s for s in d.spans if s.label == label)) for d in docs]


def show_errors(gold: list[Document], pred: list[Document], top: int) -> None:
    false_pos, false_neg = Counter(), Counter()
    for g, p in zip(gold, pred, strict=True):
        gold_keys = {(s.start, s.end, s.label) for s in g.spans}
        pred_keys = {(s.start, s.end, s.label) for s in p.spans}
        false_pos.update(
            f"{s.text} [{s.label}]" for s in p.spans if (s.start, s.end, s.label) not in gold_keys
        )
        false_neg.update(
            f"{s.text} [{s.label}]" for s in g.spans if (s.start, s.end, s.label) not in pred_keys
        )
    print(f"\nMost frequent false positives (last variant): {false_pos.most_common(top)}")
    print(f"\nMost frequent false negatives (last variant): {false_neg.most_common(top)}")
    print(f"\nMissed mentions inside a wrong prediction: {swallowed(gold, pred).most_common(top)}")


def swallowed(gold: list[Document], pred: list[Document]) -> Counter[str]:
    """Count gold mentions missed because an overlapping prediction took their place."""
    counts: Counter[str] = Counter()
    for g, p in zip(gold, pred, strict=True):
        predicted = {(s.start, s.end, s.label) for s in p.spans}
        for gs in g.spans:
            if (gs.start, gs.end, gs.label) in predicted:
                continue
            for ps in p.spans:
                if ps.start < gs.end and gs.start < ps.end:
                    counts[f"{gs.text!r} -> {ps.text!r} [{ps.label}]"] += 1
    return counts


if __name__ == "__main__":
    main()
