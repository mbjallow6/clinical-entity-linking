"""Evaluate dictionary baselines on BC5CDR and show their most frequent errors."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

from clinlink.datasets.bc5cdr import load_bc5cdr, mesh_label
from clinlink.evaluation import char_iou, linking_prf, ner_prf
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
    parser.add_argument("--show-errors", type=int, default=15)
    args = parser.parse_args()

    corpus_dir = args.raw_dir / "bc5cdr/CDR_Data/CDR.Corpus.v010516"
    train, gold = load_bc5cdr(corpus_dir, "train"), load_bc5cdr(corpus_dir, args.split)
    mesh = load_mesh(args.raw_dir / "mesh/desc2026.xml", args.raw_dir / "mesh/supp2026.xml")

    train_only = DictionaryLinker()
    train_only.add_all(entries_from_annotations(train))

    with_mesh = DictionaryLinker()
    with_mesh.add_all(entries_from_annotations(train))
    with_mesh.add_all(entries_from_terminology(mesh.values(), mesh_label, args.min_chars))

    print(f"Evaluated on: {args.split}")
    results = {}
    for name, linker in (("A: train", train_only), ("B: train+MeSH", with_mesh)):
        pred = [linker.predict(doc) for doc in gold]
        results[name] = pred
        print(f"\n{name}  ({len(linker):,} names)")
        for label in (None, "Chemical", "Disease"):
            g, p = only(gold, label), only(pred, label)
            print(
                f"  {label or 'All':8s} NER {ner_prf(g, p).f1:.3f}  "
                f"linking {linking_prf(g, p)}  charIoU {char_iou(g, p):.3f}"
            )

    show_errors(gold, results["B: train+MeSH"], args.show_errors)


def only(docs: list[Document], label: str | None) -> list[Document]:
    if label is None:
        return docs
    return [replace(d, spans=tuple(s for s in d.spans if s.label == label)) for d in docs]


def show_errors(gold: list[Document], pred: list[Document], top: int) -> None:
    false_pos, false_neg = Counter(), Counter()
    for g, p in zip(gold, pred, strict=True):
        gold_keys = {(s.start, s.end, s.label) for s in g.spans}
        pred_keys = {(s.start, s.end, s.label) for s in p.spans}
        false_pos.update(
            f"{s.text.lower()} [{s.label}]"
            for s in p.spans
            if (s.start, s.end, s.label) not in gold_keys
        )
        false_neg.update(
            f"{s.text.lower()} [{s.label}]"
            for s in g.spans
            if (s.start, s.end, s.label) not in pred_keys
        )
    print(f"\nMost frequent false positives (B): {false_pos.most_common(top)}")
    print(f"\nMost frequent false negatives (B): {false_neg.most_common(top)}")


if __name__ == "__main__":
    main()
