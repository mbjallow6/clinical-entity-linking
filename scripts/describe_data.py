"""Print a descriptive report of BC5CDR and its coverage by MeSH 2026."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from clinlink.datasets.bc5cdr import SPLIT_FILES, load_bc5cdr
from clinlink.ontology.mesh import load_mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    corpus = {
        split: load_bc5cdr(args.raw_dir / "bc5cdr/CDR_Data/CDR.Corpus.v010516", split)
        for split in SPLIT_FILES
    }
    mesh = load_mesh(args.raw_dir / "mesh/desc2026.xml", args.raw_dir / "mesh/supp2026.xml")

    print("== Corpus ==")
    for split, docs in corpus.items():
        spans = [s for d in docs for s in d.spans]
        labels = Counter(s.label for s in spans)
        print(
            f"{split:5s} docs={len(docs):4d} mentions={len(spans):5d} {dict(labels)} "
            f"unlinked={sum(not s.concept_ids for s in spans)} "
            f"composite={sum(len(s.concept_ids) > 1 for s in spans)} "
            f"unique_concepts={len({c for s in spans for c in s.concept_ids})}"
        )

    ids = {
        split: {c for d in docs for s in d.spans for c in s.concept_ids}
        for split, docs in corpus.items()
    }
    leaked = {d.doc_id for d in corpus["train"]} & {d.doc_id for d in corpus["test"]}
    if leaked:
        raise RuntimeError(f"Document leakage between train and test: {sorted(leaked)[:5]}")

    print("\n== Long tail: test mentions whose concept never appears in training ==")
    test_spans = [s for d in corpus["test"] for s in d.spans if s.concept_ids]
    for name, seen in (("train", ids["train"]), ("train+dev", ids["train"] | ids["dev"])):
        unseen = sum(not set(s.concept_ids) <= seen for s in test_spans)
        print(f"unseen vs {name:9s}: {unseen}/{len(test_spans)} = {unseen / len(test_spans):.1%}")
    print(
        f"unique test concepts also in train: {len(ids['test'] & ids['train'])}/{len(ids['test'])}"
    )

    print("\n== MeSH 2026 ==")
    kinds = Counter(cid[0] for cid in mesh)
    print(f"concepts={len(mesh)} descriptors={kinds['D']} supplementary={kinds['C']}")
    all_ids = set().union(*ids.values())
    missing = sorted(all_ids - mesh.keys())
    print(
        f"gold concepts missing from MeSH 2026: {len(missing)}/{len(all_ids)} e.g. {missing[:10]}"
    )

    print("\n== Dictionary ceiling: mention text equals a MeSH name of its gold concept ==")
    for label in ("Chemical", "Disease"):
        spans = [s for s in test_spans if s.label == label]
        hits = sum(
            any(
                s.text.lower() in {n.lower() for n in mesh[c].names}
                for c in s.concept_ids
                if c in mesh
            )
            for s in spans
        )
        print(f"{label:8s}: {hits}/{len(spans)} = {hits / len(spans):.1%}")


if __name__ == "__main__":
    main()
