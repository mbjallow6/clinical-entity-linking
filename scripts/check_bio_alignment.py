"""Check how exactly BC5CDR spans survive the round trip spans -> BIO tags -> spans."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from clinlink.datasets.bc5cdr import SPLIT_FILES, load_bc5cdr
from clinlink.ner.bio import decode, encode

DEFAULT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=510, help="model limit minus 2")
    parser.add_argument("--show", type=int, default=10)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not tokenizer.is_fast:
        raise RuntimeError(f"{args.model} has no fast tokenizer; offsets are unavailable")
    corpus_dir = args.raw_dir / "bc5cdr/CDR_Data/CDR.Corpus.v010516"

    print(f"Tokenizer: {args.model}")
    for split in SPLIT_FILES:
        total = exact = dropped = too_long = 0
        lengths, misses = [], Counter()
        for doc in load_bc5cdr(corpus_dir, split):
            offsets = tokenizer(doc.text, return_offsets_mapping=True, add_special_tokens=False)[
                "offset_mapping"
            ]
            lengths.append(len(offsets))
            too_long += len(offsets) > args.max_tokens
            tags, n_dropped = encode(doc.spans, offsets)
            dropped += n_dropped
            recovered = {(s.start, s.end, s.label) for s in decode(tags, offsets, doc.text)}
            for span in doc.spans:
                total += 1
                if (span.start, span.end, span.label) in recovered:
                    exact += 1
                else:
                    pieces = [doc.text[a:b] for a, b in offsets if a < span.end and b > span.start]
                    misses[f"{span.text!r} tokens={pieces}"] += 1
        print(
            f"\n{split}: spans={total} exactly recovered={exact / total:.2%} "
            f"dropped as overlapping={dropped} | tokens/doc max={max(lengths)} "
            f"mean={sum(lengths) / len(lengths):.0f} docs over limit={too_long}"
        )
        print(f"  most frequent misses: {misses.most_common(args.show)}")


if __name__ == "__main__":
    main()
