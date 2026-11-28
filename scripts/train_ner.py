"""Fine-tune a transformer for BIO span detection on BC5CDR and evaluate it on dev."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from clinlink.datasets.bc5cdr import load_bc5cdr
from clinlink.evaluation import ner_prf, restrict_to_label
from clinlink.ner.bio import tag_names
from clinlink.ner.windows import Window, decode_documents, make_windows, tokenize

DEFAULT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
LABELS = ("Chemical", "Disease")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ner/biomedbert"))
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="first N docs per split")
    args = parser.parse_args()

    set_seed(args.seed)
    corpus_dir = args.raw_dir / "bc5cdr/CDR_Data/CDR.Corpus.v010516"
    tags = tag_names(LABELS)
    tag_to_id = {tag: i for i, tag in enumerate(tags)}
    id_to_tag = dict(enumerate(tags))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train = [tokenize(d, tokenizer) for d in load_bc5cdr(corpus_dir, "train")[: args.limit]]
    dev = [tokenize(d, tokenizer) for d in load_bc5cdr(corpus_dir, "dev")[: args.limit]]
    train_windows = make_windows(train, tokenizer, tag_to_id, args.max_length, args.stride)
    dev_windows = make_windows(dev, tokenizer, tag_to_id, args.max_length, args.stride)
    print(f"windows: train={len(train_windows)} dev={len(dev_windows)}")

    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(tags), id2label=id_to_tag, label2id=tag_to_id
    )
    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=1,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=features(train_windows),
        eval_dataset=features(dev_windows),
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "best"))

    logits = trainer.predict(features(dev_windows)).predictions
    predicted = decode_documents(dev, dev_windows, logits.argmax(-1), id_to_tag)
    gold = [t.doc for t in dev]
    metrics = {}
    for label in (None, *LABELS):
        result = ner_prf(restrict_to_label(gold, label), restrict_to_label(predicted, label))
        metrics[label or "All"] = {
            "precision": result.precision,
            "recall": result.recall,
            "f1": result.f1,
            "tp": result.tp,
            "fp": result.fp,
            "fn": result.fn,
        }
        print(f"dev NER {label or 'All':8s} {result}")
    (args.output_dir / "dev_metrics.json").write_text(json.dumps(metrics, indent=2))


def features(windows: list[Window]) -> list[dict[str, list[int]]]:
    return [
        {"input_ids": w.input_ids, "attention_mask": [1] * len(w.input_ids), "labels": w.labels}
        for w in windows
    ]


if __name__ == "__main__":
    main()
