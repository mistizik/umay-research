#!/usr/bin/env python3
"""Prepare a prospective template-disjoint structured QA split; never reads test annotations."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from prepare_tr_docvqa_sft import (
    ATTRIBUTION, EXPECTED_SHA256, REVISION, DATASET, load_split,
    make_example, select_balanced_documents, sha256, stable_rank,
)


def template_key(annotation):
    return annotation["question"], annotation["field"]


def select_template_holdout(annotations, seed, fraction):
    if not 0 < fraction < 0.5:
        raise ValueError("template holdout fraction must be greater than 0 and less than 0.5")
    kinds_by_template = defaultdict(set)
    for row in annotations:
        kinds_by_template[template_key(row)].add(row["document_type"])
    templates = sorted(kinds_by_template)
    if len(templates) < 4:
        raise ValueError("at least four distinct question/field templates are required")
    ranked = sorted(templates, key=lambda key: stable_rank(seed, json.dumps(key, ensure_ascii=False)))
    count = min(len(templates) - 1, max(1, round(len(templates) * fraction)))
    heldout = set(ranked[:count])
    for kind in sorted({kind for kinds in kinds_by_template.values() for kind in kinds}):
        if not any(kind in kinds_by_template[key] for key in heldout):
            heldout.add(next(key for key in ranked if kind in kinds_by_template[key]))
    if len(heldout) == len(templates):
        raise ValueError("holdout selection leaves no training templates")
    return heldout, kinds_by_template


def _make_examples(documents, annotations, records, seed, qa_per_document, include):
    by_document = defaultdict(list)
    for row in annotations:
        if row["document_id"] in records and include(template_key(row)):
            by_document[row["document_id"]].append(row)
    output = []
    for document in documents:
        doc_id = document["document_id"]
        candidates = sorted(by_document[doc_id], key=lambda row: stable_rank(seed, row["question_id"]))
        output.extend(make_example(row, records[doc_id]) for row in candidates[:qa_per_document])
    return output


def build_splits(train_docs, train_annotations, train_records,
                 val_docs, val_annotations, val_records,
                 train_document_limit=1500, eval_document_limit=300,
                 qa_per_document=2, seed=43, template_fraction=0.2):
    if min(train_document_limit, eval_document_limit, qa_per_document) < 1:
        raise ValueError("document limits and qa_per_document must be positive")
    heldout, kinds_by_template = select_template_holdout(train_annotations, seed, template_fraction)
    train_documents = select_balanced_documents(train_docs, train_document_limit, seed)
    eval_documents = select_balanced_documents(val_docs, eval_document_limit, seed + 1)
    train = _make_examples(train_documents, train_annotations, train_records, seed, qa_per_document,
                           lambda key: key not in heldout)
    evaluation = _make_examples(eval_documents, val_annotations, val_records, seed + 2, qa_per_document,
                                lambda key: key in heldout)
    template_by_question_id = {
        row["question_id"]: template_key(row)
        for row in (*train_annotations, *val_annotations)
    }
    train_templates = {template_by_question_id[row["case_id"]] for row in train}
    eval_templates = {template_by_question_id[row["case_id"]] for row in evaluation}
    train_ids = {row["document_id"] for row in train_documents}
    eval_ids = {row["document_id"] for row in eval_documents}
    if not train or not evaluation:
        raise ValueError("template-disjoint split produced an empty train or evaluation set")
    if train_templates & eval_templates:
        raise ValueError("train/evaluation question templates overlap")
    if train_ids & eval_ids:
        raise ValueError("train/evaluation document IDs overlap")
    if any(template_by_question_id[row["case_id"]] in heldout for row in train):
        raise ValueError("held-out template leaked into training annotations")
    if any(template_by_question_id[row["case_id"]] not in heldout for row in evaluation):
        raise ValueError("non-held-out template leaked into evaluation annotations")
    holdout_counts = Counter(kind for key in heldout for kind in kinds_by_template[key])
    train_types = Counter(row["document_type"] for row in train)
    eval_types = Counter(row["document_type"] for row in evaluation)
    return train, evaluation, {
        "seed": seed,
        "template_fraction_requested": template_fraction,
        "template_definition": "exact (question, field) pairs, matching audit_tr_docvqa_synth.py",
        "template_assignment_source": "train annotations only",
        "templates_total": len(kinds_by_template),
        "templates_held_out": len(heldout),
        "heldout_template_sha256": hashlib.sha256(
            json.dumps(sorted(heldout), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "heldout_template_counts_by_document_type": dict(sorted(holdout_counts.items())),
        "train_documents_selected": len(train_ids),
        "validation_documents_selected": len(eval_ids),
        "qa_per_document_cap": qa_per_document,
        "train_rows": len(train),
        "validation_rows": len(evaluation),
        "train_templates": len(train_templates),
        "validation_templates": len(eval_templates),
        "train_type_counts": dict(sorted(train_types.items())),
        "validation_type_counts": dict(sorted(eval_types.items())),
        "template_overlap": len(train_templates & eval_templates),
        "document_id_overlap": len(train_ids & eval_ids),
    }


def prepare(root, output, train_documents=1500, eval_documents=300,
            qa_per_document=2, seed=43, template_fraction=0.2):
    hashes = {}
    for relative, expected in EXPECTED_SHA256.items():
        actual = sha256(root / relative)
        if actual != expected:
            raise ValueError(f"pinned source hash mismatch for {relative}: {actual}")
        hashes[relative] = actual
    train_docs, train_annotations, train_records = load_split(root, "train")
    val_docs, val_annotations, val_records = load_split(root, "val")
    train, evaluation, selection = build_splits(
        train_docs, train_annotations, train_records,
        val_docs, val_annotations, val_records,
        train_documents, eval_documents, qa_per_document, seed, template_fraction,
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evaluation)):
        with (output / name).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "DATASET-NOTICE.txt").write_text(ATTRIBUTION + "\n", encoding="utf-8")
    manifest = {
        "status": "prospective_template_disjoint_validation_not_model_evidence",
        "dataset": DATASET,
        "revision": REVISION,
        "dataset_license_claim": "CC BY 4.0 on pinned dataset card; preserve attribution and notice",
        "task_scope": "Turkish QA over structured synthetic invoice/contract/offer JSON records; no OCR, layout, or real-document claim",
        "input_sha256": hashes,
        "selection": selection,
        "outputs": {name: {"rows": len(rows), "sha256": sha256(output / name)}
                    for name, rows in (("train.jsonl", train), ("eval.jsonl", evaluation))},
        "limitations": [
            "Prospective split only: the prior 0.6B adapter was trained on shared templates and cannot be evaluated as unseen-template generalization with this split.",
            "Public validation annotations are used; the upstream public test split is not loaded or used.",
            "Source is synthetic; structured JSON QA is not OCR, real-document accuracy, or general Turkish chat.",
            "The upstream license is a dataset-card claim; attribution and notices must accompany any derivative.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-documents", type=int, default=1500)
    parser.add_argument("--eval-documents", type=int, default=300)
    parser.add_argument("--qa-per-document", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--template-fraction", type=float, default=0.2)
    args = parser.parse_args()
    manifest = prepare(args.source_dir, args.output, args.train_documents, args.eval_documents,
                       args.qa_per_document, args.seed, args.template_fraction)
    print(json.dumps({"output": str(args.output), "status": manifest["status"],
                      "selection": manifest["selection"], "outputs": manifest["outputs"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
