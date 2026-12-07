#!/usr/bin/env python3
"""Prepare a pinned, structured-record QA pilot from TR-DocVQA-Synth train/val only."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from audit_tr_docvqa_synth import answer_matches_source, resolve_field


DATASET = "Ethosoft/TR-DocVQA-Synth"
REVISION = "1f1ee4ba172c85a461fcbb62d41ddb04831f9736"
EXPECTED_SHA256 = {
    "documents/train_documents.jsonl": "0d389de5400fef480c04930323e3648aa842ceffac4bf012d72c61442085305e",
    "documents/val_documents.jsonl": "755388e4d06ea8e93f646f0818a7c6b0efe3d566c7f20135677fb973f28c0d1f",
    "annotations/train.jsonl": "687dacf74bb27abc32e36755e6227a2f0de8dbb7974b7cb71a3eb4745c3ffa9a",
    "annotations/val.jsonl": "58f1545001866ad1b4fae14c17a596da9b39657ae498827a44b95bbca0a6bbc8",
    "source_records/contracts.jsonl": "52ef81ebdd7096a2d219e6b9bfb316ffdcd488b2830fb347c1e6844cada3fe6b",
    "source_records/invoices.jsonl": "1577c988f2f0e384496a7e3fef9f036027bbcc6b0fa7b982ceb0b6e60bd38775",
    "source_records/offers.jsonl": "2f6eb5ef14cf0a5ecbc9d93d2aac64c4fa4b17dd868efa964f4488ce8cec4ed9",
}
ATTRIBUTION = (
    "TR-DocVQA-Synth by Ethosoft, dataset card claims CC BY 4.0. "
    "Source revision: 1f1ee4ba172c85a461fcbb62d41ddb04831f9736. "
    "This pilot uses train annotations and structured source records only; "
    "it does not include images or test-split examples. Preserve attribution and license notices."
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from error


def stable_rank(seed, value):
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def select_balanced_documents(documents, limit, seed):
    """Choose documents round-robin across types, deterministically by content ID."""
    buckets = defaultdict(list)
    for row in documents:
        buckets[row["document_type"]].append(row)
    for rows in buckets.values():
        rows.sort(key=lambda row: stable_rank(seed, row["document_id"]))
    kinds = sorted(buckets)
    selected = []
    while len(selected) < limit:
        changed = False
        for kind in kinds:
            if buckets[kind] and len(selected) < limit:
                selected.append(buckets[kind].pop(0))
                changed = True
        if not changed:
            break
    return selected


def make_example(annotation, record):
    value = resolve_field(record, annotation["field"])
    if value is None or answer_matches_source(value, annotation["answer"]) is not True:
        raise ValueError(f"source-value mismatch for {annotation['question_id']}")
    document = {"document_type": annotation["document_type"], **record}
    user = (
        "Aşağıdaki yapılandırılmış, sentetik belge kaydını kullan. Yalnızca kayıtta bulunan bilgiyi cevapla; "
        "kayıtta yoksa bunu açıkça belirt. Kısa cevap ver.\n"
        "BELGE KAYDI (JSON):\n"
        + json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\nSORU: " + annotation["question"]
    )
    return {"case_id": annotation["question_id"],
            "document_type": annotation["document_type"],
            "field": annotation["field"],
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": annotation["answer"]}]}


def select_examples(documents, annotations, records, limit_documents, qa_per_document, seed):
    selected_docs = select_balanced_documents(documents, limit_documents, seed)
    annotations_by_doc = defaultdict(list)
    for row in annotations:
        if row["document_id"] in records:
            annotations_by_doc[row["document_id"]].append(row)
    output = []
    counts = defaultdict(int)
    for doc in selected_docs:
        doc_id = doc["document_id"]
        candidates = sorted(annotations_by_doc[doc_id],
                            key=lambda row: stable_rank(seed, row["question_id"]))
        for annotation in candidates[:qa_per_document]:
            output.append(make_example(annotation, records[doc_id]))
            counts[doc["document_type"]] += 1
    return output, dict(sorted(counts.items()))


def load_split(root, split):
    documents = list(read_jsonl(root / "documents" / f"{split}_documents.jsonl"))
    annotations = list(read_jsonl(root / "annotations" / f"{split}.jsonl"))
    allowed = {row["document_id"] for row in documents}
    records = {}
    for kind in ("contracts", "invoices", "offers"):
        for row in read_jsonl(root / "source_records" / f"{kind}.jsonl"):
            if row.get("document_id") in allowed:
                if row["document_id"] in records:
                    raise ValueError(f"duplicate source record: {row['document_id']}")
                records[row["document_id"]] = row
    if set(records) != allowed:
        raise ValueError(f"{split} source record/document IDs do not match")
    return documents, annotations, records


def prepare(root, output, train_documents=1500, eval_documents=300, qa_per_document=2, seed=43):
    if train_documents < 1 or eval_documents < 1 or qa_per_document < 1:
        raise ValueError("document limits and qa_per_document must be positive")
    hashes = {}
    for relative, expected in EXPECTED_SHA256.items():
        path = root / relative
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"pinned source hash mismatch for {relative}: {actual}")
        hashes[relative] = actual

    train_docs, train_annotations, train_records = load_split(root, "train")
    val_docs, val_annotations, val_records = load_split(root, "val")
    train, train_type_counts = select_examples(train_docs, train_annotations, train_records,
                                               train_documents, qa_per_document, seed)
    evaluation, eval_type_counts = select_examples(val_docs, val_annotations, val_records,
                                                   eval_documents, qa_per_document, seed + 1)
    if not train or not evaluation:
        raise ValueError("no examples were selected")
    train_ids = {row["document_id"] for row in select_balanced_documents(train_docs, train_documents, seed)}
    eval_ids = {row["document_id"] for row in select_balanced_documents(val_docs, eval_documents, seed + 1)}
    if train_ids & eval_ids:
        raise ValueError("train/validation document IDs overlap")

    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evaluation)):
        with (output / name).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    notice = output / "DATASET-NOTICE.txt"
    notice.write_text(ATTRIBUTION + "\n", encoding="utf-8")
    manifest = {
        "status": "prepared_candidate_not_general_document_or_OCR_training",
        "dataset": DATASET,
        "revision": REVISION,
        "dataset_license_claim": "CC BY 4.0 on pinned dataset card; source attribution retained",
        "task_scope": "Turkish QA over structured synthetic invoice/contract/offer records; no OCR, layout, or real-document claim",
        "inputs_sha256": hashes,
        "selection": {"seed": seed, "train_documents": len(train_ids), "validation_documents": len(eval_ids),
                      "qa_per_document": qa_per_document, "train_type_counts": train_type_counts,
                      "validation_type_counts": eval_type_counts},
        "outputs": {name: {"rows": len(rows), "sha256": sha256(output / name)}
                    for name, rows in (("train.jsonl", train), ("eval.jsonl", evaluation))},
        "limitations": ["All source data are synthetic according to the publisher.",
                         "Only train and validation annotations/documents select examples; test annotations and source rows are not passed to example construction.",
                         "Structured source records are exposed as JSON; this is not OCR or document-image reading.",
                         "Question templates are shared across public splits, and no blind test is claimed.",
                         "The upstream license is a dataset-card claim; preserve CC BY 4.0 attribution and notices.",
                         "Not a broad Turkish conversational dataset or general pretraining corpus."],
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
    args = parser.parse_args()
    report = prepare(args.source_dir, args.output, args.train_documents, args.eval_documents,
                     args.qa_per_document, args.seed)
    print(json.dumps({"output": str(args.output), "status": report["status"],
                      "train": report["outputs"]["train.jsonl"],
                      "eval": report["outputs"]["eval.jsonl"],
                      "selection": report["selection"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
