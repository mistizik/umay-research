#!/usr/bin/env python3
"""Score structured-record QA predictions on the prepared public validation split."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from audit_tr_docvqa_synth import numeric_answer


NUMERIC_FIELDS = {
    "contract_amount", "duration_months", "payment_due_days", "penalty_amount",
    "termination_notice_days", "items.count", "payable_amount", "vat_total",
    "delivery_days", "grand_total", "net_total", "subtotal", "total_discount",
}
DATE_FIELDS = {"contract_date", "start_date", "end_date", "invoice_date", "document_date", "valid_until"}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split()).strip(" .,:;\t\n")


def parsed_date(text):
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            pass
    return None


def answer_matches(expected, actual, field):
    if normalize(expected) == normalize(actual):
        return True
    if field in DATE_FIELDS:
        left, right = parsed_date(expected), parsed_date(actual)
        return left is not None and left == right
    if field in NUMERIC_FIELDS:
        left, right = numeric_answer(expected), numeric_answer(actual)
        return left is not None and right is not None and left == right
    return False


def score(examples, predictions):
    by_id, duplicates = {}, set()
    for row in predictions:
        key = row["case_id"]
        if key in by_id:
            duplicates.add(key)
        by_id[key] = row
    counts = Counter()
    by_type = defaultdict(Counter)
    by_field = defaultdict(Counter)
    for example in examples:
        case_id = example["case_id"]
        expected = example["messages"][-1]["content"]
        row = by_id.get(case_id)
        correct = bool(row) and answer_matches(expected, row.get("output", ""), example["field"])
        group = example["document_type"]
        field = example["field"]
        counts["total"] += 1
        counts["correct"] += correct
        by_type[group]["total"] += 1
        by_type[group]["correct"] += correct
        by_field[field]["total"] += 1
        by_field[field]["correct"] += correct

    def rates(groups):
        return {key: {"correct": value["correct"], "total": value["total"],
                      "accuracy": value["correct"] / value["total"] if value["total"] else 0.0}
                for key, value in sorted(groups.items())}

    expected_ids = {row["case_id"] for row in examples}
    return {
        "benchmark": "TR-DocVQA-Synth structured-record QA validation",
        "dataset_revision": "1f1ee4ba172c85a461fcbb62d41ddb04831f9736",
        "examples": counts["total"],
        "exact_or_format_normalized_correct": counts["correct"],
        "accuracy": counts["correct"] / counts["total"] if counts["total"] else 0.0,
        "by_document_type": rates(by_type),
        "by_field": rates(by_field),
        "missing_predictions": sorted(expected_ids - set(by_id)),
        "duplicate_prediction_ids": sorted(duplicates),
        "extra_prediction_ids": sorted(set(by_id) - expected_ids),
        "human_review_required": True,
        "limitations": ["Synthetic structured JSON records; not OCR, layout, or real document evaluation.",
                         "Question templates are public and overlap across splits; not a blind test.",
                         "Exact/format-normalized matching does not assess helpfulness or semantic support."],
    }


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(load_jsonl(args.eval_data), load_jsonl(args.predictions))
    result["eval_data_sha256"] = hashlib.sha256(args.eval_data.read_bytes()).hexdigest()
    result["predictions_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    metadata = sorted({(row.get("model"), row.get("revision"), row.get("adapter_sha256"))
                       for row in load_jsonl(args.predictions)})
    result["model_metadata"] = [{"model": a, "revision": b, "adapter_sha256": c} for a, b, c in metadata]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in (
        "benchmark", "examples", "accuracy", "by_document_type", "human_review_required",
        "eval_data_sha256", "predictions_sha256", "model_metadata")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
