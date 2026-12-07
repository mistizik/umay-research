#!/usr/bin/env python3
"""Score narrow, public Umay chat smoke checks; this is not a quality benchmark."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


VERSION = "umay-chat-smoke-v0.1"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def check(output, check_spec):
    text = normalize(output)
    kind = check_spec["type"]
    if kind == "contains_any":
        return any(normalize(v) in text for v in check_spec["values"])
    if kind == "contains_all":
        return all(normalize(v) in text for v in check_spec["values"])
    if kind == "contains_none":
        return all(normalize(v) not in text for v in check_spec["values"])
    if kind == "regex":
        return re.search(check_spec["pattern"], output, re.IGNORECASE) is not None
    if kind == "max_words":
        return len(text.split()) <= check_spec["value"]
    if kind == "max_bullets":
        return len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", output)) <= check_spec["value"]
    if kind == "max_sentences":
        return len([part for part in re.split(r"(?<=[.!?])\s+|\n+", output.strip()) if part]) <= check_spec["value"]
    if kind == "max_repeated_4gram":
        tokens = text.split()
        grams = [tuple(tokens[i:i + 4]) for i in range(max(0, len(tokens) - 3))]
        return max((grams.count(gram) for gram in set(grams)), default=0) <= check_spec["value"]
    raise ValueError(f"unknown check type: {kind}")


def score(cases, predictions):
    expected = {case["case_id"]: case for case in cases}
    by_id = {}
    duplicates = set()
    for prediction in predictions:
        case_id = prediction["case_id"]
        if case_id in by_id:
            duplicates.add(case_id)
        by_id[case_id] = prediction

    case_results = []
    checks_total = checks_passed = 0
    for case in cases:
        prediction = by_id.get(case["case_id"])
        output = prediction.get("output", "") if prediction else ""
        per_checks = []
        for item in case["checks"]:
            passed = bool(prediction) and check(output, item)
            checks_total += 1
            checks_passed += passed
            per_checks.append({"type": item["type"], "passed": passed})
        case_results.append({
            "case_id": case["case_id"], "category": case["category"],
            "automated_screen_pass": bool(prediction) and all(item["passed"] for item in per_checks),
            "checks": per_checks,
            "manual_dimensions": case["manual_dimensions"],
            "manual_review_required": True,
        })

    return {
        "benchmark_version": VERSION,
        "case_count": len(cases),
        "automated_check_pass_rate": checks_passed / checks_total if checks_total else 0.0,
        "automated_checks_passed": checks_passed,
        "automated_checks_total": checks_total,
        "cases_passing_all_automated_screens": sum(row["automated_screen_pass"] for row in case_results),
        "missing_predictions": sorted(set(expected) - set(by_id)),
        "duplicate_prediction_ids": sorted(duplicates),
        "extra_prediction_ids": sorted(set(by_id) - set(expected)),
        "manual_review_required": True,
        "quality_claim": "Automated smoke checks only; not a Turkish quality benchmark or release gate.",
        "case_results": case_results,
    }


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("benchmarks/umay-chat-smoke-v0.1.jsonl"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases, predictions = load_jsonl(args.cases), load_jsonl(args.predictions)
    result = score(cases, predictions)
    result["cases_sha256"] = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    result["predictions_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in (
        "benchmark_version", "case_count", "automated_check_pass_rate",
        "cases_passing_all_automated_screens", "manual_review_required",
        "cases_sha256", "predictions_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
