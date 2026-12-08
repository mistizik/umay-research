#!/usr/bin/env python3
"""Privacy-preserving structure audit for one pinned Turkish tool-call SFT candidate."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from corpus import fetch
from domain_candidate_screen import api_url, offsets, viewer_json


DATASET = "atasoglu/turkish-function-calling-20k"
REVISION = "aff155df2ed8b92d013ec0bce0383b0c70cc61c4"


def decode_json(value):
    if isinstance(value, str):
        return json.loads(value)
    return value


def json_schema_issues(value, schema, path="args"):
    issues = []
    expected = schema.get("type") if isinstance(schema, dict) else None
    valid = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if expected in valid and not valid[expected](value):
        return ["type_mismatch"]
    if expected == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            issues.append("required_missing")
        if schema.get("additionalProperties") is False and any(key not in properties for key in value):
            issues.append("unknown_property")
        for key, child_schema in properties.items():
            if key in value:
                issues.extend(json_schema_issues(value[key], child_schema, f"{path}.{key}"))
    elif expected == "array" and isinstance(value, list) and isinstance(schema.get("items"), dict):
        for item in value:
            issues.extend(json_schema_issues(item, schema["items"], path))
    return issues


def summarize_rows(rows):
    metrics = Counter()
    call_counts = Counter()
    query_hashes = set()
    canonical = hashlib.sha256()
    for row in rows:
        canonical.update(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
        query = row.get("query")
        if isinstance(query, str) and query:
            query_hashes.add(hashlib.sha256(query.strip().encode()).hexdigest())
            if any(c in query for c in "çğıöşüÇĞİÖŞÜ"):
                metrics["queries_with_turkish_specific_characters"] += 1
        else:
            metrics["rows_missing_query"] += 1

        try:
            tools = decode_json(row.get("tools"))
        except (TypeError, ValueError):
            tools = None
            metrics["invalid_tools_json"] += 1
        definitions = {}
        tools_valid = isinstance(tools, list)
        if isinstance(tools, list):
            metrics["rows_with_tool_list"] += 1
            metrics["tool_definitions"] += len(tools)
            for item in tools:
                fn = item.get("function") if isinstance(item, dict) else None
                if isinstance(item, dict) and item.get("type") == "function" and isinstance(fn, dict) and isinstance(fn.get("name"), str) and isinstance(fn.get("parameters"), dict):
                    if fn["name"] in definitions:
                        metrics["duplicate_tool_names_in_row"] += 1
                    definitions.setdefault(fn["name"], fn["parameters"])
                else:
                    metrics["invalid_tool_definitions"] += 1
                    tools_valid = False
        else:
            metrics["invalid_tools_shape"] += 1

        try:
            answers = decode_json(row.get("answers"))
        except (TypeError, ValueError):
            answers = None
            metrics["invalid_answers_json"] += 1
        if isinstance(answers, list):
            metrics["rows_with_answer_list"] += 1
            call_counts[len(answers)] += 1
            if answers:
                metrics["rows_with_at_least_one_call"] += 1
            row_valid = tools_valid
            for item in answers:
                fn = item.get("function") if isinstance(item, dict) else None
                if not isinstance(item, dict) or item.get("type") != "function" or not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    metrics["invalid_call_shapes"] += 1
                    row_valid = False
                    continue
                name = fn["name"]
                if name not in definitions:
                    metrics["calls_without_matching_tool"] += 1
                    row_valid = False
                try:
                    arguments = decode_json(fn.get("arguments"))
                except (TypeError, ValueError):
                    arguments = None
                    metrics["invalid_arguments_json"] += 1
                    row_valid = False
                if not isinstance(arguments, dict):
                    metrics["arguments_not_object"] += 1
                    row_valid = False
                    continue
                if not arguments:
                    metrics["empty_argument_objects"] += 1
                if name in definitions:
                    schema = definitions[name]
                    issues = json_schema_issues(arguments, schema)
                    for issue in issues:
                        metrics[f"schema_{issue}"] += 1
                    if issues:
                        row_valid = False
            if row_valid:
                metrics["rows_with_all_calls_structurally_valid"] += 1
        else:
            metrics["invalid_answers_shape"] += 1

    count = len(rows)
    return {
        "rows_sampled": count,
        "unique_sampled_rows": len({hashlib.sha256(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest() for r in rows}),
        "unique_queries": len(query_hashes),
        "sampled_rows_sha256": canonical.hexdigest(),
        "metrics": dict(sorted(metrics.items())),
        "answer_call_count_distribution": {str(k): call_counts[k] for k in sorted(call_counts)},
        "limitations": [
            "Schema checks cover only declared JSON types, required fields, and additionalProperties=false.",
            "Automatic structure checks cannot determine whether a call is relevant to the query or whether the tool is safe/useful.",
            "Rows are sampled from the public Viewer; the endpoint does not pin the requested Hub revision.",
        ],
    }


def audit(output):
    metadata = fetch(f"https://huggingface.co/api/datasets/{DATASET}")
    before = metadata.get("sha", "")
    card = metadata.get("cardData") or {}
    if before != REVISION:
        raise RuntimeError(f"Hub revision changed; expected {REVISION}, got {before}")
    split_data = viewer_json(api_url("splits", dataset=DATASET))
    train = next((x for x in split_data.get("splits", []) if x.get("config") == "default" and x.get("split") == "train"), None)
    if not train:
        raise RuntimeError("pinned Dataset Viewer train split is unavailable")
    first = viewer_json(api_url("rows", dataset=DATASET, config="default", split="train", offset=0, length=1))
    total = first.get("num_rows_total")
    rows = []
    sampled_offsets = offsets(total)
    for offset in sampled_offsets:
        page = viewer_json(api_url("rows", dataset=DATASET, config="default", split="train", offset=offset, length=min(10, total-offset)))
        rows.extend(entry["row"] for entry in page.get("rows", []))
    after = fetch(f"https://huggingface.co/api/datasets/{DATASET}").get("sha", "")
    if after != REVISION:
        raise RuntimeError(f"Hub revision changed during sample; expected {REVISION}, got {after}")
    result = {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "dataset": DATASET,
        "dataset_url": f"https://huggingface.co/datasets/{DATASET}",
        "expected_revision": REVISION,
        "observed_revision_before": before,
        "observed_revision_after": after,
        "publisher_license_metadata": card.get("license"),
        "viewer_revision_pinned": False,
        "reported_train_rows": total,
        "sample_offsets": sampled_offsets,
        "sample": summarize_rows(rows),
        "decision": "candidate_for_narrow_tool-call SFT only; do not train yet",
        "not_approved_reasons": [
            "Card license and rights in any upstream/tool-definition material have not been independently adjudicated.",
            "A 60-row sample cannot establish semantic call correctness, safety, or whole-dataset quality.",
            "Tool-call relevance to accounting, document review, or government-office tasks was not validated.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path(__file__).parent / "reports"):
        raise ValueError("output must stay under reports/")
    result = audit(args.output)
    print(json.dumps({"output": str(args.output), "dataset": result["dataset"], "sample": result["sample"]["rows_sampled"], "metrics": result["sample"]["metrics"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
