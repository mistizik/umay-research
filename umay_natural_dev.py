#!/usr/bin/env python3
"""Prepare an offline, blinded human review of two Natural DEV24 prediction sets."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import SystemRandom
import subprocess

from audit_umay_episode_groups import digest, unique_json, valid_id, valid_sha
from generate_umay_chat_predictions import QWEN_4B_STOP_IDS
from run_umay_qwen_nf4_pair import checked_predictions, require_sha


MAX_NEW_TOKENS = 128


def indexed(raw, key="case_id"):
    result = {}
    for line in raw.splitlines():
        row = unique_json(line)
        if not isinstance(row, dict) or not valid_id(row.get(key)) or row[key] in result:
            raise ValueError("invalid or duplicate case identity")
        result[row[key]] = row
    return result


def load_dev(directory, expected_sha):
    receipt = (directory / "receipt.json").read_bytes()
    if digest(receipt) != expected_sha:
        raise ValueError("DEV receipt SHA-256 mismatch")
    metadata = unique_json(receipt)
    files = {}
    for name in ("dev_inputs.jsonl", "dev_gold.jsonl"):
        raw = (directory / name).read_bytes()
        rows = indexed(raw)
        if metadata["files"][name] != {"sha256": digest(raw), "rows": len(rows)}:
            raise ValueError("DEV file differs from the pinned receipt")
        files[name] = rows, digest(raw)
    cases, input_sha = files["dev_inputs.jsonl"]
    gold, gold_sha = files["dev_gold.jsonl"]
    if (cases.keys() != gold.keys() or
            Counter(row["language"] for row in cases.values()) != {"tr": 16, "en": 8}):
        raise ValueError("DEV cases, gold or expected language coverage do not match")
    for case_id, case in cases.items():
        messages = case["messages"]
        roles = [row["role"] for row in messages]
        if roles[:1] == ["system"]:
            roles = roles[1:]
        if (not roles or roles != (["user", "assistant"] * (len(roles) // 2) + ["user"])
                or any(not isinstance(row["content"], str) or not row["content"].strip()
                       for row in messages)):
            raise ValueError("DEV conversation must end with its evaluation prompt")
        criteria = gold[case_id]["criteria"]
        if not criteria or len({item["id"] for item in criteria}) != len(criteria):
            raise ValueError("empty or duplicate DEV criterion")
    return cases, gold, input_sha, gold_sha


def packets(cases, gold, base, adapted, input_sha, adapter_sha):
    if not valid_sha(adapter_sha):
        raise ValueError("expected the frozen adapter digest")
    if any(row.get("eos_token_ids") != QWEN_4B_STOP_IDS
           for rows in (base, adapted) for row in rows.values()):
        raise ValueError("predictions must stop on the pinned Qwen assistant end token")
    settings = [
        checked_predictions(list(rows.values()), cases, input_sha, sha, MAX_NEW_TOKENS)
        for rows, sha in ((base, None), (adapted, adapter_sha))
    ]
    if settings[0] != settings[1]:
        raise ValueError("model runtime or chat template differs between arms")
    review, mapping = [], {}
    order = ["base", "adapted"]
    rng = SystemRandom()
    for case_id, case in cases.items():
        rng.shuffle(order)
        mapping[case_id] = dict(zip(("A", "B"), order))
        replies = {"base": base[case_id]["output"], "adapted": adapted[case_id]["output"]}
        review.append({
            "case_id": case_id, "language": case["language"], "skill": case["skill"],
            "messages": case["messages"], "criteria": gold[case_id]["criteria"],
            "reference": gold[case_id]["reference"],
            "answers": {label: replies[arm] for label, arm in mapping[case_id].items()},
        })
    return review, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True, type=require_sha)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapted", type=Path)
    parser.add_argument("--adapter-sha256", type=require_sha)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        cases, gold, input_sha, gold_sha = load_dev(args.dev_dir, args.receipt_sha256)
        summary = {"cases": len(cases), "criteria": sum(len(row["criteria"]) for row in gold.values()),
                   "inputs_sha256": input_sha, "gold_sha256": gold_sha}
        run_args = (args.base, args.adapted, args.adapter_sha256, args.output_dir)
        if any(run_args):
            if not all(run_args):
                raise ValueError("packet generation requires both predictions, adapter SHA-256 and output directory")
            output = args.output_dir.resolve()
            if subprocess.run(["git", "-C", str(output.parent), "rev-parse", "--is-inside-work-tree"],
                              capture_output=True, check=False).stdout.strip() == b"true":
                raise ValueError("keep private review packets outside Git worktrees")
            base, adapted = args.base.read_bytes(), args.adapted.read_bytes()
            review, mapping = packets(cases, gold, indexed(base), indexed(adapted), input_sha,
                                      args.adapter_sha256)
            output.mkdir(mode=0o700)
            review_bytes = (json.dumps(review, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            (output / "review.json").write_bytes(review_bytes)
            key = {**summary, "receipt_sha256": args.receipt_sha256,
                   "base_predictions_sha256": digest(base), "adapted_predictions_sha256": digest(adapted),
                   "adapter_sha256": args.adapter_sha256, "review_sha256": digest(review_bytes),
                   "answers_by_case": mapping}
            (output / "answer-key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
