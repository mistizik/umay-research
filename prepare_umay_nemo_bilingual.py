#!/usr/bin/env python3
"""Prepare a private 12B SFT candidate with complete conversations up to 2048 tokens."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from plan_original_train_batch import git_directory


LIMIT = 2048


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"hash mismatch: {path.name}")
    return [json.loads(line) for line in raw.splitlines()]


def select(rows, replacements, encode):
    result, stats = [], Counter()
    for row in rows:
        alt = replacements.pop(row["case_id"], None)
        if alt is not None:
            first_turn = {**alt, "messages": alt["messages"][:-2]}
            if first_turn != row or alt["language"] != "en" or alt["source"] != "openassistant_oasst1":
                raise ValueError("continuation does not extend its original English training row")
            if encode(alt["messages"]) <= LIMIT:
                result.append(alt)
                stats["two_turn_replacements"] += 1
                continue
            stats["overlong_alternatives"] += 1
        if encode(row["messages"]) <= LIMIT:
            result.append(row)
        else:
            stats["overlong_originals_excluded"] += 1
    if replacements or not result:
        raise ValueError("unmatched alternatives or an empty split")
    return result, dict(stats)


def identify_rows(rows):
    counts = Counter(row["case_id"] for row in rows)
    result = []
    for row in rows:
        group_id = row["case_id"]
        if counts[group_id] > 1:
            content = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True).encode()
            row = {**row, "source_group_id": group_id,
                   "case_id": group_id + "-" + digest(content)[:20]}
        result.append(row)
    if len({row["case_id"] for row in result}) != len(result):
        raise ValueError("non-unique derived conversation IDs")
    return result, len(rows) - len(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--alternatives", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root, output = args.candidate, args.output.resolve()
    if output.exists() or args.output.is_symlink() or any(git_directory(path) for path in output.parents):
        p.error("choose a new private output directory outside Git")
    from transformers import AutoTokenizer
    from train_umay_12b_qlora import MODEL, MODEL_REVISION, encode_conversation

    base = (root / "manifest.json").read_bytes()
    alt = (args.alternatives / "manifest.json").read_bytes()
    source_manifest, alt_manifest = json.loads(base), json.loads(alt)
    source_files = source_manifest["outputs"]
    if source_files["train.jsonl"]["sha256"] != alt_manifest["parent_train_sha256"]:
        p.error("alternatives belong to another TRAIN dataset")
    alternatives = load(args.alternatives / "train-alternatives.jsonl", alt_manifest["output_sha256"])
    by_id = {row["case_id"]: row for row in alternatives}
    if len(by_id) != len(alternatives):
        p.error("duplicate continuation IDs")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, local_files_only=True)

    def encode(messages):
        encoding = encode_conversation(messages, tokenizer, None)
        if encoding is None or encoding[1].count(tokenizer.eos_token_id) != sum(
                row["role"] == "assistant" for row in messages):
            raise ValueError("assistant targets or end markers do not match the source turns")
        return len(encoding[0])

    manifest = {"status": "pending_human_review_not_admitted", "dataset": "mistizik/umay-bilingual-nemo-short",
                "revision": digest(b"nemo-bilingual-2048-v2\0" + base + alt), "candidate_manifest_sha256": digest(base),
                "alternatives_manifest_sha256": digest(alt), "dataset_license_claim": source_manifest["licenses_declared_upstream"],
                "source_revisions": source_manifest["source_revisions"], "tokenizer_model": MODEL,
                "tokenizer_revision": MODEL_REVISION, "max_length": LIMIT, "selected": {}, "selection": {}}
    result_files, group_ids = {}, set()
    for split, source_split in (("train", "train"), ("eval", "validation")):
        name = source_split + ".jsonl"
        rows = load(root / name, source_files[name]["sha256"])
        selected, stats = select(rows, by_id if split == "train" else {}, encode)
        split_groups = {row["case_id"] for row in selected}
        if group_ids & split_groups:
            p.error("original record group crosses splits")
        group_ids.update(split_groups)
        selected, collisions = identify_rows(selected)
        stats["extra_rows_sharing_original_group_id"] = collisions
        raw = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected).encode()
        result_files[split + ".jsonl"] = raw
        manifest["selected"].update({f"{split}_rows": len(selected), f"{split}_sha256": digest(raw)})
        manifest["selection"][split] = {"languages": dict(Counter(row["language"] for row in selected)), **stats}
    output.mkdir(mode=0o700)
    for filename, raw in result_files.items():
        (output / filename).write_bytes(raw)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
