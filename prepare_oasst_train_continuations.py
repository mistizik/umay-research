#!/usr/bin/env python3
"""Build private English two-turn candidates from existing TRAIN trees only."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from plan_original_train_batch import git_directory
from prepare_umay10_chat_sft_candidate import (
    OASST_TREE_SHA256, candidate_record, normalize_messages, normalized_fingerprint, sha256, split_openassistant,
)

SOURCE = "openassistant_oasst1"


def replies(message, role):
    return sorted((node for node in message.get("replies", [])
                   if node.get("role") == role and node.get("lang") == "en"
                   and node.get("deleted") is False and node.get("review_result") is True
                   and (role != "assistant" or node.get("rank") == 0)
                   and isinstance(node.get("message_id"), str)),
                  key=lambda node: node["message_id"])


def continuation(tree, original):
    root = tree.get("prompt") or {}
    first = replies(root, "assistant")
    if not first or root.get("role") != "prompter" or root.get("lang") != "en":
        return None
    first = first[0]
    pair = normalize_messages([
        {"role": "user", "content": root.get("text")},
        {"role": "assistant", "content": first.get("text")},
    ], "en")
    if pair != original["messages"]:
        return None
    for user in replies(first, "prompter"):
        for assistant in replies(user, "assistant"):
            if split_openassistant(root, first) or split_openassistant(user, assistant):
                continue
            messages = normalize_messages(pair + [
                {"role": "user", "content": user.get("text")},
                {"role": "assistant", "content": assistant.get("text")},
            ], "en")
            if messages and not any(marker in turn["content"] for turn in messages
                                    for marker in ("[INST]", "[/INST]", "<|", "|>", "</s>")):
                return {**original, "messages": messages}
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--train-sha256", required=True)
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or args.output.is_symlink() or any(git_directory(path) for path in output.parents):
        parser.error("choose a new private output directory outside Git")
    if args.train.name != "train.jsonl" or sha256(args.train) != args.train_sha256:
        parser.error("expected the pinned TRAIN file")
    if sha256(args.trees) != OASST_TREE_SHA256:
        parser.error("OASST tree hash mismatch")
    with args.train.open(encoding="utf-8") as stream:
        original = {row["case_id"]: row for row in map(json.loads, stream) if row["source"] == SOURCE}
    if not original:
        parser.error("TRAIN file has no OASST1 rows")
    stats, pairs, seen = Counter(), [], set()
    with gzip.open(args.trees, "rt", encoding="utf-8") as stream:
        for tree in map(json.loads, stream):
            identity = candidate_record("en", SOURCE, tree["message_tree_id"], [])
            if identity["case_id"] not in original:
                continue
            if identity["split"] != "train":
                parser.error("TRAIN contains a tree assigned to a held-out split")
            stats["matching_trees"] += 1
            row = continuation(tree, original[identity["case_id"]])
            if row is None:
                continue
            signature = normalized_fingerprint(row["messages"])
            if signature not in seen:
                seen.add(signature)
                pairs.append(row)
    if not pairs or stats["matching_trees"] != len(original):
        parser.error("missing source trees or no usable continuations")
    raw = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                  for row in sorted(pairs, key=lambda row: row["case_id"])).encode()
    manifest = {"status": "pending_human_review_not_admitted", "scope": "train-only alternatives; replace, do not append",
                "parent_train_sha256": args.train_sha256, "trees_sha256": OASST_TREE_SHA256,
                "output_sha256": hashlib.sha256(raw).hexdigest(), "english_original_train_rows": len(original),
                "english_two_turn_candidates": len(pairs)}
    output.mkdir(mode=0o700)
    (output / "train-alternatives.jsonl").write_bytes(raw)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
