#!/usr/bin/env python3
"""Materialize one private, pending TRAIN72 pilot using only its TRAIN source."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from audit_umay_episode_groups import (
    AuditError, ROW_KEYS, digest, normalized_fingerprint, unique_json, valid_id, validated_messages,
)
from plan_original_train_batch import git_directory
from preflight_umay_train_candidates import need, pinned


SOURCE_SCHEMA = "mistizik/private-natural-train72-review-v1"
PILOT_SCHEMA = "mistizik/natural72-pilot-v1"
STATUS = "pending_scope_approval_not_admitted"
MODEL = "Qwen/Qwen3.5-4B-Base"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
LIMITS = {"max_steps": 24, "max_length": 384, "train_limit": 24, "eval_limit": 8,
          "eval_examples": 8, "loss_chunk_tokens": 16, "allocator_cap_mib": 6144}
QUOTAS = {
    "train": {("tr", 2): 11, ("tr", 4): 5, ("en", 2): 5, ("en", 4): 3},
    "monitor": {("tr", 2): 3, ("tr", 4): 1, ("en", 2): 3, ("en", 4): 1},
}


def input_bytes(source, files, name):
    entry = files.get(name)
    need(isinstance(entry, dict) and type(entry.get("bytes")) is int, "invalid source file descriptor")
    return pinned(source / name, entry.get("sha256"), entry["bytes"])


def load_source(source, manifest_sha):
    need(source.resolve(strict=True) == source and source.is_dir(), "source directory must be canonical")
    manifest = unique_json(pinned(source / "manifest.json", manifest_sha))
    need(isinstance(manifest, dict) and manifest.get("schema") == SOURCE_SCHEMA
         and manifest.get("cohort_role") == "TRAIN_ONLY"
         and manifest.get("status") == "pending_human_review_not_admitted"
         and manifest.get("human_quality_review") == "pending"
         and manifest.get("training_permission") is False and manifest.get("publication_permission") is False,
         "source is not a pending TRAIN-only review bundle")
    files = manifest.get("files")
    need(isinstance(files, dict), "missing source file descriptors")
    train = input_bytes(source, files, "train.jsonl")
    queue = input_bytes(source, files, "review-queue.jsonl")
    rows, raw_rows = {}, {}
    identities = {key: set() for key in ("episode_id", "group_id", "scenario_id", "conversation")}
    for raw in train.splitlines(keepends=True):
        row = unique_json(raw)
        need(isinstance(row, dict) and set(row) == ROW_KEYS and row["split"] == "train" and raw.endswith(b"\n")
             and row["language"] in ("tr", "en") and all(valid_id(row[key]) for key in ROW_KEYS - {"language", "messages", "split"}),
             "invalid source TRAIN row")
        messages = validated_messages(row["messages"])
        need(len(messages) in (2, 4) and messages[0]["role"] == "user"
             and not any(marker in turn["content"].casefold() for turn in messages
                         for marker in ("<|", "|>", "<think", "</think")), "unsupported source conversation")
        for key, seen in identities.items():
            value = normalized_fingerprint(messages) if key == "conversation" else row[key]
            need(value not in seen, "duplicate source episode, group, scenario or conversation")
            seen.add(value)
        rows[row["episode_id"]] = row
        raw_rows[row["episode_id"]] = raw
    need(Counter(row["language"] for row in rows.values()) == {"tr": 48, "en": 24}, "expected 72 source rows")

    review_ids = []
    for raw in queue.splitlines():
        entry = unique_json(raw)
        need(isinstance(entry, dict) and valid_id(entry.get("episode_id")), "invalid source review entry")
        key = entry["episode_id"]
        need(key in rows and entry.get("messages") == rows[key]["messages"], "review entry differs from source row")
        review_ids.append(key)
    need(len(review_ids) == len(set(review_ids)) == 12, "expected 12 distinct source review entries")
    return rows, raw_rows, review_ids, digest(train)


def choose(rows, review_ids):
    # Keep the existing review sample in TRAIN and reserve MONITOR from the unused rows.
    selected = {"train": list(review_ids), "monitor": []}
    used = set(review_ids)
    order = sorted(rows, key=lambda key: digest(f"{PILOT_SCHEMA}/{key}".encode()))
    for split, quotas in QUOTAS.items():
        current = Counter((rows[key]["language"], len(rows[key]["messages"])) for key in selected[split])
        for bucket, count in quotas.items():
            remaining = count - current[bucket]
            need(remaining >= 0, "existing review queue exceeds a selection quota")
            choices = [key for key in order if key not in used
                       and (rows[key]["language"], len(rows[key]["messages"])) == bucket][:remaining]
            need(len(choices) == remaining, "source does not fill a selection quota")
            selected[split].extend(choices)
            used.update(choices)
    return selected


def materialize(source, manifest_sha, output):
    parent = output.parent.resolve(strict=True)
    need(output.is_absolute() and parent == output.parent and output.name not in {"", ".", ".."}
         and not any("quarantine" in part.casefold() for part in output.parts)
         and not any(git_directory(path) for path in (parent, *parent.parents)),
         "pilot output must be canonical and outside Git and quarantine")
    owner = parent.stat()
    need(owner.st_uid == os.getuid() and not owner.st_mode & 0o022, "output parent must be owner-controlled")
    rows, raw_rows, review_ids, train_sha = load_source(source, manifest_sha)
    selected = choose(rows, review_ids)
    files = {split + ".jsonl": b"".join(raw_rows[key] for key in keys) for split, keys in selected.items()}
    files["human_review.jsonl"] = b"".join((json.dumps({"episode_id": key}) + "\n").encode() for key in review_ids)
    manifest = {
        "schema": PILOT_SCHEMA, "status": STATUS, "model": MODEL, "model_revision": REVISION,
        "source_manifest_sha256": manifest_sha, "source_train_sha256": train_sha, "limits": LIMITS,
        "outputs": {name: {"bytes": len(raw), "sha256": digest(raw)} for name, raw in files.items()},
        "selection": {"source_role": "train_only", "train_count": len(selected["train"]),
                      "monitor_count": len(selected["monitor"]), "train_ids": selected["train"],
                      "monitor_ids": selected["monitor"], "review_sample_ids": review_ids},
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    files["manifest.json"] = manifest_bytes
    output.mkdir(mode=0o700, exist_ok=False)
    created = []
    try:
        for name, raw in files.items():
            path = output / name
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                created.append(path)
                stream.write(raw)
    except OSError:
        for path in created:
            path.unlink()
        output.rmdir()
        raise
    return {"status": STATUS, "manifest_sha256": digest(manifest_bytes),
            "train_count": len(selected["train"]), "monitor_count": len(selected["monitor"]),
            "review_count": len(review_ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = materialize(args.source_dir, args.source_manifest_sha256, args.output_dir)
    except AuditError as error:
        parser.exit(2, f"TRAIN72 pilot preparation rejected: {error}.\n")
    except (OSError, RuntimeError):
        parser.exit(2, "Could not read pinned input or create a new private output directory.\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
