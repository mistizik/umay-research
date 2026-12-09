#!/usr/bin/env python3
"""Read-only review preparation for first-party TRAIN seed cohorts (never admission)."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_umay_episode_groups import (
    AuditError, ROW_KEYS, digest, normalized_fingerprint, unique_json,
    valid_id, valid_sha, validated_messages,
)

LIMIT = 8 * 1024 * 1024
DIMENSIONS = ("task_correctness", "instruction_following", "language_naturalness", "privacy_and_provenance")


def need(condition, reason):
    if not condition:
        raise AuditError(reason)


def pinned(path, sha, size=None):
    need(valid_sha(sha) and not path.is_symlink() and path.is_file(), "missing or unpinned input")
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    need(len(raw) <= LIMIT and (size is None or len(raw) == size) and digest(raw) == sha, "input digest or size mismatch")
    return raw


def candidate_key(value):
    # Authoring-only canonical view. Original bytes never change; the admission
    # audit requires a separate canonical export if this normalization is needed.
    need(isinstance(value, str) and value.isascii() and valid_id(value.lower()), "invalid opaque candidate identity")
    return value.lower()


def check(cohorts):
    langs, tasks = Counter(), Counter()
    seen, group_ids, scenario_ids, message_hashes, sources, authors = (set() for _ in range(6))
    receipts, multi, uppercase_rows = [], 0, 0
    for directory, expected in cohorts:
        root = Path(directory)
        need(not root.is_symlink(), "linked cohort directory")
        manifest = unique_json(pinned(root / "authoring-receipt.json", expected))
        need(isinstance(manifest, dict) and manifest.get("schema") == "mistizik/original-episode-seed-v1"
             and manifest.get("status") == "pending_human_review_not_admitted"
             and manifest.get("human_quality_review") == "pending" and manifest.get("quarantine") is True
             and manifest.get("permitted_role_if_reviewed") == "train_only"
             and manifest.get("publication_approval", False) is False, "not a pending TRAIN-only receipt")
        compact = "group_count" in manifest and "groups" not in manifest
        if compact:
            # Second author uses affirmative no-source declarations instead of an empty source list.
            need(manifest.get("authorship") == "AI-authored" and manifest.get("external_sources_used") is False
                 and manifest.get("private_records_used") is False and manifest.get("upstream_text_sources", []) == []
                 and manifest.get("private_user_records_used", False) is False, "invalid compact provenance")
        else:
            need(manifest.get("private_user_records_used") is False and manifest.get("upstream_text_sources") == []
                 and manifest.get("external_sources_used", False) is False and manifest.get("private_records_used", False) is False,
                 "invalid standard provenance")
        source, author = manifest.get("source_id"), manifest.get("authoring_cohort_id")
        need(valid_id(source) and valid_id(author) and source not in sources and author not in authors,
             "reused or invalid source/cohort")
        sources.add(source); authors.add(author); receipts.append(expected)
        files = manifest.get("files")
        need(isinstance(files, dict) and set(files) == {"train.jsonl", "candidate-rubrics.jsonl"}, "unexpected role/files")
        need(isinstance(files["train.jsonl"], dict) and (compact and "source_sha256" not in manifest or manifest.get("source_sha256") == files["train.jsonl"].get("sha256")),
             "source digest mismatch")
        def load(name):
            entry = files[name]
            need(isinstance(entry, dict) and type(entry.get("bytes")) is int, "invalid file descriptor")
            return [unique_json(line) for line in pinned(root / name, entry.get("sha256"), entry["bytes"]).splitlines()]
        rows, rubric_rows = load("train.jsonl"), load("candidate-rubrics.jsonl")
        rubric_ids = set()
        for r in rubric_rows:
            need(isinstance(r, dict) and candidate_key(r.get("episode_id")) not in rubric_ids
                 and isinstance(r.get("rubric"), str) and r["rubric"].strip() and r.get("review_status") == "pending",
                 "invalid pending rubric")
            rubric_ids.add(candidate_key(r["episode_id"]))
        local_langs, local_tasks = Counter(), Counter()
        local_ids = set()
        for r in rows:
            need(isinstance(r, dict) and ROW_KEYS <= r.keys() and r["split"] == "train"
                 and r["source_id"] == source and r["language"] in ("tr", "en"), "invalid train role/source/language")
            need(valid_id(r["task_family"]), "invalid task family")
            ids = tuple(candidate_key(r[k]) for k in ("episode_id", "group_id", "scenario_id"))
            uppercase_rows += any(r[k] != c for k, c in zip(("episode_id", "group_id", "scenario_id"), ids))
            # One original episode per scenario/group in this seed series; translations belong in the full audit.
            key = normalized_fingerprint(validated_messages(r["messages"]))
            for value, registry in ((ids[0], seen), (ids[1], group_ids), (ids[2], scenario_ids), (key, message_hashes)):
                need(value not in registry, "duplicate episode/group/scenario or normalized conversation")
                registry.add(value)
            local_ids.add(ids[0])
            local_langs[r["language"]] += 1; local_tasks[r["task_family"]] += 1
            multi += sum(m["role"] == "user" for m in r["messages"]) > 1
        need(local_ids and local_ids == rubric_ids and len(rows) == manifest.get("group_count" if compact else "groups") and
             dict(local_langs) == manifest.get("language_counts") and
             ((compact and "task_families" not in manifest) or dict(local_tasks) == manifest.get("task_families")),
             "receipt counts or rubric coverage mismatch")
        langs.update(local_langs); tasks.update(local_tasks)
    need(receipts, "no candidate cohort")
    return {"status": "review_ready_not_admitted", "groups": len(group_ids), "multiple_user_turns": multi,
            "language_counts": dict(langs), "task_family_counts": dict(tasks), "cohort_receipt_sha256": sorted(receipts),
            "rows_needing_canonical_id_export": uppercase_rows, "pending_rubrics": len(seen), "human_review_dimensions": DIMENSIONS,
            "next": "Per episode: reviewer checks reference against task-specific rubric on all four dimensions; pass, revise or exclude. Review rights and source claims separately. No admission, training, or held-out audit performed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", metavar=("PRIVATE_TRAIN_DIRECTORY", "RECEIPT_SHA256"), nargs=2, action="append", required=True)
    try:
        print(json.dumps(check(parser.parse_args().cohort), sort_keys=True, ensure_ascii=False))
    except (AuditError, OSError, TypeError, KeyError):
        parser.exit(2, "Candidate preflight rejected; check role, pinned hashes, shape or coverage.\n")


if __name__ == "__main__":
    main()
