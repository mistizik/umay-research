#!/usr/bin/env python3
"""Count language and review metadata in pinned OpenAssistant OASST1 ready files."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


DATASET = "OpenAssistant/oasst1"
REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
MESSAGE_FILE = "2023-04-12_oasst_ready.messages.jsonl.gz"
TREE_FILE = "2023-04-12_oasst_ready.trees.jsonl.gz"
EXPECTED_SHA256 = {
    MESSAGE_FILE: "286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c",
    TREE_FILE: "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(messages, trees):
    languages, roles, reviews, deleted = Counter(), Counter(), Counter(), Counter()
    language_role = Counter()
    language_trees = {}
    message_rows = 0
    for row in messages:
        message_rows += 1
        lang = row.get("lang", "<missing>")
        role = row.get("role", "<missing>")
        languages[lang] += 1
        roles[role] += 1
        language_role[(lang, role)] += 1
        reviews[str(row.get("review_result"))] += 1
        deleted[str(row.get("deleted"))] += 1
        if isinstance(row.get("message_tree_id"), str):
            language_trees.setdefault(lang, set()).add(row["message_tree_id"])

    tree_rows, prompt_languages = 0, Counter()
    for row in trees:
        tree_rows += 1
        prompt = row.get("prompt")
        prompt_languages[(prompt or {}).get("lang", "<missing>")] += 1
    return {
        "message_rows": message_rows,
        "tree_rows": tree_rows,
        "messages_by_language": dict(sorted(languages.items())),
        "messages_by_role": dict(sorted(roles.items())),
        "messages_by_language_and_role": {
            f"{lang}/{role}": count for (lang, role), count in sorted(language_role.items())
        },
        "unique_message_tree_ids_by_language": {
            lang: len(ids) for lang, ids in sorted(language_trees.items())
        },
        "review_result_counts": dict(sorted(reviews.items())),
        "deleted_flag_counts": dict(sorted(deleted.items())),
        "tree_prompt_languages": dict(sorted(prompt_languages.items())),
    }


def audit(source_dir):
    source_dir = Path(source_dir)
    hashes = {name: file_sha256(source_dir / name) for name in EXPECTED_SHA256}
    if hashes != EXPECTED_SHA256:
        raise ValueError("pinned OASST1 raw file SHA-256 mismatch")
    with gzip.open(source_dir / MESSAGE_FILE, "rt", encoding="utf-8") as stream:
        messages = (json.loads(line) for line in stream)
        # Materialization is modest for the pinned 89k-row set and enables shared tree counts.
        messages = list(messages)
    with gzip.open(source_dir / TREE_FILE, "rt", encoding="utf-8") as stream:
        trees = (json.loads(line) for line in stream)
        trees = list(trees)
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "license_claim": "Apache-2.0 in pinned Hub card; verify notice and dataset card before redistribution",
        "source_file_sha256": hashes,
        "observed": summarize(messages, trees),
        "decision": "not sufficient as the Turkish half of a bilingual Umay 1.0 chat set",
        "limitations": [
            "Language counts are message rows and tree IDs, not validated complete conversations or quality scores.",
            "The ready exports are not being used as train/validation splits; tree-to-split mapping is still needed before training.",
            "The Hub card lists Turkish among 35 languages, but this pinned ready export has only 37 Turkish-tagged messages across 9 trees.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"messages": result["observed"]["message_rows"],
                      "trees": result["observed"]["tree_rows"],
                      "turkish_messages": result["observed"]["messages_by_language"].get("tr", 0),
                      "turkish_trees": result["observed"]["unique_message_tree_ids_by_language"].get("tr", 0),
                      "english_messages": result["observed"]["messages_by_language"].get("en", 0)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
