#!/usr/bin/env python3
"""Summarize a pinned bilingual SFT candidate without retaining message text."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


DATASET = "Neuratal/Akisame-v1.0-SFT"
REVISION = "f4c0ebe5e145939b5ba7d21b36f9548bab98b272"
CARD_COUNTS = {
    "agentic_react_cot": 5593,
    "turkish_gpt4_instruct": 3077,
    "huggingface_no_robots": 2000,
    "smoltalk_everyday": 1500,
    "akisame_identity": 320,
    "claude_fable_5.1": 5,
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_rows(rows):
    sources = defaultdict(Counter)
    roles = Counter()
    lengths = Counter()
    hashes = set()
    duplicate_rows = 0
    malformed_rows = 0
    for row in rows:
        source = row.get("source", "<missing>")
        conversation = row.get("conversations")
        if not isinstance(conversation, list):
            malformed_rows += 1
            continue
        stats = sources[source]
        stats["rows"] += 1
        lengths[len(conversation)] += 1
        roles.update(message.get("role", "<missing>") for message in conversation
                      if isinstance(message, dict))
        messages = [message for message in conversation if isinstance(message, dict)]
        has_system = any(message.get("role") == "system" for message in messages)
        has_tool = any(message.get("role") in ("tool", "function") or message.get("tool_calls")
                       for message in messages)
        has_think = any("<think>" in str(message.get("content", "")) for message in messages)
        stats["rows_with_system"] += has_system
        stats["rows_with_tool_activity"] += has_tool
        stats["rows_with_think_marker"] += has_think
        stats["rows_without_turkish_specific_characters"] += not any(
            character in "çğıöşüÇĞİÖŞÜ" for message in messages
            for character in str(message.get("content", "")))
        plain = (messages and len(messages) == len(conversation)
                 and all(message.get("role") in ("user", "assistant") for message in messages)
                 and not has_system and not has_tool and not has_think)
        stats["plain_chat_rows_no_system_tool_or_think"] += plain
        fingerprint = hashlib.sha256(json.dumps(
            conversation, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        duplicate_rows += fingerprint in hashes
        hashes.add(fingerprint)
    return {
        "rows": sum(stats["rows"] for stats in sources.values()),
        "malformed_rows": malformed_rows,
        "exact_duplicate_dialogue_rows": duplicate_rows,
        "role_counts": dict(sorted(roles.items())),
        "turn_count_distribution": {str(k): v for k, v in sorted(lengths.items())},
        "source_counts": {key: dict(sorted(value.items())) for key, value in sorted(sources.items())},
    }


def audit(path, card_path):
    path, card_path = Path(path), Path(card_path)
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            rows.append(json.loads(line))
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "source_file_sha256": file_sha256(path),
        "card_sha256": file_sha256(card_path),
        "card_reported_source_counts": CARD_COUNTS,
        "card_reported_source_count_sum": sum(CARD_COUNTS.values()),
        "observed": summarize_rows(rows),
        "language_marker_note": "Turkish-specific-character counts are a weak script/orthography signal, not language identification.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data, args.card)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": result["observed"]["rows"],
                      "card_reported_source_count_sum": result["card_reported_source_count_sum"],
                      "exact_duplicate_dialogue_rows": result["observed"]["exact_duplicate_dialogue_rows"],
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
