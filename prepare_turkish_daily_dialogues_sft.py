#!/usr/bin/env python3
"""Verify and prepare the pinned Turkish Daily Dialogues SFT candidate."""

import argparse
import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


DATASET = "3nesdeniz/turkish-daily-dialogues-5k"
REVISION = "ed5f958a1e0d115c74f74e5cdde692ec80e594c0"
EXPECTED = {
    "train": (3950, "4e11cb6e311b355235a8b3174ecc3c6569d48e32f487bb199853035b7389047f"),
    "validation": (525, "3fbab155a66359f9bb32278cd0e638d5bea37a274ed06a1c24a4220c7bba5962"),
    "test": (525, "d3907c86283d894e45220501b6848e7cd0befc7a711fe62cbe8cad8533495ad2"),
}
EXPECTED_METADATA = {
    "SHA256SUMS": "8db1ebc8b5eb270c3bb326453710d716c175fc66ff7a0f271b534416c47935ce",
    "README.md": "50f287d98db64077372932982d9c227af840e853ede40b59998724244343be3f",
    "LICENSE": "dcbe9d3097e6133b741c26c33f23cd6ad8a38cedf57988b33e7b3898e7bf7727",
}
EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?90[\s().-]*)?(?:0[\s().-]*)?5\d{2}[\s().-]*\d{3}[\s().-]*\d{2}[\s().-]*\d{2}(?!\d)")
TCKN = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
NOTICE = (
    "Turkish Daily Dialogues 5K, by Enes Deniz, version 1.0.0. "
    "Dataset card declares CC BY 4.0. Source: https://huggingface.co/datasets/"
    "3nesdeniz/turkish-daily-dialogues-5k at revision " + REVISION + ". "
    "Attribution and the upstream LICENSE/README must accompany any redistribution. "
    "Synthetic AI-assisted scenarios; dialogue roles are generic alternating speakers, "
    "not correctness or preference labels."
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_conversation(messages):
    return "\0".join(
        " ".join(unicodedata.normalize("NFKC", message["content"]).casefold().split())
        for message in messages
    )


def validate_dialogue(row, split):
    if (not isinstance(row.get("conversation_id"), str) or not row["conversation_id"]
            or not isinstance(row.get("topic"), str) or not row["topic"]
            or row.get("formality") not in ("formal", "polite", "informal")):
        raise ValueError("invalid conversation identity or metadata")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) not in (4, 6, 8):
        raise ValueError("invalid dialogue length")
    if row.get("split") != split or row.get("turn_count") != len(messages):
        raise ValueError("split or turn_count metadata mismatch")
    for index, message in enumerate(messages):
        expected_role = "user" if index % 2 == 0 else "assistant"
        if (not isinstance(message, dict) or message.get("role") != expected_role
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()):
            raise ValueError("messages must alternate nonempty user/assistant turns")
    source = row.get("source", {})
    if (row.get("synthetic") is not True or source.get("type") != "synthetic"
            or source.get("external_sources") is not False):
        raise ValueError("synthetic provenance metadata mismatch")
    return hashlib.sha256(normalized_conversation(messages).encode("utf-8")).hexdigest()


def privacy_flags(messages):
    text = "\n".join(message["content"] for message in messages)
    return {
        "email": bool(EMAIL.search(text)),
        "tr_mobile": bool(PHONE.search(text)),
        "11_digit_id_pattern": bool(TCKN.search(text)),
    }


def prepare(source_dir, output_dir):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    rows_by_split, source_hashes = {}, {}
    for name, expected_hash in EXPECTED_METADATA.items():
        actual_hash = sha256(source_dir / name)
        if actual_hash != expected_hash:
            raise ValueError(f"pinned metadata hash mismatch for {name}: {actual_hash}")
        source_hashes[name] = actual_hash
    for split, (expected_rows, expected_hash) in EXPECTED.items():
        path = source_dir / "data" / f"{split}.jsonl"
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"pinned {split} hash mismatch: {actual_hash}")
        source_hashes[f"data/{split}.jsonl"] = actual_hash
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(rows) != expected_rows:
            raise ValueError(f"pinned {split} row count mismatch: {len(rows)}")
        rows_by_split[split] = rows

    ids, hashes, families = set(), defaultdict(set), defaultdict(set)
    topic_families = defaultdict(set)
    assistant_text = []
    flags = {name: Counter() for name in ("email", "tr_mobile", "11_digit_id_pattern")}
    split_stats, output_rows = {}, {}
    for split, rows in rows_by_split.items():
        output_rows[split] = []
        split_topics, split_turns, split_formality = Counter(), Counter(), Counter()
        accepted, quarantined = 0, 0
        for row in rows:
            if row.get("conversation_id") in ids:
                raise ValueError("duplicate conversation_id across splits")
            ids.add(row.get("conversation_id"))
            fingerprint = validate_dialogue(row, split)
            hashes[fingerprint].add(split)
            source = row["source"]
            families[(row["topic"], source["scenario_family"])].add(split)
            topic_families[row["topic"]].add(source["scenario_family"])
            for key, counter in (("topic", split_topics), ("turn_count", split_turns),
                                 ("formality", split_formality)):
                counter[row[key]] += 1
            responses = [message["content"] for message in row["messages"] if message["role"] == "assistant"]
            assistant_text.extend(len(value) for value in responses)
            pii = privacy_flags(row["messages"])
            for name, matched in pii.items():
                flags[name][split] += int(matched)
            if any(pii.values()):
                quarantined += 1
                continue
            accepted += 1
            output_rows[split].append({
                "case_id": row["conversation_id"],
                "topic": row["topic"],
                "formality": row["formality"],
                "turn_count": row["turn_count"],
                "messages": row["messages"],
            })
        split_stats[split] = {
            "source_rows": len(rows), "prepared_rows": accepted,
            "quarantined_pattern_rows": quarantined,
            "topics": dict(sorted(split_topics.items())),
            "turn_counts": {str(k): v for k, v in sorted(split_turns.items())},
            "formality": dict(sorted(split_formality.items())),
        }

    if any(len(values) != 35 for values in (split_stats[s]["topics"] for s in split_stats)):
        raise ValueError("each source split must cover all 35 published topics")
    if len(topic_families) != 35 or any(len(values) != 38 for values in topic_families.values()):
        raise ValueError("pinned topic/scenario-family counts differ from the source card")
    if any(len(splits) > 1 for splits in hashes.values()):
        raise ValueError("normalized full-dialogue overlap across splits")
    if any(len(splits) > 1 for splits in families.values()):
        raise ValueError("scenario family overlap across splits")
    if any(len(output_rows[split]) != split_stats[split]["source_rows"] for split in output_rows):
        raise ValueError("privacy-pattern rows require review before preparing this candidate")

    output_dir.mkdir(parents=True, exist_ok=False)
    output_hashes = {}
    for split, filename in (("train", "train.jsonl"), ("validation", "eval.jsonl"), ("test", "test.jsonl")):
        path = output_dir / filename
        with path.open("x", encoding="utf-8") as stream:
            for row in output_rows[split]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        output_hashes[filename] = {"rows": len(output_rows[split]), "sha256": sha256(path)}
    (output_dir / "DATASET-NOTICE.txt").write_text(NOTICE + "\n", encoding="utf-8")

    manifest = {
        "status": "prepared_synthetic_dialogue_sft_candidate_not_general_corpus",
        "dataset": DATASET, "revision": REVISION,
        "dataset_license_claim": "CC BY 4.0 on pinned dataset card; preserve attribution and upstream LICENSE",
        "task_scope": "Synthetic Turkish multi-turn daily-life dialogue SFT; not authentic conversation, factual QA, or high-stakes task training",
        "source_sha256": source_hashes,
        "selected": {
            "train_rows": len(output_rows["train"]), "eval_rows": len(output_rows["validation"]),
            "test_rows": len(output_rows["test"]),
            "train_sha256": output_hashes["train.jsonl"]["sha256"],
            "eval_sha256": output_hashes["eval.jsonl"]["sha256"],
            "test_sha256": output_hashes["test.jsonl"]["sha256"],
        },
        "outputs": output_hashes,
        "split_audit": split_stats,
        "privacy_pattern_rows_by_split": {name: dict(counts) for name, counts in flags.items()},
        "cross_split_exact_dialogue_overlap": 0,
        "cross_split_scenario_family_overlap": 0,
        "topic_scenario_family_counts": {topic: len(values) for topic, values in sorted(topic_families.items())},
        "assistant_message_characters": {
            "min": min(assistant_text), "median": statistics.median(assistant_text),
            "p95": sorted(assistant_text)[int(.95 * (len(assistant_text) - 1))], "max": max(assistant_text),
        },
        "limitations": [
            "All dialogue is synthetic and the scenario library was AI-assisted; fluency and naturalness need human review.",
            "The user/assistant role names label alternating speakers and do not establish assistant correctness, preference, or persona.",
            "Basic email/mobile/TCKN-pattern checks are incomplete and are not privacy clearance.",
            "This small daily-life dialogue candidate is not broad Turkish pretraining, public-service expertise, or a standalone Umay model.",
            "Use the upstream train split for training, validation for development, and test only once for final held-out evaluation.",
            "The CC BY 4.0 statement is publisher-declared; preserve attribution and notices and review rights before public release.",
        ],
        "attribution": NOTICE,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.source_dir, args.output)
    print(json.dumps({"output": str(args.output), "status": manifest["status"],
                      "selected": manifest["selected"],
                      "cross_split_exact_dialogue_overlap": manifest["cross_split_exact_dialogue_overlap"],
                      "cross_split_scenario_family_overlap": manifest["cross_split_scenario_family_overlap"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
