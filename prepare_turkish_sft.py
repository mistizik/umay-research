#!/usr/bin/env python3
"""Audit a pinned Turkish chat JSONL source and create a small, deduplicated SFT pilot."""

import argparse
import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?90[\s().-]*)?(?:0[\s().-]*)?5\d{2}[\s().-]*\d{3}[\s().-]*\d{2}[\s().-]*\d{2}(?!\d)")
TCKN = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--train-limit", type=int, default=5000)
    ap.add_argument("--eval-limit", type=int, default=1000)
    ap.add_argument("--eval-percent", type=int, default=5)
    ap.add_argument("--expected-sha256")
    a = ap.parse_args()
    source_digest = hashlib.sha256()
    with a.source.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            source_digest.update(block)
    raw_hash = source_digest.hexdigest()
    if a.expected_sha256 and raw_hash != a.expected_sha256:
        raise SystemExit(f"source sha256 mismatch: {raw_hash}")

    seen_pairs, groups = set(), defaultdict(list)
    counts = Counter()
    user_chars, answer_chars, turkish_marked = [], [], 0
    with a.source.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            counts["source_rows"] += 1
            try:
                row = json.loads(line)
                messages = row["messages"]
                if len(messages) != 2 or [m.get("role") for m in messages] != ["user", "assistant"]:
                    counts["invalid_roles_or_turns"] += 1
                    continue
                user, assistant = (m.get("content") for m in messages)
                if not isinstance(user, str) or not isinstance(assistant, str) or not user.strip() or not assistant.strip():
                    counts["empty_or_invalid_content"] += 1
                    continue
            except (ValueError, KeyError, TypeError, AttributeError):
                counts["invalid_json_or_schema"] += 1
                continue

            user_n, answer_n = norm(user), norm(assistant)
            pair_key = digest(user_n + "\0" + answer_n)
            if pair_key in seen_pairs:
                counts["duplicate_pairs"] += 1
                continue
            seen_pairs.add(pair_key)

            combined = user + "\n" + assistant
            if EMAIL.search(combined):
                counts["email_pattern_rows"] += 1
                counts["quarantined_contact_rows"] += 1
                continue
            if PHONE.search(combined):
                counts["phone_pattern_rows"] += 1
                counts["quarantined_contact_rows"] += 1
                continue
            if TCKN.search(combined):
                counts["11_digit_id_pattern_rows"] += 1
                counts["quarantined_id_rows"] += 1
                continue

            if len(user.strip()) < 8 or len(assistant.strip()) < 40:
                counts["too_short"] += 1
                continue
            if len(user) > 12000 or len(assistant) > 12000:
                counts["too_long"] += 1
                continue

            counts["eligible_unique_pairs"] += 1
            user_chars.append(len(user))
            answer_chars.append(len(assistant))
            if any(ch in "çğıöşüÇĞİÖŞÜ" for ch in combined):
                turkish_marked += 1
            # Exclude the publisher's planning field; retain only the user request and final answer.
            clean = {"messages": [{"role": "user", "content": user.strip()}, {"role": "assistant", "content": assistant.strip()}]}
            groups[digest(user_n)].append((pair_key, clean))

    if not groups:
        raise SystemExit("No eligible records after screening")
    eval_groups = []
    train_groups = []
    for user_hash, rows in groups.items():
        (eval_groups if int(user_hash[:8], 16) % 100 < a.eval_percent else train_groups).append((user_hash, rows))
    eval_groups.sort(key=lambda x: x[0])
    train_groups.sort(key=lambda x: x[0])

    def select(group_list, limit):
        chosen = []
        for _, rows in group_list:
            if len(chosen) + len(rows) > limit and chosen:
                continue
            chosen.extend(item for _, item in rows)
            if len(chosen) >= limit:
                break
        return chosen

    train = select(train_groups, a.train_limit)
    evaluation = select(eval_groups, a.eval_limit)
    train_user_hashes = {digest(norm(r["messages"][0]["content"])) for r in train}
    eval_user_hashes = {digest(norm(r["messages"][0]["content"])) for r in evaluation}
    assert train and evaluation and train_user_hashes.isdisjoint(eval_user_hashes)

    a.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("eval.jsonl", evaluation)):
        with (a.output / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def stats(values):
        return {"min": min(values), "median": statistics.median(values), "p95": sorted(values)[int(.95 * (len(values) - 1))], "max": max(values)}

    report = {
        "dataset": "Uunan/turkish-knowledge-sft",
        "revision": "ee6e20f207a9ef9cadc10b00072c6ef2a02f9817",
        "publisher_license": "Apache-2.0 (dataset card claim; attribution/source notice retained)",
        "source_sha256": raw_hash,
        "source_bytes": a.source.stat().st_size,
        "method": "Full streaming JSONL schema scan; exact NFKC/casefold/whitespace pair dedup; basic email/mobile-phone/11-digit-ID-pattern quarantine; malformed, empty, very short and very long rows excluded; deterministic user-prompt-hash split; assistant planning/thinking field excluded.",
        "counts": dict(counts),
        "selected": {"train_rows": len(train), "eval_rows": len(evaluation), "train_user_groups": len(train_user_hashes), "eval_user_groups": len(eval_user_hashes), "train_sha256": hashlib.sha256((a.output / "train.jsonl").read_bytes()).hexdigest(), "eval_sha256": hashlib.sha256((a.output / "eval.jsonl").read_bytes()).hexdigest()},
        "text_diagnostics": {"turkish_diacritic_rows": turkish_marked, "user_characters": stats(user_chars), "assistant_characters": stats(answer_chars)},
        "limitations": ["Synthetic data; this automated screen cannot verify factual or linguistic correctness.", "Only exact normalized pair duplicates are removed; paraphrase leakage may remain.", "Contact-pattern checks are incomplete and can both miss data and flag benign examples.", "The selected deterministic sample and same-source eval do not establish real-world Turkish ability.", "A val loss improvement alone is not proof of better conversation quality."],
    }
    (a.output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_sha256": raw_hash, "counts": dict(counts), "selected": report["selected"], "text_diagnostics": report["text_diagnostics"], "report": str(a.output / "audit.json")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
