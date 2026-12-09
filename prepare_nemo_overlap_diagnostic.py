#!/usr/bin/env python3
"""Create a private validation diagnostic without training prompt matches."""

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_chat_dev_overlap import prompt_overlap, prompts
from audit_umay_episode_groups import canonical_prompt, digest
from plan_original_train_batch import git_directory
from prepare_umay_nemo_bilingual import load


def filtered(rows, classifiers):
    rejected, flags = set(), Counter()
    for row in rows:
        classify = classifiers[row["language"]]
        reasons = {classify(canonical_prompt(t["content"])) for t in row["messages"] if t["role"] == "user"}
        reasons.discard(None)
        if reasons:
            rejected.add(row.get("source_group_id", row["case_id"]))
            flags.update((row["language"], row["source"], reason) for reason in reasons)
    return [row for row in rows if row.get("source_group_id", row["case_id"]) not in rejected], flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or args.output.is_symlink() or any(git_directory(path) for path in output.parents):
        parser.error("choose a new private diagnostic directory outside Git")
    raw_manifest = (args.candidate / "manifest.json").read_bytes()
    m = json.loads(raw_manifest)
    if m.get("dataset") != "mistizik/umay-bilingual-nemo-short":
        parser.error("expected a prepared bilingual NeMo candidate")
    train = prompts(args.candidate / "train.jsonl", m["selected"]["train_sha256"])
    rows = load(args.candidate / "eval.jsonl", m["selected"]["eval_sha256"])
    keep, flags = filtered(rows, {lang: prompt_overlap(value) for lang, value in train.items()})
    before = Counter(row["language"] for row in rows)
    after = Counter(row["language"] for row in keep)
    if set(before) != set(after):
        parser.error("overlap filtering removed all samples in one language")
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in keep).encode()
    report = {"status": "development_only", "parent_manifest_sha256": digest(raw_manifest),
              "train_sha256": m["selected"]["train_sha256"], "parent_eval_sha256": m["selected"]["eval_sha256"],
              "eval_sha256": digest(payload), "original_by_language": before, "kept_by_language": after,
              "flagged_rows": {"/".join(key): n for key, n in sorted(flags.items())}}
    output.mkdir(mode=0o700)
    (output / "eval.jsonl").write_bytes(payload)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
