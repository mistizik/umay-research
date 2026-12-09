#!/usr/bin/env python3
"""Compare pinned TRAIN prompts with DEV input prompts without opening the answer key."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from audit_umay_episode_groups import canonical_prompt, unique_json, valid_sha


def prompts(path, expected_sha):
    if not valid_sha(expected_sha):
        raise ValueError("expected a full file SHA-256")
    hashed = hashlib.sha256()
    result = defaultdict(list)
    with path.open("rb") as stream:
        for line in stream:
            hashed.update(line)
            row = unique_json(line)
            lang = row["language"]
            if lang not in {"tr", "en"}:
                raise ValueError("expected Turkish or English prompts")
            turns = [canonical_prompt(turn["content"]) for turn in row["messages"] if turn["role"] == "user"]
            if not turns or not all(turns):
                raise ValueError("expected nonempty user text in every conversation")
            result[lang].extend(turns)
    if hashed.hexdigest() != expected_sha:
        raise ValueError("input hash mismatch")
    return result


def trigrams(prompt):
    words = re.findall(r"\w+", prompt)
    return set(zip(words, words[1:], words[2:]))


def prompt_overlap(train):
    exact = set(train)
    index, gram_sets = defaultdict(list), []
    for prompt in exact:
        grams = trigrams(prompt)
        if len(grams) >= 5:
            i = len(gram_sets)
            gram_sets.append(grams)
            for gram in grams:
                index[gram].append(i)
    def classify(prompt):
        if prompt in exact:
            return "exact"
        grams = trigrams(prompt)
        if len(grams) >= 5:
            candidates = {i for gram in grams for i in index.get(gram, [])}
            if any(len(grams & gram_sets[i]) / min(len(grams), len(gram_sets[i])) >= 0.8 for i in candidates):
                return "near"
        return None
    return classify


def compare(train, dev):
    counts = {"train_user_turns": len(train), "dev_user_turns": len(dev),
              "exact_dev_turns": 0, "near_dev_turns": 0, "too_short_for_near": 0}
    classify = prompt_overlap(train)
    for prompt in dev:
        reason = classify(prompt)
        if reason:
            counts[f"{reason}_dev_turns"] += 1
        counts["too_short_for_near"] += int(len(trigrams(prompt)) < 5)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--train-sha256", required=True)
    parser.add_argument("--dev-inputs", type=Path, required=True)
    parser.add_argument("--dev-sha256", required=True)
    args = parser.parse_args()
    if args.train_sha256 == args.dev_sha256:
        parser.error("train and DEV must use separate data")
    try:
        train = prompts(args.train, args.train_sha256)
        dev = prompts(args.dev_inputs, args.dev_sha256)
        if set(train) != {"tr", "en"} or set(dev) != {"tr", "en"}:
            raise ValueError("both inputs must contain both languages")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "train_sha256": args.train_sha256, "dev_inputs_sha256": args.dev_sha256,
        "method": "normalized exact match, or 80% containment of word trigrams with at least five on each side",
        "by_language": {lang: compare(train[lang], dev[lang]) for lang in ("tr", "en")},
    }))


if __name__ == "__main__":
    main()
