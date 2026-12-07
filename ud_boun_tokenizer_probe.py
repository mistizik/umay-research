#!/usr/bin/env python3
"""Compare fixed tokenizers on UD Turkish-BOUN's pinned official test split."""
import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path

DATASET = "UniversalDependencies/UD_Turkish-BOUN"
REVISION = "09521f40c90904df85524b8e0b43afba6e4c7823"
TEST_SHA256 = "c7f234f6a7c1b7025f8cab9025239286836e971b653fb1dd3f266a84ac74dbeb"


def misc_flags(value):
    return set() if value == "_" else set(value.split("|"))


def feature_names(value):
    if value == "_":
        return set()
    return {item.split("=", 1)[0] for item in value.split("|") if "=" in item}


def parse_sentence(block):
    text = None
    rows = []
    for line in block.splitlines():
        if line.startswith("# text = "):
            text = line[len("# text = "):]
        elif line and not line.startswith("#"):
            cols = line.split("\t")
            if len(cols) != 10:
                raise ValueError("expected ten CoNLL-U columns")
            rows.append(cols)
    if text is None:
        raise ValueError("sentence has no # text annotation")
    integer_rows, ranges = {}, {}
    for row in rows:
        row_id = row[0]
        if "-" in row_id:
            start, end = map(int, row_id.split("-", 1))
            ranges[start] = (end, row)
        elif "." not in row_id:
            integer_rows[int(row_id)] = row
    words, word_id = [], 1
    while word_id <= max(integer_rows, default=0):
        if word_id in ranges:
            end, mwt = ranges[word_id]
            components = [integer_rows[i] for i in range(word_id, end + 1) if i in integer_rows]
            features = set().union(*(feature_names(row[5]) for row in components))
            words.append({"form": mwt[1], "features": features, "is_multiword_token": True,
                          "no_space_after": "SpaceAfter=No" in misc_flags(mwt[9])})
            word_id = end + 1
        elif word_id in integer_rows:
            row = integer_rows[word_id]
            words.append({"form": row[1], "features": feature_names(row[5]), "is_multiword_token": False,
                          "no_space_after": "SpaceAfter=No" in misc_flags(row[9])})
            word_id += 1
        else:
            word_id += 1
    reconstructed = ""
    for index, word in enumerate(words):
        if index and not words[index - 1]["no_space_after"]:
            reconstructed += " "
        reconstructed += word["form"]
    if reconstructed != text:
        raise ValueError("surface words do not reconstruct the annotated sentence text")
    return text, words


def sentences(path):
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        if block.strip():
            yield parse_sentence(block)


def percentile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(0, math.ceil(len(ordered) * p / 100) - 1)]


def bucket(feature_count):
    return str(feature_count) if feature_count < 3 else "3+"


def metric(totals, numerator, denominator):
    bottom = totals[denominator]
    return totals[numerator] / bottom if bottom else None


def paired_sentence_bootstrap(records, baseline, candidate, numerator, denominator, seed, iterations=2000):
    count = len(records[baseline])
    if count == 0 or len(records[candidate]) != count:
        raise ValueError("paired bootstrap requires aligned non-empty sentence records")
    def ratio(sample, name):
        top = sum(records[name][i][numerator] for i in sample)
        bottom = sum(records[name][i][denominator] for i in sample)
        if not bottom:
            return None
        return top / bottom
    point = ratio(list(range(count)), candidate) - ratio(list(range(count)), baseline)
    rng, differences = random.Random(seed), []
    for _ in range(iterations):
        sample = [rng.randrange(count) for _ in range(count)]
        a, b = ratio(sample, baseline), ratio(sample, candidate)
        if a is not None and b is not None:
            differences.append(b - a)
    differences.sort()
    return {"candidate_minus_baseline": point,
            "bootstrap_95_interval": [differences[int((len(differences)-1)*.025)], differences[int((len(differences)-1)*.975)]],
            "bootstrap_iterations": len(differences), "paired_sentence_clusters": count}


def evaluate(tokenizer, path):
    by_sentence, buckets = [], collections.defaultdict(lambda: collections.defaultdict(list))
    word_lengths, total = [], {"tokens": 0, "bytes": 0, "words": 0, "split_words": 0,
                              "multiword_tokens": 0, "roundtrip_failures": 0, "unknown_tokens": 0}
    unknown_id = tokenizer.token_to_id("[UNK]")
    sentences_seen = 0
    for _, words in sentences(path):
        sentences_seen += 1
        sentence_totals = {key: 0 for key in ("tokens", "bytes", "words", "split_words")}
        for word in words:
            form = word["form"]
            encoded = tokenizer.encode(form, add_special_tokens=False)
            n_tokens, n_bytes = len(encoded.ids), len(form.encode("utf-8"))
            failures = tokenizer.decode(encoded.ids, skip_special_tokens=False) != form
            if failures:
                total["roundtrip_failures"] += 1
            if unknown_id is not None:
                total["unknown_tokens"] += sum(token == unknown_id for token in encoded.ids)
            feature_bucket = bucket(len(word["features"]))
            buckets[feature_bucket]["tokens"].append(n_tokens)
            buckets[feature_bucket]["bytes"].append(n_bytes)
            buckets[feature_bucket]["split_words"].append(int(n_tokens > 1))
            buckets[feature_bucket]["words"].append(1)
            sentence_totals["tokens"] += n_tokens
            sentence_totals["bytes"] += n_bytes
            sentence_totals["words"] += 1
            sentence_totals["split_words"] += int(n_tokens > 1)
            total["tokens"] += n_tokens
            total["bytes"] += n_bytes
            total["words"] += 1
            total["split_words"] += int(n_tokens > 1)
            total["multiword_tokens"] += int(word["is_multiword_token"])
            word_lengths.append(n_tokens)
        by_sentence.append(sentence_totals)
    summarized = {"sentences": sentences_seen, "orthographic_words": total["words"],
                  "tokens": total["tokens"], "utf8_bytes": total["bytes"],
                  "tokens_per_utf8_byte": metric(total, "tokens", "bytes"),
                  "tokens_per_word": metric(total, "tokens", "words"),
                  "word_split_rate": metric(total, "split_words", "words"),
                  "multiword_token_count": total["multiword_tokens"],
                  "tokens_per_word_p50": percentile(word_lengths, 50),
                  "tokens_per_word_p95": percentile(word_lengths, 95),
                  "roundtrip_failures": total["roundtrip_failures"],
                  "unknown_tokens": total["unknown_tokens"] if unknown_id is not None else None,
                  "feature_count_buckets": {key: {
                      "words": len(values["words"]),
                      "tokens_per_utf8_byte": sum(values["tokens"]) / sum(values["bytes"]),
                      "tokens_per_word": sum(values["tokens"]) / len(values["words"]),
                      "word_split_rate": sum(values["split_words"]) / len(values["words"]),
                  } for key, values in sorted(buckets.items())}}
    return summarized, by_sentence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True, help="Pinned tr_boun-ud-test.conllu")
    parser.add_argument("--tokenizers", type=Path, default=Path("data/tokenizer-repro-20261207"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import tokenizers
    from tokenizers import Tokenizer

    test_hash = hashlib.sha256(args.test.read_bytes()).hexdigest()
    if test_hash != TEST_SHA256:
        raise ValueError("BOUN test file does not match the pinned revision")
    report = {"dataset": DATASET, "revision": REVISION, "split": "test",
              "license": "CC BY-SA 4.0; dataset text is not included in this report",
              "test_file": args.test.name, "test_file_sha256": test_hash,
              "tokenizers_version": tokenizers.__version__,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "interpretation": "Independent-source tokenizer efficiency diagnostic on official held-out sentences; UD FEATS are feature labels, not gold morpheme boundaries or model quality.",
              "tokenizers": {}}
    sentence_rows = {}
    for name in ("bpe", "wordpiece", "unigram"):
        path = args.tokenizers / f"{name}.json"
        tokenizer = Tokenizer.from_file(str(path))
        result, per_sentence = evaluate(tokenizer, args.test)
        report["tokenizers"][name] = {"tokenizer_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                      "results": result}
        sentence_rows[name] = per_sentence
    report["paired_bootstrap_vs_bpe"] = {}
    for candidate, seed in (("wordpiece", 42), ("unigram", 43)):
        report["paired_bootstrap_vs_bpe"][candidate] = {
            "tokens_per_utf8_byte": paired_sentence_bootstrap(sentence_rows, "bpe", candidate, "tokens", "bytes", seed),
            "word_split_rate": paired_sentence_bootstrap(sentence_rows, "bpe", candidate, "split_words", "words", seed + 1),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
