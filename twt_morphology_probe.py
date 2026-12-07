#!/usr/bin/env python3
"""Measure tokenizer alignment with TWT inflectional-group boundaries."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def words(conllu):
    """Yield (surface, gold internal character boundaries, lemma) per surface word."""
    for block in conllu.strip().split("\n\n"):
        forms, lemmas, boundaries = [], [], []
        for line in block.splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 10 or "-" in cols[0] or "." in cols[0]:
                continue
            form = cols[1]
            forms.append(form)
            lemmas.append(cols[2])
            misc = cols[9].split("|")
            if "SpaceAfter=No" in misc:
                boundaries.append(sum(map(len, forms)))
            else:
                surface = "".join(forms)
                lemma = next((value for value in lemmas if value != "_"), None)
                yield surface, tuple(boundaries), lemma
                forms, lemmas, boundaries = [], [], []
        if forms:
            lemma = next((value for value in lemmas if value != "_"), None)
            yield "".join(forms), tuple(boundaries), lemma


def split_for(sentence_index):
    if sentence_index % 10 == 8:
        return "dev"
    if sentence_index % 10 == 9:
        return "test"
    return "train"


def lemma_group(lemma):
    """Stable 20% lexical holdout; the same annotated lemma always shares a group."""
    if not lemma or lemma == "_":
        raise ValueError("lemma-group assignment needs an annotated lemma")
    bucket = int.from_bytes(hashlib.sha256(lemma.encode("utf-8")).digest()[:8], "big") % 5
    return "holdout" if bucket == 0 else "reference"


def paired_sentence_bootstrap(records, baseline, candidate, numerator, denominator, iterations=2000, seed=42):
    """Paired cluster bootstrap for a ratio metric, resampling dev sentences."""
    shared = sorted(set(records[baseline]) & set(records[candidate]))
    if not shared or iterations < 1:
        raise ValueError("paired bootstrap needs shared sentence clusters and positive iterations")

    def score(items, sampled):
        top = sum(items[key][numerator] for key in sampled)
        bottom = sum(items[key][denominator] for key in sampled)
        return top / bottom if bottom else None

    point_a = score(records[baseline], shared)
    point_b = score(records[candidate], shared)
    if point_a is None or point_b is None:
        raise ValueError("paired bootstrap metric has a zero denominator")
    rng = random.Random(seed)
    differences = []
    for _ in range(iterations):
        sampled = [rng.choice(shared) for _ in shared]
        a, b = score(records[baseline], sampled), score(records[candidate], sampled)
        if a is not None and b is not None:
            differences.append(b - a)
    differences.sort()
    return {
        "baseline": baseline,
        "candidate": candidate,
        "difference_candidate_minus_baseline": point_b - point_a,
        "bootstrap_95_interval": [differences[int((len(differences) - 1) * .025)], differences[int((len(differences) - 1) * .975)]],
        "bootstrap_iterations": len(differences),
        "paired_dev_sentence_clusters": len(shared),
    }


def evaluate(tokenizer, paths, include_official_test=False):
    rows = {"web": [], "wiki": []}
    sentence_metrics = {"web": {}, "wiki": {}}
    test_sentence_metrics = {"web": {}, "wiki": {}}
    lemmas = {"web": {"train": set(), "dev": set(), "test": set()}, "wiki": {"train": set(), "dev": set(), "test": set()}}
    validated_sentences = {"web": 0, "wiki": 0}
    for source, path in paths.items():
        sentence_index = 0
        for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
            if not block.strip():
                continue
            split = split_for(sentence_index)
            sentence_index += 1
            if split == "test" and not include_official_test:
                continue
            parsed_words = list(words(block))
            expected_text = next((line[len("# text = "):] for line in block.splitlines() if line.startswith("# text = ")), None)
            if expected_text is None or " ".join(surface for surface, _, _ in parsed_words) != expected_text:
                raise ValueError(f"{source} sentence {sentence_index - 1} does not reconstruct its annotated text")
            validated_sentences[source] += 1
            if split in ("dev", "test"):
                metrics = sentence_metrics if split == "dev" else test_sentence_metrics
                metrics[source][sentence_index] = {"gold": 0, "pred": 0, "aligned": 0}
            for surface, gold, lemma in parsed_words:
                if lemma:
                    lemmas[source][split].add(lemma)
                if not gold:
                    continue
                encoded = tokenizer.encode(surface, add_special_tokens=False)
                offsets = [end for start, end in encoded.offsets if end < len(surface)]
                boundaries = set(offsets)
                rows[source].append({"split": split, "sentence": sentence_index, "lemma": lemma, "surface": surface, "gold": set(gold), "pred": boundaries, "tokens": len(encoded.ids), "roundtrip": tokenizer.decode(encoded.ids, skip_special_tokens=False) == surface})
                if split in ("dev", "test"):
                    metrics = sentence_metrics if split == "dev" else test_sentence_metrics
                    counts = metrics[source][sentence_index]
                    counts["gold"] += len(gold)
                    counts["pred"] += len(boundaries)
                    counts["aligned"] += len(set(gold) & boundaries)
    train_lemmas = set().union(*(lemmas[source]["train"] for source in rows))
    output = {}
    holdout = {}
    lemma_holdout_counts = {}
    for source, items in rows.items():
        output[source] = {}
        eligible = [r for r in items if r["lemma"] and r["split"] in ("train", "dev")]
        lemma_holdout_counts[source] = {}
        for row in eligible:
            if lemma_group(row["lemma"]) == "holdout":
                values = lemma_holdout_counts[source].setdefault(row["lemma"], {"gold": 0, "pred": 0, "aligned": 0})
                values["gold"] += len(row["gold"])
                values["pred"] += len(row["pred"])
                values["aligned"] += len(row["gold"] & row["pred"])
        reference_lemmas = {r["lemma"] for r in eligible if lemma_group(r["lemma"]) == "reference"}
        all_lemmas = reference_lemmas | set(lemma_holdout_counts[source])
        holdout[source] = {
            "train_lemmas_all_sources": len(train_lemmas),
            "dev_lemmas": len(lemmas[source]["dev"]),
            "dev_lemmas_unseen_in_any_train_source": len(lemmas[source]["dev"] - train_lemmas),
            "official_test_lemmas": len(lemmas[source]["test"]),
            "official_test_lemmas_unseen_in_any_train_source": len(lemmas[source]["test"] - train_lemmas),
            "official_test_sentence_clusters": len(test_sentence_metrics[source]),
            "lemma_group_split": {
                "rule": "SHA-256(UTF-8 lemma) first 8 bytes modulo 5; bucket 0 is holdout",
                "official_test_sentences_in_lemma_group_split": 0,
                "reference_lemmas": len(reference_lemmas),
                "heldout_lemmas": len(lemma_holdout_counts[source]),
                "disjoint_lemma_groups": not bool(reference_lemmas & set(lemma_holdout_counts[source])),
                "eligible_lemmas": len(all_lemmas),
            },
        }
        splits = ("train", "dev", "dev_lemma_unseen", "lemma_group_holdout")
        if include_official_test:
            splits += ("test",)
        for split in splits:
            if split == "dev_lemma_unseen":
                selected = [r for r in items if r["split"] == "dev" and r["lemma"] and r["lemma"] not in train_lemmas]
                holdout[source]["dev_morph_words_with_lemma_unseen_in_any_train_source"] = len(selected)
            elif split == "lemma_group_holdout":
                selected = [r for r in eligible if lemma_group(r["lemma"]) == "holdout"]
            else:
                selected = [r for r in items if r["split"] == split]
            gold_n = sum(len(r["gold"]) for r in selected)
            pred_n = sum(len(r["pred"]) for r in selected)
            aligned = sum(len(r["gold"] & r["pred"]) for r in selected)
            output[source][split] = {
                "word_instances_with_internal_morph_boundaries": len(selected),
                "gold_morph_boundaries": gold_n,
                "token_boundaries_inside_surface_words": pred_n,
                "exactly_aligned_boundaries": aligned,
                "morph_boundary_recall": aligned / gold_n if gold_n else None,
                "token_boundary_precision": aligned / pred_n if pred_n else None,
                "tokens": sum(r["tokens"] for r in selected),
                "roundtrip_failures": sum(not r["roundtrip"] for r in selected),
            }
    return output, validated_sentences, holdout, sentence_metrics, lemma_holdout_counts, test_sentence_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--treebank", type=Path, default=Path("data/turkish-treebanks-40838e5cbe3f2882d4e768a3d782e6219e50b52a/data"))
    parser.add_argument("--tokenizers", type=Path, default=Path("data/tokenizer-repro-20261207"))
    parser.add_argument("--output", type=Path, default=Path("reports/twt-morphology-20261207.json"))
    parser.add_argument("--score-official-test", action="store_true",
                        help="Score the previously untouched official test sentences once; do not use them for tuning")
    args = parser.parse_args()
    import tokenizers
    from tokenizers import Tokenizer

    paths = {key: args.treebank / f"{key}.conllu" for key in ("web", "wiki")}
    report = {"dataset": "Google Research Turkish Web Treebank", "revision": "40838e5cbe3f2882d4e768a3d782e6219e50b52a", "tokenizers_version": tokenizers.__version__, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "split_rule": "per file, sentence index mod 10: 0-7 train, 8 dev, 9 test", "official_test_scored": args.score_official_test, "metric_limit": "Morphological-boundary alignment proxy; not downstream language-model quality.", "lemma_holdout": "Secondary dev-only slice excludes lemmas seen in any source's official train sentences; the separate hash-group diagnostic uses train+dev only; neither is a model-quality score.", "files": {k: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for k, p in paths.items()}, "tokenizers": {}}
    dev_sentence_counts = {}
    lemma_holdout_counts = {}
    test_sentence_counts = {}
    for name in ("bpe", "wordpiece", "unigram"):
        path = args.tokenizers / f"{name}.json"
        tokenizer = Tokenizer.from_file(str(path))
        results, validated, holdout, sentence_metrics, lemma_metrics, test_metrics = evaluate(tokenizer, paths, args.score_official_test)
        report["annotation_reconstruction_validated_sentences"] = validated
        report["tokenizers"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "results": results, "lemma_holdout": holdout}
        dev_sentence_counts[name] = sentence_metrics
        lemma_holdout_counts[name] = lemma_metrics
        test_sentence_counts[name] = test_metrics
    report["paired_dev_sentence_bootstrap_vs_bpe"] = {}
    for source in paths:
        report["paired_dev_sentence_bootstrap_vs_bpe"][source] = {}
        for candidate in ("wordpiece", "unigram"):
            report["paired_dev_sentence_bootstrap_vs_bpe"][source][candidate] = {
                "morph_boundary_recall": paired_sentence_bootstrap(
                    {name: dev_sentence_counts[name][source] for name in ("bpe", candidate)},
                    "bpe", candidate, "aligned", "gold", seed=42,
                ),
                "token_boundary_precision": paired_sentence_bootstrap(
                    {name: dev_sentence_counts[name][source] for name in ("bpe", candidate)},
                    "bpe", candidate, "aligned", "pred", seed=43,
                ),
            }
    report["paired_lemma_group_holdout_bootstrap_vs_bpe"] = {}
    for source in paths:
        report["paired_lemma_group_holdout_bootstrap_vs_bpe"][source] = {}
        for candidate in ("wordpiece", "unigram"):
            report["paired_lemma_group_holdout_bootstrap_vs_bpe"][source][candidate] = {}
            for metric in ("morph_boundary_recall", "token_boundary_precision"):
                result = paired_sentence_bootstrap(
                    {name: lemma_holdout_counts[name][source] for name in ("bpe", candidate)},
                    "bpe", candidate, "aligned", "gold" if metric == "morph_boundary_recall" else "pred",
                    seed=44 if metric == "morph_boundary_recall" else 45,
                )
                result["paired_lemma_clusters"] = result.pop("paired_dev_sentence_clusters")
                report["paired_lemma_group_holdout_bootstrap_vs_bpe"][source][candidate][metric] = result
    if args.score_official_test:
        report["paired_official_test_sentence_bootstrap_vs_bpe"] = {}
        for source in paths:
            report["paired_official_test_sentence_bootstrap_vs_bpe"][source] = {}
            for candidate in ("wordpiece", "unigram"):
                report["paired_official_test_sentence_bootstrap_vs_bpe"][source][candidate] = {
                    "morph_boundary_recall": paired_sentence_bootstrap(
                        {name: test_sentence_counts[name][source] for name in ("bpe", candidate)},
                        "bpe", candidate, "aligned", "gold", seed=46,
                    ),
                    "token_boundary_precision": paired_sentence_bootstrap(
                        {name: test_sentence_counts[name][source] for name in ("bpe", candidate)},
                        "bpe", candidate, "aligned", "pred", seed=47,
                    ),
                }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
