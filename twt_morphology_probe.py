#!/usr/bin/env python3
"""Measure tokenizer alignment with TWT inflectional-group boundaries."""
import argparse
import hashlib
import json
from pathlib import Path


def words(conllu):
    """Yield (surface, gold internal character boundaries) per surface word."""
    for block in conllu.strip().split("\n\n"):
        forms, boundaries = [], []
        for line in block.splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 10 or "-" in cols[0] or "." in cols[0]:
                continue
            form = cols[1]
            forms.append(form)
            misc = cols[9].split("|")
            if "SpaceAfter=No" in misc:
                boundaries.append(sum(map(len, forms)))
            else:
                surface = "".join(forms)
                yield surface, tuple(boundaries)
                forms, boundaries = [], []
        if forms:
            yield "".join(forms), tuple(boundaries)


def split_for(sentence_index):
    if sentence_index % 10 == 8:
        return "dev"
    if sentence_index % 10 == 9:
        return "test"
    return "train"


def evaluate(tokenizer, paths):
    rows = {"web": [], "wiki": []}
    validated_sentences = {"web": 0, "wiki": 0}
    for source, path in paths.items():
        sentence_index = 0
        for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
            if not block.strip():
                continue
            split = split_for(sentence_index)
            sentence_index += 1
            if split == "test":
                continue
            parsed_words = list(words(block))
            expected_text = next((line[len("# text = "):] for line in block.splitlines() if line.startswith("# text = ")), None)
            if expected_text is None or " ".join(surface for surface, _ in parsed_words) != expected_text:
                raise ValueError(f"{source} sentence {sentence_index - 1} does not reconstruct its annotated text")
            validated_sentences[source] += 1
            for surface, gold in parsed_words:
                if not gold:
                    continue
                encoded = tokenizer.encode(surface, add_special_tokens=False)
                offsets = [end for start, end in encoded.offsets if end < len(surface)]
                boundaries = set(offsets)
                rows[source].append({"split": split, "surface": surface, "gold": set(gold), "pred": boundaries, "tokens": len(encoded.ids), "roundtrip": tokenizer.decode(encoded.ids, skip_special_tokens=False) == surface})
    output = {}
    for source, items in rows.items():
        output[source] = {}
        for split in ("train", "dev"):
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
    return output, validated_sentences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--treebank", type=Path, default=Path("data/turkish-treebanks-40838e5cbe3f2882d4e768a3d782e6219e50b52a/data"))
    parser.add_argument("--tokenizers", type=Path, default=Path("data/tokenizer-repro-20261207"))
    parser.add_argument("--output", type=Path, default=Path("reports/twt-morphology-20261207.json"))
    args = parser.parse_args()
    import tokenizers
    from tokenizers import Tokenizer

    paths = {key: args.treebank / f"{key}.conllu" for key in ("web", "wiki")}
    report = {"dataset": "Google Research Turkish Web Treebank", "revision": "40838e5cbe3f2882d4e768a3d782e6219e50b52a", "tokenizers_version": tokenizers.__version__, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "split_rule": "per file, sentence index mod 10: 0-7 train, 8 dev, 9 test; test excluded from scoring", "metric_limit": "Morphological-boundary alignment proxy; not downstream language-model quality.", "files": {k: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for k, p in paths.items()}, "tokenizers": {}}
    for name in ("bpe", "wordpiece", "unigram"):
        path = args.tokenizers / f"{name}.json"
        tokenizer = Tokenizer.from_file(str(path))
        results, validated = evaluate(tokenizer, paths)
        report["annotation_reconstruction_validated_sentences"] = validated
        report["tokenizers"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
