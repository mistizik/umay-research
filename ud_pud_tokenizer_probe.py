#!/usr/bin/env python3
"""Compare the fixed Umay tokenizer candidates on pinned UD Turkish-PUD test text."""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

from ud_boun_tokenizer_probe import paired_sentence_bootstrap, percentile, sentences

ROOT = Path(__file__).resolve().parent
DATASET = "UniversalDependencies/UD_Turkish-PUD"
REVISION = "48492f6c7234c8b6bf31e10549b048cd5909a151"
TEST_SHA256 = "5d749f37ebb74ad623fcf7aefca9592f2ce54182e819ff59072fd4d9c5bc1e8b"
TOKENIZER_DIR = ROOT / "data/tokenizer-repro-20261207"
SENTENCEPIECE_MODEL = ROOT / "data/sentencepiece-unigram-repro-20261207/first.model"
CORPORA = (ROOT / "data/corpus-20261206T192736Z", ROOT / "data/corpus-20261206T094310Z")
TREEBANK = ROOT / "data/quarantine-ud-turkish-pud-48492f6/tr_pud-ud-test.conllu"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode("utf-8")).hexdigest()


def corpus_fingerprints(paths):
    found = collections.defaultdict(set)
    for corpus in paths:
        if not corpus.exists():
            continue
        for split in ("train", "validation", "test"):
            path = corpus / f"{split}.jsonl"
            if path.is_file():
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        found[f"{corpus.name}:{split}"].add(fingerprint(json.loads(line)["text"]))
    return found


def backend_encode(tokenizer, text, sentencepiece):
    return tokenizer.encode(text, out_type=int) if sentencepiece else tokenizer.encode(text, add_special_tokens=False).ids


def evaluate(tokenizer, path, sentencepiece=False):
    by_sentence = []
    feature_groups = collections.defaultdict(lambda: {"words": 0, "tokens": 0, "bytes": 0, "split_words": 0})
    totals = {"sentences": 0, "tokens": 0, "utf8_bytes": 0, "words": 0,
              "split_words": 0, "multiword_tokens": 0, "roundtrip_failures": 0, "unknown_tokens": 0}
    word_token_counts = []
    unknown_id = tokenizer.unk_id() if sentencepiece else tokenizer.token_to_id("[UNK]")

    for text, words in sentences(path):
        ids = backend_encode(tokenizer, text, sentencepiece)
        decoded = tokenizer.decode(ids) if sentencepiece else tokenizer.decode(ids, skip_special_tokens=False)
        nbytes = len(text.encode("utf-8"))
        sent = {"tokens": len(ids), "bytes": nbytes, "words": len(words),
                "split_words": 0, "multiword_tokens": sum(w["is_multiword_token"] for w in words)}
        totals["sentences"] += 1
        totals["tokens"] += len(ids)
        totals["utf8_bytes"] += nbytes
        totals["words"] += len(words)
        totals["multiword_tokens"] += sent["multiword_tokens"]
        totals["roundtrip_failures"] += decoded != text
        totals["unknown_tokens"] += sum(token == unknown_id for token in ids) if unknown_id is not None else 0

        for word in words:
            form = word["form"]
            word_ids = backend_encode(tokenizer, form, sentencepiece)
            pieces, word_bytes = len(word_ids), len(form.encode("utf-8"))
            group = str(len(word["features"])) if len(word["features"]) < 3 else "3+"
            bucket = feature_groups[group]
            bucket["words"] += 1
            bucket["tokens"] += pieces
            bucket["bytes"] += word_bytes
            bucket["split_words"] += pieces > 1
            sent["split_words"] += pieces > 1
            word_token_counts.append(pieces)

        totals["split_words"] += sent["split_words"]
        by_sentence.append(sent)

    groups = {key: {**value,
                    "tokens_per_utf8_byte": value["tokens"] / value["bytes"],
                    "tokens_per_word": value["tokens"] / value["words"],
                    "word_split_rate": value["split_words"] / value["words"]}
              for key, value in sorted(feature_groups.items())}
    return ({**totals,
             "tokens_per_utf8_byte": totals["tokens"] / totals["utf8_bytes"],
             "tokens_per_word": totals["tokens"] / totals["words"],
             "word_split_rate": totals["split_words"] / totals["words"],
             "word_tokens_p50": percentile(word_token_counts, 50),
             "word_tokens_p95": percentile(word_token_counts, 95),
             "feature_count_buckets": groups}, by_sentence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TREEBANK)
    parser.add_argument("--tokenizers", type=Path, default=TOKENIZER_DIR)
    parser.add_argument("--sentencepiece-model", type=Path, default=SENTENCEPIECE_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / "reports").resolve()):
        raise ValueError("Output must stay under reports/")
    if args.output.exists():
        raise FileExistsError(args.output)
    test_hash = sha256(args.test)
    if test_hash != TEST_SHA256:
        raise ValueError("PUD test file does not match the pinned revision")

    from tokenizers import Tokenizer
    import sentencepiece as spm

    candidates = {name: Tokenizer.from_file(str(args.tokenizers / f"{name}.json"))
                  for name in ("bpe", "wordpiece", "unigram")}
    candidates["sentencepiece_unigram"] = spm.SentencePieceProcessor(model_file=str(args.sentencepiece_model))
    sizes = {name: tokenizer.get_vocab_size() if name != "sentencepiece_unigram" else tokenizer.get_piece_size()
             for name, tokenizer in candidates.items()}
    if set(sizes.values()) != {8000}:
        raise ValueError(f"Tokenizer vocabularies must all contain 8,000 entries: {sizes}")

    corpus_hashes = corpus_fingerprints(CORPORA)
    test_rows = list(sentences(args.test))
    evaluation_hashes = {fingerprint(text) for text, _ in test_rows}
    overlap = {name: len(evaluation_hashes & texts) for name, texts in corpus_hashes.items()}
    if any(overlap.values()):
        raise ValueError(f"PUD test sentences overlap tokenizer/model corpus splits: {overlap}")

    report = {
        "purpose": "One-time independent-source tokenizer efficiency and orthographic segmentation diagnostic; no tokenizer selected or tuned from this test.",
        "source": {
            "repository": DATASET,
            "url": "https://github.com/UniversalDependencies/UD_Turkish-PUD",
            "revision": REVISION,
            "license_claim": "CC BY-SA 3.0",
            "split": "test; the full treebank is designated as test in its source",
            "file": args.test.name,
            "sha256": test_hash,
            "sentences": len(test_rows),
            "raw_text_in_report": False,
        },
        "candidate_data": {
            "vocabulary_sizes": sizes,
            "tokenizer_sha256": {name: sha256(args.tokenizers / f"{name}.json")
                                 for name in ("bpe", "wordpiece", "unigram")},
            "sentencepiece_model_sha256": sha256(args.sentencepiece_model),
            "exact_normalized_sentence_overlap_with_candidate_corpora": overlap,
        },
        "versions": {"python": sys.version.split()[0], "tokenizers": __import__("tokenizers").__version__,
                      "sentencepiece": spm.__version__},
        "script_sha256": sha256(Path(__file__)),
        "helper_sha256": sha256(ROOT / "ud_boun_tokenizer_probe.py"),
        "method": "The same annotated # text sentence is encoded and decoded once by each tokenizer. Orthographic words are encoded separately, including multiword-token surface forms; feature-count buckets union UD FEATS labels across component rows. Paired sentence bootstrap uses 2,000 sentence resamples. Feature labels are not gold morpheme boundaries.",
        "results": {},
    }

    sentence_rows = {}
    for name, tokenizer in candidates.items():
        stats, per_sentence = evaluate(tokenizer, args.test, name == "sentencepiece_unigram")
        report["results"][name] = {"tokenizer_sha256": report["candidate_data"]["tokenizer_sha256"].get(name,
                                                                         report["candidate_data"]["sentencepiece_model_sha256"]),
                                   "metrics": stats}
        sentence_rows[name] = per_sentence

    report["paired_bootstrap_vs_bpe"] = {}
    for candidate, seed in (("wordpiece", 42), ("unigram", 43), ("sentencepiece_unigram", 44)):
        report["paired_bootstrap_vs_bpe"][candidate] = {
            "tokens_per_utf8_byte": paired_sentence_bootstrap(sentence_rows, "bpe", candidate, "tokens", "bytes", seed),
            "word_split_rate": paired_sentence_bootstrap(sentence_rows, "bpe", candidate, "split_words", "words", seed + 1),
        }
    report["limitations"] = [
        "The PUD corpus consists of 1,000 translated news/Wikipedia sentences and is not representative of contemporary Turkish chat, accounting, or legal documents.",
        "The source labels the entire treebank as test and says it was used in the CoNLL 2017 shared task; do not use it for training or tokenizer tuning.",
        "Exact normalized sentence overlap with the local candidate corpora was checked; translations or related source-page text may still appear elsewhere.",
        "The public source claims CC BY-SA 3.0. Raw text and the source license are not redistributed in this repository; downstream model/training rights are outside this evaluation.",
        "Compression, word fragmentation, and roundtrip do not measure language-model quality or gold morpheme boundary accuracy.",
    ]
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sentences": report["source"]["sentences"],
                      "overlap": overlap,
                      "metrics": {name: {"tokens_per_byte": value["metrics"]["tokens_per_utf8_byte"],
                                         "word_split_rate": value["metrics"]["word_split_rate"],
                                         "roundtrip_failures": value["metrics"]["roundtrip_failures"]}
                                  for name, value in report["results"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
