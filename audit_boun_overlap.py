#!/usr/bin/env python3
"""Check a pinned UD Turkish-BOUN test split against verified pilot corpora."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from corpus import fingerprint, word_shingles
from ud_boun_tokenizer_probe import REVISION, TEST_SHA256, sentences
from verify_corpus import verify


def best_containment(shingles, index):
    if not shingles:
        return 0.0
    counts = collections.Counter()
    for shingle in shingles:
        for document_id in index.get(shingle, ()):
            counts[document_id] += 1
    return max(counts.values(), default=0) / len(shingles)


def audit(test_path, corpus_paths, threshold=0.8):
    test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if test_hash != TEST_SHA256:
        raise ValueError("BOUN test file does not match the pinned revision")
    test_rows = list(sentences(test_path))
    test_texts = [text for text, _ in test_rows]
    test_fingerprints = [fingerprint(text) for text in test_texts]
    test_shingle_sets = [word_shingles(text) for text in test_texts]
    minimum_shingles = 5
    compare = {}
    for corpus_path in corpus_paths:
        verified = verify(corpus_path)
        split_reports = {}
        for split in ("train", "validation", "test"):
            documents, exact = [], set()
            with (corpus_path / f"{split}.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    text = record["text"]
                    docs_shingles = word_shingles(text)
                    documents.append(docs_shingles)
                    exact.add(fingerprint(text))
            index = collections.defaultdict(set)
            for document_id, shingles in enumerate(documents):
                for shingle in shingles:
                    index[shingle].add(document_id)
            scores = [best_containment(shingles, index) for shingles in test_shingle_sets]
            eligible = [score for shingles, score in zip(test_shingle_sets, scores)
                        if len(shingles) >= minimum_shingles]
            split_reports[split] = {
                "verified_documents": verified[split]["documents"],
                "exact_normalized_text_overlaps": sum(fp in exact for fp in test_fingerprints),
                "test_sentences_with_at_least_5_shingles": len(eligible),
                "high_5gram_containment_sentences": sum(score >= threshold for score in eligible),
                "maximum_sentence_containment": max(eligible, default=None),
            }
        compare[corpus_path.name] = {
            "manifest_sha256": hashlib.sha256((corpus_path / "manifest.json").read_bytes()).hexdigest(),
            "splits": split_reports,
        }
    return {
        "dataset": "UniversalDependencies/UD_Turkish-BOUN",
        "revision": REVISION,
        "split": "test",
        "test_file": test_path.name,
        "test_file_sha256": test_hash,
        "test_sentences": len(test_texts),
        "normalization": "corpus.fingerprint (casefold and whitespace collapse); 5-word contiguous shingles from corpus.word_shingles",
        "high_containment_threshold": threshold,
        "minimum_test_shingles_for_containment": minimum_shingles,
        "compared_corpora": compare,
        "interpretation": "Zero exact and high 5-gram overlap is evidence only against these specific corpus files. It does not exclude paraphrase, common short phrases, source-family overlap, or contamination elsewhere.",
        "privacy": "No test text or matched text is written to this report.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--compare-corpus", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.test, args.compare_corpus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
