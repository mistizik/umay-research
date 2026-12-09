#!/usr/bin/env python3
"""Measure text token counts and exact decode on the same bilingual chat turns."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def measure(turns, encode, decode, unknown_id):
    results = defaultdict(lambda: {"turns": 0, "utf8_bytes": 0, "tokens": 0,
                                  "unknown_tokens": 0, "roundtrip_failures": 0})
    for language, role, text in turns:
        ids = encode(text)
        row = results[f"{language}/{role}"]
        row["turns"] += 1
        row["utf8_bytes"] += len(text.encode("utf-8"))
        row["tokens"] += len(ids)
        row["unknown_tokens"] += ids.count(unknown_id)
        row["roundtrip_failures"] += decode(ids) != text
    return dict(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--tokenizer", action="append", nargs=2, required=True,
                        metavar=("LABEL", "TOKENIZER_JSON_OR_SP_MODEL"))
    args = parser.parse_args()
    import tokenizers

    raw = args.input.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.input_sha256:
        parser.error("input SHA-256 differs")
    turns = [(row["language"], turn["role"], turn["content"])
             for row in map(json.loads, raw.splitlines()) for turn in row["messages"]
             if turn["role"] in {"user", "assistant"}]
    if {language for language, _, _ in turns} != {"tr", "en"}:
        parser.error("expected both Turkish and English turns")
    report = {"input_sha256": args.input_sha256, "tokenizers_version": tokenizers.__version__,
              "scope": "raw user and assistant turns without chat wrappers or special tokens", "tokenizers": {}}
    for label, name in args.tokenizer:
        if label in report["tokenizers"]:
            parser.error("duplicate tokenizer label")
        path = Path(name)
        if path.suffix == ".model":
            import sentencepiece
            tok = sentencepiece.SentencePieceProcessor(model_file=name)
            encode, decode, unknown_id, vocab = tok.encode, tok.decode, tok.unk_id(), tok.get_piece_size()
            report["sentencepiece_version"] = sentencepiece.__version__
        else:
            tok = tokenizers.Tokenizer.from_file(name)
            encode = lambda text: tok.encode(text, add_special_tokens=False).ids
            decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
            unk = json.loads(path.read_bytes())["model"].get("unk_token")
            unknown_id = tok.token_to_id(unk) if unk is not None else None
            vocab = tok.get_vocab_size()
        report["tokenizers"][label] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                       "vocabulary": vocab, "groups": measure(turns, encode, decode, unknown_id)}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
