#!/usr/bin/env python3
"""Train one Unigram tokenizer for repeated-process reproducibility checks."""
import argparse, json
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from verify_corpus import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    verify(args.corpus)
    tokenizer = Tokenizer(models.Unigram())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.UnigramTrainer(vocab_size=8000, special_tokens=['[UNK]'], unk_token='[UNK]',
                                     initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()))
    with (args.corpus/'train.jsonl').open(encoding='utf8') as f:
        tokenizer.train_from_iterator((json.loads(line)['text'] for line in f), trainer=trainer)
    # Exclusive creation prevents a rerun from replacing a retained experimental artifact.
    with args.output.open('x', encoding='utf8') as f: f.write(tokenizer.to_str(pretty=True))


if __name__ == '__main__': main()
