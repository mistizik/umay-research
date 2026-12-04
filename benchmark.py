#!/usr/bin/env python3
"""Exploratory comparison, not a model-quality or publishable benchmark."""
import argparse, json, time
from collections import defaultdict
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from verify_corpus import verify

parser = argparse.ArgumentParser(description='Train and evaluate tokenizer candidates on separate prepared splits.')
parser.add_argument('--corpus', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True, help='New output directory; must not exist')
args = parser.parse_args()
verify(args.corpus)
args.output.mkdir(parents=True, exist_ok=False)
with (args.corpus/'train.jsonl').open(encoding='utf-8') as f:
    train=[json.loads(line)['text'] for line in f]
with (args.corpus/'test.jsonl').open(encoding='utf-8') as f:
    test=[json.loads(line) for line in f]

# Same byte-level preprocessing and vocabulary cap; algorithm-specific defaults differ.
configs = {
    'bpe': (models.BPE(unk_token='[UNK]'), trainers.BpeTrainer(vocab_size=8000, special_tokens=['[UNK]'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
    'wordpiece': (models.WordPiece(unk_token='[UNK]'), trainers.WordPieceTrainer(vocab_size=8000, special_tokens=['[UNK]'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
    'unigram': (models.Unigram(), trainers.UnigramTrainer(vocab_size=8000, special_tokens=['[UNK]'], unk_token='[UNK]', initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
}
result = {}
for name, (model, trainer) in configs.items():
    tokenizer = Tokenizer(model)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel() if name != 'wordpiece' else decoders.Sequence([decoders.WordPiece(), decoders.ByteLevel()])
    start = time.perf_counter()
    tokenizer.train_from_iterator(train, trainer=trainer)
    training_seconds = time.perf_counter() - start
    tokenizer.save(str(args.output/f'{name}.json'))
    groups = defaultdict(lambda: {'documents':0, 'bytes':0, 'tokens':0, 'roundtrip_failures':0, 'unknown_tokens':0})
    start = time.perf_counter()
    for r in test:
        enc = tokenizer.encode(r['text'], add_special_tokens=False)
        g = groups[r['language']]; g['documents'] += 1; g['bytes'] += len(r['text'].encode('utf-8')); g['tokens'] += len(enc.ids)
        g['roundtrip_failures'] += tokenizer.decode(enc.ids, skip_special_tokens=False) != r['text']
        g['unknown_tokens'] += enc.tokens.count('[UNK]')
    result[name] = {'vocab_size':tokenizer.get_vocab_size(), 'training_seconds':round(training_seconds,2), 'evaluation_seconds':round(time.perf_counter()-start,2), 'languages':dict(groups)}
    print(name, result[name], flush=True)
(args.output/'sonuclar.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
