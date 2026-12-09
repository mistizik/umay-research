#!/usr/bin/env python3
"""Exploratory tokenizer comparison; validation is the default, test is held out."""
import argparse, hashlib, json, platform, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from tokenizer_decoders import WORDPIECE_CONTINUATION_PREFIX, decoder_for
from verify_corpus import verify


def evaluate(tokenizer, rows):
    groups=defaultdict(lambda:{'documents':0,'bytes':0,'tokens':0,'roundtrip_failures':0,'unknown_tokens':0})
    for row in rows:
        enc=tokenizer.encode(row['text'],add_special_tokens=False)
        unknown=sum(token == '[UNK]' and row['text'][start:end] != '[UNK]' for token,(start,end) in zip(enc.tokens,enc.offsets))
        for key in (row['language'], row['language']+':'+row['kind']):
            group=groups[key]; group['documents']+=1;group['bytes']+=len(row['text'].encode('utf-8'));group['tokens']+=len(enc.ids)
            group['roundtrip_failures']+=tokenizer.decode(enc.ids,skip_special_tokens=False)!=row['text']
            group['unknown_tokens']+=unknown
    return dict(groups)


def wordpiece_trainer(vocab_size):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    return trainers.WordPieceTrainer(vocab_size=vocab_size, initial_alphabet=alphabet,
                                     continuing_subword_prefix=WORDPIECE_CONTINUATION_PREFIX,
                                     special_tokens=['[UNK]'] + [WORDPIECE_CONTINUATION_PREFIX+char for char in alphabet])


def finalize_wordpiece(tokenizer):
    # Reserved continuation symbols belong in the vocabulary, not the added-token matcher.
    data = json.loads(tokenizer.to_str())
    data['added_tokens'] = [item for item in data['added_tokens'] if item['content'] == '[UNK]']
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='New output directory; must not exist')
    parser.add_argument('--split',choices=['validation','test'],default='validation')
    parser.add_argument('--method', choices=['bpe', 'wordpiece', 'unigram'], help='Fit one tokenizer instead of all three')
    parser.add_argument('--vocab-size', type=int, default=8000)
    args=parser.parse_args()
    if args.vocab_size < 513:
        parser.error('vocabulary budget must fit the byte alphabet and continuation symbols (513)')
    verify(args.corpus)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.corpus/'train.jsonl').open(encoding='utf-8') as f: train=[json.loads(line)['text'] for line in f]
    with (args.corpus/(args.split+'.jsonl')).open(encoding='utf-8') as f: evaluation=[json.loads(line) for line in f]
    manifest=json.loads((args.corpus/'manifest.json').read_text(encoding='utf-8'))
    result={'metadata':{'created_utc':datetime.now(timezone.utc).isoformat(), 'split':args.split,
       'train_sha256':manifest['files_sha256']['train.jsonl'], 'eval_sha256':manifest['files_sha256'][args.split+'.jsonl'],
       'tokenizers_version':tokenizers.__version__, 'python_version':platform.python_version(),
       'train_documents':len(train),'evaluation_documents':len(evaluation),'vocab_limit':args.vocab_size}}
    configs={
      'bpe': (models.BPE(unk_token='[UNK]'), trainers.BpeTrainer(vocab_size=args.vocab_size,special_tokens=['[UNK]'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
      'wordpiece': (models.WordPiece(unk_token='[UNK]', max_input_chars_per_word=4096,
                                     continuing_subword_prefix=WORDPIECE_CONTINUATION_PREFIX), wordpiece_trainer(args.vocab_size)),
      'unigram': (models.Unigram(), trainers.UnigramTrainer(vocab_size=args.vocab_size,special_tokens=['[UNK]'],unk_token='[UNK]',initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
    }
    for name,(model,trainer) in configs.items():
        if args.method and args.method != name:
            continue
        tokenizer=Tokenizer(model);tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tokenizer.decoder=decoder_for(name)
        start=time.perf_counter();tokenizer.train_from_iterator(train,trainer=trainer)
        if name == 'wordpiece': tokenizer=finalize_wordpiece(tokenizer)
        training_seconds=time.perf_counter()-start
        path=args.output/(name+'.json');tokenizer.save(str(path))
        start=time.perf_counter();groups=evaluate(tokenizer,evaluation);evaluation_seconds=time.perf_counter()-start
        result[name]={'vocab_size':tokenizer.get_vocab_size(),'tokenizer_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
          'training_seconds':round(training_seconds,3),'evaluation_seconds':round(evaluation_seconds,3),'groups':groups}
        print(name,json.dumps(result[name],ensure_ascii=False),flush=True)
    (args.output/'sonuclar.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()
