#!/usr/bin/env python3
"""Exploratory tokenizer comparison; validation is the default, test is held out."""
import argparse, hashlib, json, platform, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from tokenizer_decoders import decoder_for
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='New output directory; must not exist')
    parser.add_argument('--split',choices=['validation','test'],default='validation')
    args=parser.parse_args(); verify(args.corpus)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.corpus/'train.jsonl').open(encoding='utf-8') as f: train=[json.loads(line)['text'] for line in f]
    with (args.corpus/(args.split+'.jsonl')).open(encoding='utf-8') as f: evaluation=[json.loads(line) for line in f]
    manifest=json.loads((args.corpus/'manifest.json').read_text(encoding='utf-8'))
    result={'metadata':{'created_utc':datetime.now(timezone.utc).isoformat(), 'split':args.split,
       'train_sha256':manifest['files_sha256']['train.jsonl'], 'eval_sha256':manifest['files_sha256'][args.split+'.jsonl'],
       'tokenizers_version':tokenizers.__version__, 'python_version':platform.python_version(),
       'train_documents':len(train),'evaluation_documents':len(evaluation),'vocab_limit':8000}}
    configs={
      'bpe': (models.BPE(unk_token='[UNK]'), trainers.BpeTrainer(vocab_size=8000,special_tokens=['[UNK]'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
      'wordpiece': (models.WordPiece(unk_token='[UNK]'), trainers.WordPieceTrainer(vocab_size=8000,special_tokens=['[UNK]'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
      'unigram': (models.Unigram(), trainers.UnigramTrainer(vocab_size=8000,special_tokens=['[UNK]'],unk_token='[UNK]',initial_alphabet=pre_tokenizers.ByteLevel.alphabet())),
    }
    for name,(model,trainer) in configs.items():
        tokenizer=Tokenizer(model);tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tokenizer.decoder=decoder_for(name)
        start=time.perf_counter();tokenizer.train_from_iterator(train,trainer=trainer);training_seconds=time.perf_counter()-start
        path=args.output/(name+'.json');tokenizer.save(str(path))
        start=time.perf_counter();groups=evaluate(tokenizer,evaluation);evaluation_seconds=time.perf_counter()-start
        result[name]={'vocab_size':tokenizer.get_vocab_size(),'tokenizer_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
          'training_seconds':round(training_seconds,3),'evaluation_seconds':round(evaluation_seconds,3),'groups':groups}
        print(name,json.dumps(result[name],ensure_ascii=False),flush=True)
    (args.output/'sonuclar.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()
