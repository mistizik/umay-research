#!/usr/bin/env python3
"""Paired token-per-byte diagnostic bootstrap by data source; not model quality."""
import argparse, hashlib, json, random
from collections import defaultdict
from pathlib import Path
from tokenizers import Tokenizer
from verify_corpus import verify


def paired_bootstrap(records, iterations=500, seed=42):
    if not records or iterations < 1: raise ValueError('records and iterations required')
    def metric(sample):
        return sum(a-b for a,b,n in sample)/sum(n for a,b,n in sample)
    rng=random.Random(seed)
    samples=sorted(metric([rng.choice(records) for _ in records]) for _ in range(iterations))
    return {'documents':len(records),'bytes':sum(n for _,_,n in records),
      'difference_tokens_per_byte':metric(records),'bootstrap_95_interval':[samples[int((iterations-1)*.025)],samples[int((iterations-1)*.975)]],
      'iterations':iterations,'seed':seed}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['validation','test'],default='validation');args=p.parse_args()
    verify(args.corpus)
    with (args.corpus/(args.split+'.jsonl')).open(encoding='utf8') as f: rows=[json.loads(line) for line in f]
    bpe=Tokenizer.from_file(str(args.models/'bpe.json'));wordpiece=Tokenizer.from_file(str(args.models/'wordpiece.json'))
    grouped=defaultdict(list)
    for row in rows:
        text=row['text']; a=bpe.encode(text,add_special_tokens=False);b=wordpiece.encode(text,add_special_tokens=False)
        grouped[row['language']+':'+row['kind']].append((len(a.ids),len(b.ids),len(text.encode())))
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    result={'metadata':{'split':args.split,'eval_sha256':digest(args.corpus/(args.split+'.jsonl')),
      'bpe_sha256':digest(args.models/'bpe.json'),'wordpiece_sha256':digest(args.models/'wordpiece.json'),
      'interpretation':'BPE minus WordPiece tokens per UTF-8 byte; per-source IID bootstrap is exploratory, not a model-quality test.'},
      'groups':{key:paired_bootstrap(values) for key,values in grouped.items()}}
    with args.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
