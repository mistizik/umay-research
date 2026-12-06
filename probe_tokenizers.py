#!/usr/bin/env python3
"""Evaluate synthetic or external diagnostic probes, not a final benchmark."""
import argparse, hashlib, json
from pathlib import Path
import tokenizers
from tokenizers import Tokenizer
from benchmark import evaluate


def load_probes(path):
    with path.open(encoding='utf-8') as f: rows=[json.loads(line) for line in f]
    if not rows or len({r['id'] for r in rows}) != len(rows): raise ValueError('Empty or duplicate probe IDs')
    if any(not all(isinstance(r.get(k),str) and r[k] for k in ('id','kind','language','text')) for r in rows): raise ValueError('Invalid probe')
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--probe',type=Path,default=Path(__file__).parent/'probes/turkce-01.jsonl')
    args=parser.parse_args()
    rows=load_probes(args.probe)
    names=('bpe','wordpiece','unigram')
    results={'metadata':{'probe_sha256':hashlib.sha256(args.probe.read_bytes()).hexdigest(),
             'tokenizers_version':tokenizers.__version__,'examples':len(rows),
             'models_sha256':{name:hashlib.sha256((args.models/(name+'.json')).read_bytes()).hexdigest() for name in names}},
             'methods':{name:evaluate(Tokenizer.from_file(str(args.models/(name+'.json'))),rows) for name in names}}
    with args.output.open('x',encoding='utf-8') as f: json.dump(results,f,ensure_ascii=False,indent=2)
    print(json.dumps(results,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
