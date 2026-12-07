#!/usr/bin/env python3
"""Compare candidate tokenizers with a cached Qwen tokenizer on identical text."""
import argparse, hashlib, json
from pathlib import Path
import tokenizers
import transformers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from benchmark import evaluate
from diagnostic_io import load_diagnostic
from corpus import fingerprint
from verify_corpus import verify

BASELINE='Qwen/Qwen2.5-0.5B-Instruct'
REVISION='7ae557604adf67be50417f59c2c2f167def9a775'


def compare(models, rows):
    result={}
    for name,(tokenizer,unknown_configured) in models.items():
        groups=evaluate(tokenizer,rows)
        if not unknown_configured:
            for group in groups.values(): group['unknown_tokens']=None
        result[name]={'vocab_size':tokenizer.get_vocab_size(with_added_tokens=True),
                      'unknown_token_configured':unknown_configured,'groups':groups}
    return result


def verify_backend(baseline, rows):
    for row in rows:
        text=row['text']
        ids=baseline.encode(text,add_special_tokens=False)
        backend=baseline.backend_tokenizer
        if ids != backend.encode(text,add_special_tokens=False).ids or \
           baseline.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False) != backend.decode(ids,skip_special_tokens=False):
            raise RuntimeError('Qwen public tokenizer and backend differ')
    return len(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True);p.add_argument('--tokenizers',type=Path,required=True)
    p.add_argument('--fit-corpus',type=Path,required=True,help='Corpus used to train candidate tokenizer files')
    p.add_argument('--diagnostic',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();verify(args.corpus);verify(args.fit_corpus)
    manifest=json.loads((args.corpus/'manifest.json').read_text(encoding='utf8'))
    fit_manifest=json.loads((args.fit_corpus/'manifest.json').read_text(encoding='utf8'))
    fit_report_path=args.tokenizers/'sonuclar.json'
    fit_report=json.loads(fit_report_path.read_text(encoding='utf8'))
    fit_meta=fit_report.get('metadata',{})
    if (fit_meta.get('train_sha256') != fit_manifest['files_sha256']['train.jsonl'] or
        fit_meta.get('eval_sha256') != fit_manifest['files_sha256']['validation.jsonl']):
        raise RuntimeError('Candidate tokenizer fit report does not match fit corpus')
    with (args.corpus/'validation.jsonl').open(encoding='utf8') as f: validation=[json.loads(line) for line in f]
    diagnostic,diagnostic_sha=load_diagnostic(args.diagnostic,manifest)
    names=('bpe','wordpiece','unigram')
    paths={name:args.tokenizers/(name+'.json') for name in names}
    fit_report_hash=hashlib.sha256(fit_report_path.read_bytes()).hexdigest()
    for name,path in paths.items():
        if fit_report.get(name,{}).get('tokenizer_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError(f'{name} tokenizer does not match fit report')
    with (args.fit_corpus/'train.jsonl').open(encoding='utf8') as f:
        fit_text_hashes={fingerprint(json.loads(line)['text']) for line in f}
    validation_hashes={fingerprint(row['text']) for row in validation}
    diagnostic_hashes={fingerprint(row['text']) for row in diagnostic}
    overlap={'validation':len(fit_text_hashes & validation_hashes),
             'diagnostic':len(fit_text_hashes & diagnostic_hashes)}
    if any(overlap.values()): raise RuntimeError(f'Candidate fit text overlaps evaluation data: {overlap}')
    models={name:(Tokenizer.from_file(str(path)),True) for name,path in paths.items()}
    if any(model.token_to_id('[UNK]') is None for model,_ in models.values()):
        raise RuntimeError('Candidate tokenizers must define [UNK]')
    baseline=AutoTokenizer.from_pretrained(BASELINE,revision=REVISION,local_files_only=True)
    if not baseline.is_fast or baseline.unk_token_id is not None: raise RuntimeError('Unexpected Qwen tokenizer configuration')
    models['qwen']=(baseline.backend_tokenizer,False)
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    assets={name:digest(Path(hf_hub_download(BASELINE,name,revision=REVISION,local_files_only=True)))
            for name in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt')}
    result={'purpose':'exploratory tokenizer compression and roundtrip comparison on held-out text; not tokenizer selection',
            'script_sha256':digest(Path(__file__)),'baseline':BASELINE,'baseline_revision':REVISION,
            'candidate_fit':{'report_sha256':fit_report_hash,'train_sha256':fit_meta['train_sha256'],
                'validation_sha256':fit_meta['eval_sha256'],'tokenizers_version':fit_meta.get('tokenizers_version'),
                'python_version':fit_meta.get('python_version')},
            'exact_text_overlap_with_candidate_fit_train':overlap,
            'baseline_asset_sha256':assets,'baseline_backend_sha256':hashlib.sha256(baseline.backend_tokenizer.to_str().encode()).hexdigest(),
            'candidate_sha256':{name:digest(path) for name,path in paths.items()},
            'train_sha256':manifest['files_sha256']['train.jsonl'],'validation_sha256':manifest['files_sha256']['validation.jsonl'],
            'diagnostic_sha256':diagnostic_sha,'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,
            'backend_checked_documents':{'validation':verify_backend(baseline,validation),'diagnostic':verify_backend(baseline,diagnostic)},
            'validation':compare(models,validation),'diagnostic':compare(models,diagnostic)}
    with args.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
