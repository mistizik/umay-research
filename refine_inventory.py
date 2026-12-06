#!/usr/bin/env python3
"""Reclassify a local card inventory using tag signals; no remote requests."""
import argparse, hashlib, json, os
from collections import Counter
from pathlib import Path
from audit_cards import refine_tag_signals
from corpus import DATA, guarded_write


def refine(row):
    updated=dict(row)
    updated['card_signals']=list(row['card_signals'])
    return refine_tag_signals(updated)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True);args=p.parse_args()
    if not args.output.resolve().is_relative_to(DATA.resolve()): raise ValueError('Inventory output must remain under data/')
    if args.output.exists() or args.summary.exists(): raise FileExistsError('Output or summary already exists')
    with args.input.open('rb') as f: source_sha=hashlib.file_digest(f,'sha256').hexdigest()
    counts=Counter();changes=Counter();new_signals=Counter();seen=set()
    partial=args.output.with_name(args.output.name+'.partial')
    with partial.open('x',encoding='utf8'): pass
    with args.input.open(encoding='utf8') as f:
        for line in f:
            old=json.loads(line);updated=refine(old)
            if old['id'] in seen: raise ValueError('Duplicate dataset ID')
            seen.add(old['id'])
            counts[updated['status']]+=1;changes[old['status']+'->'+updated['status']]+=1
            new_signals.update(set(updated['card_signals'])-set(old['card_signals']))
            guarded_write(partial,json.dumps(updated,ensure_ascii=False)+'\n',root=DATA)
    if not seen: raise ValueError('Empty inventory')
    with args.input.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=source_sha: raise ValueError('Input changed during reclassification')
    os.link(partial,args.output);partial.unlink()
    with args.output.open('rb') as f: output_sha=hashlib.file_digest(f,'sha256').hexdigest()
    report={'source_sha256':source_sha,'output_sha256':output_sha,'total':sum(counts.values()),
            'status_counts':dict(counts),'status_changes':dict(changes),'new_signals':dict(new_signals),
            'limitation':'Offline metadata reclassification only; old inventory may be stale, tags and short descriptions are not source or license clearance.'}
    with args.summary.open('x',encoding='utf8') as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
