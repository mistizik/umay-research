#!/usr/bin/env python3
"""Reclassify a local card inventory using tag signals; no remote requests."""
import argparse, hashlib, json, os
from collections import Counter
from pathlib import Path
from audit_cards import refine_tag_signals
from corpus import DATA, guarded_write


def refine(row, lineage=None):
    updated=dict(row)
    updated['card_signals']=list(row['card_signals'])
    updated=refine_tag_signals(updated)
    if lineage and lineage['upstream_has_possible_benchmark_signal']:
        if 'possible_benchmark_upstream' not in updated['card_signals']:
            updated['card_signals'].append('possible_benchmark_upstream')
        if updated['status']=='candidate':
            updated['status']='review';updated['score']-=20
    return updated


def load_lineage(path,summary_path,source_sha):
    summary=json.loads(summary_path.read_text(encoding='utf8'))
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if summary.get('inventory_sha256')!=source_sha or summary.get('local_lineage_sha256')!=digest:
        raise ValueError('Lineage does not match inventory or file hash')
    rows={}
    with path.open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            if row['id'] in rows or type(row.get('upstream_has_possible_benchmark_signal')) is not bool:
                raise ValueError('Invalid lineage record')
            rows[row['id']]=row
    return rows,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--lineage',type=Path);p.add_argument('--lineage-summary',type=Path);args=p.parse_args()
    if bool(args.lineage)!=bool(args.lineage_summary): raise ValueError('Both lineage files are required')
    if not args.output.resolve().is_relative_to(DATA.resolve()): raise ValueError('Inventory output must remain under data/')
    if args.output.exists() or args.summary.exists(): raise FileExistsError('Output or summary already exists')
    with args.input.open('rb') as f: source_sha=hashlib.file_digest(f,'sha256').hexdigest()
    lineage,lineage_sha=load_lineage(args.lineage,args.lineage_summary,source_sha) if args.lineage else (None,None)
    counts=Counter();changes=Counter();new_signals=Counter();seen=set()
    partial=args.output.with_name(args.output.name+'.partial')
    with partial.open('x',encoding='utf8'): pass
    with args.input.open(encoding='utf8') as f:
        for line in f:
            old=json.loads(line)
            link=lineage.get(old['id']) if lineage is not None else None
            if lineage is not None and (link is None or link['status']!=old['status']): raise ValueError('Lineage records do not match inventory')
            updated=refine(old,link)
            if old['id'] in seen: raise ValueError('Duplicate dataset ID')
            seen.add(old['id'])
            counts[updated['status']]+=1;changes[old['status']+'->'+updated['status']]+=1
            new_signals.update(set(updated['card_signals'])-set(old['card_signals']))
            guarded_write(partial,json.dumps(updated,ensure_ascii=False)+'\n',root=DATA)
    if not seen: raise ValueError('Empty inventory')
    if lineage is not None and seen != set(lineage): raise ValueError('Lineage records do not match inventory')
    if lineage is not None:
        with args.lineage.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=lineage_sha: raise ValueError('Lineage changed during reclassification')
    with args.input.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=source_sha: raise ValueError('Input changed during reclassification')
    os.link(partial,args.output);partial.unlink()
    with args.output.open('rb') as f: output_sha=hashlib.file_digest(f,'sha256').hexdigest()
    report={'source_sha256':source_sha,'output_sha256':output_sha,'total':sum(counts.values()),
            'status_counts':dict(counts),'status_changes':dict(changes),'new_signals':dict(new_signals),
            'lineage_sha256':lineage_sha,
            'limitation':'Offline metadata reclassification only; old inventory may be stale, links and tags are not proof of contamination, source or license clearance.'}
    with args.summary.open('x',encoding='utf8') as f: json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
