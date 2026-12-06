#!/usr/bin/env python3
"""Group explicitly declared dataset-source links for manual leakage review."""
import argparse, hashlib, json, os, re
from collections import Counter, defaultdict
from pathlib import Path
from corpus import DATA, guarded_write

REPO=re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$')


def build(rows):
    known={row['id']:row for row in rows}
    if len(known)!=len(rows): raise ValueError('Duplicate dataset ID')
    parent={name:name for name in known};edges=set();direct_sources=defaultdict(set);ignored=0
    def find(name):
        while parent[name]!=name:
            parent[name]=parent[parent[name]];name=parent[name]
        return name
    for row in rows:
        for source in row.get('declared_sources',[]):
            if not isinstance(source,str) or not REPO.fullmatch(source):
                ignored+=1;continue
            if source==row['id']: continue
            parent.setdefault(source,source)
            a,b=find(row['id']),find(source)
            if a!=b: parent[max(a,b)]=min(a,b)
            edges.add((row['id'],source))
            direct_sources[row['id']].add(source)
    components=defaultdict(list)
    for name in parent:components[find(name)].append(name)
    membership={name:members for members in components.values() for name in members}
    def signalled(name):
        row=known.get(name)
        return bool(row and ('possible_benchmark' in row.get('flags','').split('|') or
                             'possible_evaluation_in_description' in row.get('card_signals',[])))
    def upstream_benchmark(name):
        pending=list(direct_sources[name]);visited=set()
        while pending:
            source=pending.pop()
            if source in visited:continue
            visited.add(source)
            if signalled(source):return True
            pending.extend(direct_sources[source]-visited)
        return False
    records=[];stats=Counter(datasets=len(rows),declared_repo_edges=len(edges),
                            external_repo_nodes=len(set(parent)-set(known)),ignored_non_repo_declarations=ignored)
    for members in components.values():
        inside=[known[name] for name in members if name in known]
        if len(inside)>1:
            stats['components_with_multiple_inventory_datasets']+=1
            stats['inventory_datasets_in_shared_components']+=len(inside)
    for row in rows:
        members=membership[row['id']]
        inside=[known[name] for name in members if name in known]
        benchmark=any(signalled(r['id']) for r in inside)
        upstream=upstream_benchmark(row['id'])
        direct=sorted(direct_sources[row['id']])
        records.append({'id':row['id'],'status':row['status'],'declared_repo_sources':direct,
                        'component_sha256':hashlib.sha256('\n'.join(sorted(members)).encode()).hexdigest(),
                        'component_inventory_datasets':len(inside),'component_has_possible_benchmark_signal':benchmark,
                        'upstream_has_possible_benchmark_signal':upstream})
        if row['status']=='candidate' and benchmark: stats['candidates_in_benchmark_signalled_components']+=1
        if row['status']=='candidate' and upstream: stats['candidates_with_benchmark_signalled_upstream']+=1
    stats['largest_component_inventory_datasets']=max((r['component_inventory_datasets'] for r in records),default=0)
    return records,dict(stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True);args=p.parse_args()
    if not args.output.resolve().is_relative_to(DATA.resolve()): raise ValueError('Detailed output must remain under data/')
    if args.output.exists() or args.summary.exists(): raise FileExistsError('Output or summary already exists')
    with args.inventory.open('rb') as f: source_sha=hashlib.file_digest(f,'sha256').hexdigest()
    with args.inventory.open(encoding='utf8') as f: rows=[json.loads(line) for line in f]
    if not rows: raise ValueError('Empty inventory')
    records,stats=build(rows)
    with args.inventory.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=source_sha: raise ValueError('Inventory changed during processing')
    partial=args.output.with_name(args.output.name+'.partial')
    with partial.open('x',encoding='utf8'): pass
    for row in records:guarded_write(partial,json.dumps(row,ensure_ascii=False)+'\n',root=DATA)
    os.link(partial,args.output);partial.unlink()
    with args.output.open('rb') as f: output_sha=hashlib.file_digest(f,'sha256').hexdigest()
    report={'inventory_sha256':source_sha,'local_lineage_sha256':output_sha,'counts':stats,
            'limitation':'Components show only syntactically valid explicitly declared repository links; they do not prove duplicate content, licensing, or independence.'}
    with args.summary.open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
