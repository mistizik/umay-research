#!/usr/bin/env python3
"""Inspect dataset schemas and up to ten examples without saving the raw examples."""
import argparse, collections, datetime, hashlib, json, re, urllib.parse, urllib.request
from pathlib import Path
from corpus import DATA, MAX_RESPONSE, guarded_write, privacy_flag


def fetch(url):
    req=urllib.request.Request(url,headers={'User-Agent':'MistizikResearch/0.3'})
    with urllib.request.urlopen(req,timeout=8) as response:
        body=response.read(MAX_RESPONSE+1)
    if len(body)>MAX_RESPONSE: raise ValueError('response size exceeded')
    return json.loads(body)


def text_fields(value):
    if isinstance(value,str): return [value]
    if isinstance(value,list): return [text for item in value for text in text_fields(item)]
    if isinstance(value,dict): return [text for key,item in value.items() if key.lower() not in ('url','id','role','license','source','image','audio') for text in text_fields(item)]
    return []


def inspect(row):
    name=row['id']; info={'id':name,'inventory_revision':row['revision'],'license_tags':row['licenses'],
                          'status':'not_approved','viewer_revision_pinned':False,
                          'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    hub_url='https://huggingface.co/api/datasets/'+urllib.parse.quote(name,safe='/')
    info['hub_sha_before']=fetch(hub_url)['sha']
    query=urllib.parse.urlencode({'dataset':name})
    splits=fetch('https://datasets-server.huggingface.co/splits?'+query).get('splits',[])
    trains=[x for x in splits if x['split']=='train']
    train=next((x for x in trains if re.search(r'(^|[._/-])(?:tr|tur_latn)$',x['config'],re.I)),None)
    selected='explicit_turkish_config' if train else 'first_train_unverified_language'
    if train is None: train=next(iter(trains),None)
    if not train: info['error']='No visible train split'; return info
    query=urllib.parse.urlencode({'dataset':name,'config':train['config'],'split':'train'})
    page=fetch('https://datasets-server.huggingface.co/first-rows?'+query)
    info['hub_sha_after']=fetch(hub_url)['sha']
    if info['hub_sha_before'] != info['hub_sha_after']: raise RuntimeError('Dataset revision changed during preview')
    examples=page.get('rows',[])[:10]
    fields=[f['name'] for f in page.get('features',[])]
    chunks=[x for r in examples for x in text_fields(r.get('row',{})) if len(x.strip()) >= 40]
    info.update(config=train['config'], config_selection=selected, fields=fields, sampled_rows=len(examples),
       text_fields_40plus=len(chunks), characters=sum(len(x) for x in chunks),
       privacy_pattern_hits=sum(bool(privacy_flag(x)) for x in chunks),
       turkish_character_hits=sum(bool(re.search('[çğıöşüÇĞİÖŞÜ]',x)) for x in chunks))
    return info


def run(path,limit):
    if not 1 <= limit <= 2000: raise ValueError('limit must be 1..2000')
    candidates=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row['status']=='candidate': candidates.append(row)
    candidates.sort(key=lambda r:(-r['score'],r['id']))
    with path.open('rb') as f: audit_sha=hashlib.file_digest(f,'sha256').hexdigest()
    # A new format records source revisions and the exact input audit snapshot.
    dest=DATA/'icerik-onizleme-v3.jsonl'; latest={}
    if dest.exists():
        with dest.open(encoding='utf-8') as f:
            for line in f:
                result=json.loads(line)
                if result.get('audit_sha256') == audit_sha: latest[result['id']]=result
    for row in candidates[:limit]:
        if row['id'] in latest and 'error' not in latest[row['id']]: continue
        try: result=inspect(row)
        except Exception as exc: result={'id':row['id'],'inventory_revision':row['revision'],'status':'not_approved','error':str(exc)}
        result['audit_sha256']=audit_sha
        guarded_write(dest,json.dumps(result,ensure_ascii=False)+'\n',root=DATA)
        latest[result['id']]=result
        print(row['id'], 'unavailable' if 'error' in result else f"{result['sampled_rows']} rows", flush=True)
    stats=collections.Counter()
    for r in latest.values():
        stats['datasets']+=1;stats['errors']+=bool(r.get('error'));stats['text_found']+=r.get('text_fields_40plus',0)>0;stats['pattern_hits']+=r.get('privacy_pattern_hits',0)>0
    print(json.dumps(dict(stats),ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('audit',type=Path);p.add_argument('--limit',type=int,default=40)
    args=p.parse_args();run(args.audit,args.limit)
