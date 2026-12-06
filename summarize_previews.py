#!/usr/bin/env python3
"""Summarize preview attempts without publishing dataset identifiers or samples."""
import argparse, hashlib, json, re
from collections import Counter
from pathlib import Path


def summarize(audit_rows, attempts, audit_sha):
    candidates={row['id'] for row in audit_rows if row['status']=='candidate'}
    latest={}
    count=0
    for row in attempts:
        if row.get('audit_sha256') != audit_sha: continue
        if row['id'] not in candidates: raise ValueError('Preview is not in the candidate snapshot')
        latest[row['id']]=row
        count+=1
    result=Counter(candidate_datasets=len(candidates), previewed=len(latest), attempt_records=count,
                   not_yet_previewed=len(candidates)-len(latest))
    errors, schemas=Counter(), Counter()
    for row in latest.values():
        if 'error' in row:
            result['errors']+=1
            error=row['error']
            code=re.search(r'HTTP Error (\d{3})',error)
            key='no_visible_train_split' if error == 'No visible train split' else ('http_'+code.group(1) if code else 'other')
            errors[key]+=1
            continue
        result['successful_previews']+=1
        result['sampled_rows']+=row.get('sampled_rows',0)
        result['explicit_turkish_config']+=row.get('config_selection')=='explicit_turkish_config'
        result['first_train_unverified_language']+=row.get('config_selection')=='first_train_unverified_language'
        result['inventory_revision_differs']+=bool(row.get('inventory_revision') and row['inventory_revision']!=row.get('hub_sha_before'))
        result['inventory_revision_missing']+=not bool(row.get('inventory_revision'))
        result['datasets_with_text_fields_40plus']+=row.get('text_fields_40plus',0)>0
        result['datasets_with_pattern_hits']+=row.get('privacy_pattern_hits',0)>0
        fields={str(field).lower() for field in row.get('fields',[])}
        schemas['text_or_content_field']+=bool(fields & {'text','content','document'})
        schemas['messages_or_conversation_field']+=bool(fields & {'messages','conversation','conversations','dialogue'})
        schemas['instruction_field']+='instruction' in fields
        schemas['question_field']+='question' in fields
        schemas['image_or_audio_field']+=bool(fields & {'image','images','audio','speech'})
    return {'counts':dict(result),'error_categories':dict(errors),'schema_field_signals_overlap':dict(schemas)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--previews',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    with args.audit.open('rb') as f: audit_sha=hashlib.file_digest(f,'sha256').hexdigest()
    with args.previews.open('rb') as f: preview_sha=hashlib.file_digest(f,'sha256').hexdigest()
    with args.audit.open(encoding='utf8') as f: audit_rows=[json.loads(line) for line in f]
    with args.previews.open(encoding='utf8') as f: attempts=[json.loads(line) for line in f]
    report={'audit_sha256':audit_sha,'local_attempt_log_sha256':preview_sha,
            'note':'Latest attempt per candidate; first rows only; source and privacy checks are incomplete; no raw text or identifiers included',
            **summarize(audit_rows,attempts,audit_sha)}
    with args.output.open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
