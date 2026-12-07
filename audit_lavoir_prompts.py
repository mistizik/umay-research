#!/usr/bin/env python3
"""Summarize repeated Lavoir training prompts without retaining prompt text."""
import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def audit_file(path):
    groups = defaultdict(list)
    prompt_evidence_groups = defaultdict(list)
    row_count = 0
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                prompt = unicodedata.normalize('NFKC', row['state'][0]['text']).strip()
                gold = row['gold']
                target = tuple(sorted(row['target'].items()))
                evidence = json.dumps(row['evidence'], ensure_ascii=False, sort_keys=True)
            except (KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ValueError(f'{path}:{line_number}: unexpected prompt/label schema') from exc
            if not prompt:
                raise ValueError(f'{path}:{line_number}: empty normalized prompt')
            groups[prompt].append((gold, target))
            prompt_evidence_groups[(prompt, evidence)].append((gold, target))
            row_count += 1

    repeated = [items for items in groups.values() if len(items) > 1]
    gold_conflicts = [items for items in repeated if len({item[0] for item in items}) > 1]
    target_conflicts = [items for items in repeated if len({item[1] for item in items}) > 1]
    same_evidence_repeats = [items for items in prompt_evidence_groups.values() if len(items) > 1]
    same_evidence_gold_conflicts = [items for items in same_evidence_repeats if len({item[0] for item in items}) > 1]
    same_evidence_target_conflicts = [items for items in same_evidence_repeats if len({item[1] for item in items}) > 1]
    # These invariants catch grouping/count regressions without exposing any text.
    assert sum(map(len, groups.values())) == row_count
    assert len(repeated) <= len(groups) <= row_count
    return {
        'file': path.name,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'rows': row_count,
        'unique_normalized_prompts': len(groups),
        'repeated_prompt_groups': len(repeated),
        'rows_in_repeated_prompt_groups': sum(map(len, repeated)),
        'max_rows_per_prompt': max(map(len, groups.values()), default=0),
        'repeated_prompts_with_multiple_gold_labels': len(gold_conflicts),
        'repeated_prompts_with_multiple_target_distributions': len(target_conflicts),
        'repeated_prompt_and_evidence_groups': len(same_evidence_repeats),
        'same_prompt_and_evidence_groups_with_multiple_gold_labels': len(same_evidence_gold_conflicts),
        'same_prompt_and_evidence_groups_with_multiple_target_distributions': len(same_evidence_target_conflicts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    results = [audit_file(path) for path in args.files]
    report = {
        'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'purpose': 'Exact normalized user-prompt reuse and label-conflict screen; no prompt text or IDs retained.',
        'audit_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'normalization': 'NFKC Unicode normalization followed by strip; compares state[0].text only within each input file.',
        'label_fields': ['gold', 'target'],
        'files': results,
        'limitations': [
            'Only the supplied train files are included; this does not check split leakage against any held-out files.',
            'Repeated prompt with differing labels is an ambiguity signal, not proof that a label is semantically wrong; hidden profile/evidence fields may explain some differences.',
            'No human semantic review, source-rights clearance, or model-quality result is implied.'
        ]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'files': results, 'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
