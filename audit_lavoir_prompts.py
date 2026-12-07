#!/usr/bin/env python3
"""Summarize repeated Lavoir conversation states without retaining text."""
import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def audit_file(path):
    groups = defaultdict(list)
    state_evidence_groups = defaultdict(list)
    first_message_groups = defaultdict(list)
    row_count = 0
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                state = tuple(
                    (message['role'], unicodedata.normalize('NFKC', message['text']).strip())
                    for message in row['state']
                )
                first_message = state[0]
                gold = row['gold']
                target = tuple(sorted(row['target'].items()))
                evidence = json.dumps(row['evidence'], ensure_ascii=False, sort_keys=True)
            except (KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ValueError(f'{path}:{line_number}: unexpected state/label schema') from exc
            if not state or any(not text for _, text in state):
                raise ValueError(f'{path}:{line_number}: empty normalized conversation turn')
            groups[state].append((gold, target))
            state_evidence_groups[(state, evidence)].append((gold, target))
            first_message_groups[first_message].append(row['kind'])
            row_count += 1

    repeated = [items for items in groups.values() if len(items) > 1]
    gold_variants = [items for items in repeated if len({item[0] for item in items}) > 1]
    target_variants = [items for items in repeated if len({item[1] for item in items}) > 1]
    state_evidence_repeats = [items for items in state_evidence_groups.values() if len(items) > 1]
    state_evidence_gold_variants = [items for items in state_evidence_repeats if len({item[0] for item in items}) > 1]
    state_evidence_target_variants = [items for items in state_evidence_repeats if len({item[1] for item in items}) > 1]
    # These invariants catch grouping/count regressions without exposing any text.
    assert sum(map(len, groups.values())) == row_count
    assert len(repeated) <= len(groups) <= row_count
    return {
        'file': path.name,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'rows': row_count,
        'unique_normalized_full_states': len(groups),
        'repeated_full_state_groups': len(repeated),
        'rows_in_repeated_full_state_groups': sum(map(len, repeated)),
        'max_rows_per_full_state': max(map(len, groups.values()), default=0),
        'repeated_full_states_with_multiple_gold_labels': len(gold_variants),
        'repeated_full_states_with_multiple_target_distributions': len(target_variants),
        'repeated_full_state_and_evidence_groups': len(state_evidence_repeats),
        'full_state_and_evidence_groups_with_multiple_gold_labels': len(state_evidence_gold_variants),
        'full_state_and_evidence_groups_with_multiple_target_distributions': len(state_evidence_target_variants),
        'unique_first_user_messages': len(first_message_groups),
        'first_user_messages_reused_across_multiple_kinds': sum(len(set(kinds)) > 1 for kinds in first_message_groups.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    results = [audit_file(path) for path in args.files]
    report = {
        'observed_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'purpose': 'Exact normalized full-conversation reuse and label-variation screen; no conversation text or IDs retained.',
        'audit_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'normalization': 'NFKC Unicode normalization followed by strip on every turn; compares the full ordered role/text state within each input file.',
        'label_fields': ['gold', 'target'],
        'upstream_field_semantics': {
            'source': 'https://huggingface.co/datasets/moganai/lavoir-dialogues-tr/tree/c3131e58f600d054d07817f39920128071057d50',
            'target': 'Exact posterior over units given evidence; the soft training target.',
            'gold': 'The unit corresponding to the hidden ground-truth profile.'
        },
        'files': results,
        'limitations': [
            'Only the supplied train files are included; this does not check split leakage against any held-out files.',
            'Identical full conversation states can have different gold labels because gold is the hidden profile outcome; the publisher defines target as the posterior given evidence. This audit checks that variation but does not assess semantic correctness.',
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
